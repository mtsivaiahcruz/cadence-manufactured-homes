"""Homes in licensed mobile home parks that NSI misses.

NSI builds its manufactured homes from parcels, so a home on a rented lot in a park, which has
no parcel of its own, is usually missing. The Florida Department of Health licenses every
mobile home park and lists its mobile home spaces. This module places each park with the
Census Bureau's batch geocoder results, counts the NSI homes already on the park's grounds, and
adds the rest as homes at the park's location.

Inputs, in data/raw/parks/:
    the Department of Health's "Mobile Home/RV Park Listing" (.xls or .xlsx)
    the geocoder's results for its addresses (a .csv with "geocode" in its name), from
    https://geocoding.geo.census.gov/geocoder/geographies/addressbatch?form
    (Public_AR_Current, Current_Current)

How the counting works:
    - Only mobile home spaces count, not RV, tent, or migrant spaces.
    - A park's grounds are taken as a circle sized for its spaces at 8 homes an acre, with a
      search radius 1.5 times that, since the address point sits at the park's edge. NSI homes
      inside it are taken to be park homes NSI already has, up to the number of spaces.
    - Parks the geocoder couldn't place, or placed in another county, go at the average
      location of placed parks in the same town and county, or the county's when there are
      none. location_quality says which.
    - Every space counts as a home. Some spaces are empty, so this is an upper bound.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PARKS_DIR = Path("data") / "raw" / "parks"
COUNTY_FIPS: Dict[str, str] = {"Bay": "12005", "Calhoun": "12013", "Jackson": "12063"}
HOMES_PER_ACRE = 8.0
SEARCH_FACTOR = 1.5
SQUARE_METERS_PER_ACRE = 4046.86
GEOCODE_COLUMNS = ["permit", "input_address", "match", "match_type", "matched_address",
                   "lonlat", "tiger_line", "side", "state", "county", "tract", "block"]


def read_park_list(path: Path) -> pd.DataFrame:
    """Licensed parks in the study counties with at least one mobile home space."""
    parks = pd.read_excel(path)
    parks.columns = [str(column).strip() for column in parks.columns]
    county = parks["County Name"].astype(str).str.strip()
    spaces = pd.to_numeric(parks["Number Mobile Home Spaces"], errors="coerce").fillna(0)
    keep = county.isin(COUNTY_FIPS) & (spaces > 0)
    return pd.DataFrame({
        "permit": parks.loc[keep, "Permit Number"].astype(str).str.strip(),
        "county_fips": county[keep].map(COUNTY_FIPS),
        "park_name": parks.loc[keep, "Company Name"].astype(str).str.strip(),
        "city": parks.loc[keep, "Location City"].astype(str).str.strip(),
        "spaces": spaces[keep].astype(int),
    }).reset_index(drop=True)


def read_geocodes(path: Path) -> pd.DataFrame:
    """The geocoder's matches: permit, longitude, latitude, and 15-digit census block."""
    raw = pd.read_csv(path, header=None, names=GEOCODE_COLUMNS, dtype=str)
    matched = raw[raw["match"] == "Match"].copy()
    lonlat = matched["lonlat"].str.split(",", expand=True)
    return pd.DataFrame({
        "permit": matched["permit"].str.strip(),
        "longitude": pd.to_numeric(lonlat[0]),
        "latitude": pd.to_numeric(lonlat[1]),
        "census_block": matched["state"] + matched["county"] + matched["tract"] + matched["block"],
    }).reset_index(drop=True)


def locate_parks(parks: pd.DataFrame, geocodes: pd.DataFrame) -> pd.DataFrame:
    """Each park's location, from the geocoder or, failing that, its town or county."""
    located = parks.merge(geocodes, on="permit", how="left")
    in_county = located["census_block"].str[:5] == located["county_fips"]
    located.loc[~in_county.fillna(False), ["longitude", "latitude", "census_block"]] = np.nan
    located["location_quality"] = np.where(in_county.fillna(False), "park_address", "")

    placed = located[located["location_quality"] == "park_address"]
    towns = placed.groupby(["county_fips", "city"])[["longitude", "latitude"]].mean()
    counties = placed.groupby("county_fips")[["longitude", "latitude"]].mean()
    for index in located.index[located["location_quality"] == ""]:
        key = (located.at[index, "county_fips"], located.at[index, "city"])
        if key in towns.index:
            located.loc[index, ["longitude", "latitude"]] = towns.loc[key].to_numpy()
            located.at[index, "location_quality"] = "same_town"
        elif key[0] in counties.index:
            located.loc[index, ["longitude", "latitude"]] = counties.loc[key[0]].to_numpy()
            located.at[index, "location_quality"] = "same_county"
        else:
            located.at[index, "location_quality"] = "unplaced"
    return located


def _flat_km(longitude, latitude) -> np.ndarray:
    """Kilometres east and north on a flat map, close enough over a few hundred metres."""
    longitude, latitude = np.asarray(longitude, float), np.asarray(latitude, float)
    return np.column_stack([longitude * 111.32 * np.cos(np.radians(30.5)), latitude * 110.57])


def search_radius_km(spaces) -> np.ndarray:
    area = np.asarray(spaces, float) * SQUARE_METERS_PER_ACRE / HOMES_PER_ACRE
    return SEARCH_FACTOR * np.sqrt(area / np.pi) / 1000


def nsi_homes_at_parks(parks: pd.DataFrame, homes: pd.DataFrame) -> np.ndarray:
    """NSI homes within each park's search radius, up to its number of spaces."""
    counts = np.zeros(len(parks), dtype=int)
    if homes.empty:
        return counts
    tree = cKDTree(_flat_km(homes["x"], homes["y"]))
    points = _flat_km(parks["longitude"], parks["latitude"])
    radii = search_radius_km(parks["spaces"])
    for k, (point, radius) in enumerate(zip(points, radii)):
        if np.isfinite(point).all():
            counts[k] = len(tree.query_ball_point(point, radius))
    return np.minimum(counts, parks["spaces"].to_numpy())


def park_homes(parks: pd.DataFrame, homes: pd.DataFrame) -> pd.DataFrame:
    """One row per park home NSI doesn't have, in the NSI homes' columns."""
    parks = parks[parks["location_quality"] != "unplaced"].reset_index(drop=True)
    parks["nsi_homes_on_site"] = nsi_homes_at_parks(parks, homes)
    parks["added_homes"] = parks["spaces"] - parks["nsi_homes_on_site"]

    # a block group for parks placed by town or county: the nearest NSI home's
    blocks = parks["census_block"].astype(object).copy()
    missing = blocks.isna()
    if missing.any() and not homes.empty:
        tree = cKDTree(_flat_km(homes["x"], homes["y"]))
        _, nearest = tree.query(_flat_km(parks.loc[missing, "longitude"], parks.loc[missing, "latitude"]))
        blocks.loc[missing] = homes["cbfips"].to_numpy()[nearest]

    rows = parks.loc[parks.index.repeat(parks["added_homes"])].copy()
    rows["number"] = rows.groupby("permit").cumcount() + 1
    blocks = blocks.loc[rows.index].astype(str).str.zfill(15)
    return pd.DataFrame({
        "fd_id": "park_" + rows["permit"] + "_" + rows["number"].astype(str),
        "x": rows["longitude"],
        "y": rows["latitude"],
        "cbfips": blocks,
        "occtype": "RES2",
        "bldgtype": "H",
        "source": "fdoh_park",
        "med_yr_blt": np.nan,
        "val_struct": np.nan,
        "sqft": np.nan,
        "county_fips": rows["county_fips"],
        "block_group": blocks.str[:12],
        "location_quality": rows["location_quality"],
    }).reset_index(drop=True)


def find_inputs(parks_dir: Path = PARKS_DIR) -> Optional[tuple]:
    """The park list and geocoder results, or None if either is missing."""
    lists = sorted([*parks_dir.glob("*.xls"), *parks_dir.glob("*.xlsx")])
    geocodes = sorted(path for path in parks_dir.glob("*.csv") if "geocode" in path.name.lower()
                      and "input" not in path.name.lower())
    if not lists or not geocodes:
        return None
    return lists[-1], geocodes[-1]
