"""Build the manufactured home inventory: one row per home in the study area.

The study area is Bay, Calhoun, and Jackson counties, Florida. Each home gets a
location, a year built, a Hazus class, an install era, and a replacement value.

Two sources go in:

- USACE National Structure Inventory (NSI). Every structure with occupancy type
  RES2 (manufactured home) is one home, with a point location and census block.
  NSI places homes from parcels, so it misses most homes on rented lots in parks.
  Its year built is only the median for all structures in the census block.
- Florida Department of Revenue parcel roll (the NAL file). Parcels with use code
  002 (mobile homes) have the actual year built. The roll has no coordinates,
  only the census block group.

- Florida Department of Health list of licensed mobile home parks. parks.py adds each
  park's mobile home spaces, less the NSI homes already on its grounds, as homes at the
  park's geocoded location.

So year built comes in by block group. In each block group, the homes are put in
fd_id order and given the parcel years built at evenly spaced quantiles, so the
mix of years in the inventory matches the parcels there. A block group with no
002 parcels uses its county's parcels, and a county with none falls back to the
NSI block median. year_built_source records which one each home got.

Hazus classes follow the HUD code years in the Hazus Hurricane Technical Manual
(section 5.4.8): pre-HUD before the 1976 code, HUD from 1976, and 1994 HUD by
wind zone after the 1994 rule. Only the year is known, so 1976 counts as HUD and
1994 counts as the 1976 code (the 1994 rule took effect in July 1994). Tie-down
status is the other half of the Hazus class and is set in the anchoring step, so
it isn't here.

Install era uses year built, assuming a home is installed the year it's built.
The eras follow Florida's 1999 installation rules and the 2008 federal
installation standards. Moved homes break that assumption.

A county whose home count falls below the ACS margin of error gets weights, so the
model can carry a low and a high count. The high count is the ACS estimate. The low
count comes from FEMA's Hurricane Michael registrations by households in mobile
homes (fema.py): the counties that do match the ACS show what share of homes
registered, and the short county's registrations divided by that share give its
low count. Every home in a short county gets the same weight, which assumes the
missing homes are like the ones found. The weights are in weight_low and
weight_high (1 elsewhere), and county_home_weights.csv shows how each was set.

Replacement value is the average sales price of a new manufactured home in the
South, from the Census Manufactured Housing Survey. Single- vs. double-section
isn't known, so it's the total average. NSI's own value is kept too, as
nsi_value, but it's a depreciated value.

Get the data, from the repo folder:

    python -m cadence_mh.inventory download

That downloads the NSI structures for the three counties into
data/raw/nsi/ and FEMA's Michael registrations for mobile homes into data/raw/. The parcel rolls are a manual download: get
the NAL files for Bay (13), Calhoun (17), and Jackson (42) from the Florida DOR
data portal and put the .zip or .csv files in data/raw/nal/.
For the park homes, put the Department of Health park list and the Census geocoder's
results for it in data/raw/parks/ (see parks.py). Then:

    python -m cadence_mh.inventory build

It writes data/manufactured_home_inventory.parquet (and a
.csv copy), manufactured_home_summary.csv, with counts by county, class, and
install era, and county_home_weights.csv.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

import numpy as np
import pandas as pd

from cadence_mh import fema
from cadence_mh import parks as park_data


@dataclass(frozen=True)
class County:
    name: str
    dor_number: int  # county number on the Florida DOR parcel roll
    wind_zone: str  # HUD wind zone (24 CFR 3280.305)


# All three are HUD Wind Zone II (Gulf County next door is Zone III).
STUDY_COUNTIES: Dict[str, County] = {
    "12005": County("Bay", 13, "II"),
    "12013": County("Calhoun", 17, "II"),
    "12063": County("Jackson", 42, "II"),
}
DOR_TO_FIPS = {county.dor_number: fips for fips, county in STUDY_COUNTIES.items()}

# ACS 2019-2023 5-year estimates, table DP04, "Mobile home" units (estimate, margin of error).
# The build compares its home counts with these.
ACS_MOBILE_HOMES: Dict[str, tuple] = {"12005": (12_082, 870), "12013": (1_883, 269), "12063": (5_426, 515)}

MOBILE_HOME_USE_CODE = "002"
MANUFACTURED_OCCUPANCY = "RES2"

# Census Manufactured Housing Survey, average sales price of a new
# manufactured home in the South, January 2025 (total, all sizes).
MHS_SOUTH_AVERAGE_PRICE = 116_300

HUD_CODE_YEAR = 1976
HUD_1994_FIRST_YEAR = 1995
FLORIDA_INSTALL_RULE_YEAR = 1999
FEDERAL_INSTALL_RULE_YEAR = 2008
EARLIEST_YEAR = 1900

NSI_URL = "https://nsi.sec.usace.army.mil/nsiapi/structures?fips={fips}&fmt=fc"
DATA_DIR = Path("data")
NSI_DIR = DATA_DIR / "raw" / "nsi"
NAL_DIR = DATA_DIR / "raw" / "nal"
INVENTORY_FILE = DATA_DIR / "manufactured_home_inventory.parquet"
SUMMARY_FILE = DATA_DIR / "manufactured_home_summary.csv"
WEIGHTS_FILE = DATA_DIR / "county_home_weights.csv"

NSI_COLUMNS = (
    "fd_id",
    "x",
    "y",
    "cbfips",
    "occtype",
    "bldgtype",
    "source",
    "med_yr_blt",
    "val_struct",
    "sqft",
)
NAL_COLUMNS = (
    "CO_NO",
    "PARCEL_ID",
    "ASMNT_YR",
    "DOR_UC",
    "ACT_YR_BLT",
    "NO_RES_UNTS",
    "CENSUS_BK",
)
INVENTORY_COLUMNS = (
    "home_id",
    "home_source",
    "location_quality",
    "county_fips",
    "county",
    "latitude",
    "longitude",
    "census_block",
    "block_group",
    "year_built",
    "year_built_source",
    "hazus_class",
    "wind_zone",
    "install_era",
    "replacement_value",
    "nsi_value",
    "nsi_year_built",
    "nsi_source",
    "weight_low",
    "weight_high",
)


@contextmanager
def step(name: str) -> Iterator[None]:
    """Print when a step starts and how long it took."""
    print(f"{name}: started", flush=True)
    start = time.perf_counter()
    yield
    print(f"{name}: done in {time.perf_counter() - start:.1f} s", flush=True)


def nsi_file(fips: str, nsi_dir: Path = NSI_DIR) -> Path:
    return nsi_dir / f"nsi_{fips}.geojson"


def download_nsi(fips_codes: Iterable[str] = STUDY_COUNTIES, nsi_dir: Path = NSI_DIR) -> List[Path]:
    """Download the NSI structures for each county. Skips files already there."""
    nsi_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fips in fips_codes:
        path = nsi_file(fips, nsi_dir)
        if path.exists() and path.stat().st_size > 0:
            print(f"{path} already there, skipping")
        else:
            with step(f"Download NSI {fips}"):
                with urllib.request.urlopen(NSI_URL.format(fips=fips), timeout=600) as response:
                    path.write_bytes(response.read())
        paths.append(path)
    return paths


def read_nsi_homes(paths: Sequence[Path]) -> pd.DataFrame:
    """Read NSI GeoJSON files and keep the manufactured homes in the study counties."""
    rows = []
    for path in paths:
        collection = json.loads(Path(path).read_text())
        for feature in collection.get("features", []):
            props = feature.get("properties") or {}
            occtype = str(props.get("occtype") or "")
            if not occtype.startswith(MANUFACTURED_OCCUPANCY):
                continue
            rows.append({column: props.get(column) for column in NSI_COLUMNS})
    homes = pd.DataFrame(rows, columns=list(NSI_COLUMNS))
    homes["cbfips"] = homes["cbfips"].astype(str).str.zfill(15)
    homes["county_fips"] = homes["cbfips"].str[:5]
    homes["block_group"] = homes["cbfips"].str[:12]
    homes = homes[homes["county_fips"].isin(STUDY_COUNTIES)]
    homes["fd_id"] = homes["fd_id"].astype(str)
    homes["location_quality"] = "nsi_point"
    homes = homes.drop_duplicates("fd_id")
    return homes.sort_values(["county_fips", "fd_id"]).reset_index(drop=True)


def read_nal_parcels(paths: Sequence[Path]) -> pd.DataFrame:
    """Read Florida DOR NAL rolls and keep mobile home parcels with a usable year built.

    A parcel with more than one residential unit counts once per unit.
    """
    frames = []
    for path in paths:
        frame = pd.read_csv(
            path,
            dtype=str,
            usecols=lambda column: column.strip().upper() in NAL_COLUMNS,
            encoding="latin-1",
        )
        frame.columns = [column.strip().upper() for column in frame.columns]
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["county_fips", "block_group", "parcel_id", "year_built"])
    parcels = pd.concat(frames, ignore_index=True)

    use_code = parcels["DOR_UC"].fillna("").str.strip().str.zfill(3)
    county_number = pd.to_numeric(parcels["CO_NO"], errors="coerce")
    parcels = parcels[(use_code == MOBILE_HOME_USE_CODE) & county_number.isin(DOR_TO_FIPS)].copy()
    parcels["county_fips"] = pd.to_numeric(parcels["CO_NO"]).astype(int).map(DOR_TO_FIPS)

    year = pd.to_numeric(parcels["ACT_YR_BLT"], errors="coerce")
    if "ASMNT_YR" in parcels:
        roll_year = pd.to_numeric(parcels["ASMNT_YR"], errors="coerce").fillna(9999)
    else:
        roll_year = 9999
    parcels["year_built"] = year.where((year >= EARLIEST_YEAR) & (year <= roll_year))
    parcels = parcels.dropna(subset=["year_built"])
    parcels["year_built"] = parcels["year_built"].astype(int)

    parcels["block_group"] = parcels["CENSUS_BK"].map(_block_group)
    in_county = parcels["block_group"].str[:5] == parcels["county_fips"]
    parcels.loc[~in_county, "block_group"] = None

    units = pd.Series(1, index=parcels.index)
    if "NO_RES_UNTS" in parcels:
        units = pd.to_numeric(parcels["NO_RES_UNTS"], errors="coerce").fillna(1).clip(lower=1).astype(int)
    parcels = parcels.loc[parcels.index.repeat(units)]
    parcels = parcels.rename(columns={"PARCEL_ID": "parcel_id"})
    return parcels[["county_fips", "block_group", "parcel_id", "year_built"]].reset_index(drop=True)


def _block_group(census_bk: object) -> Optional[str]:
    """First 12 digits of CENSUS_BK: state, county, tract, and block group."""
    if not isinstance(census_bk, str):
        return None
    digits = "".join(character for character in census_bk if character.isdigit())
    return digits[:12] if len(digits) >= 12 else None


def quantile_years(years: Sequence[int], count: int) -> np.ndarray:
    """Spread sorted years over `count` homes at evenly spaced quantiles."""
    ordered = np.sort(np.asarray(years, dtype=int))
    positions = (np.arange(count) + 0.5) / count
    index = np.minimum((positions * len(ordered)).astype(int), len(ordered) - 1)
    return ordered[index]


def assign_year_built(homes: pd.DataFrame, parcels: pd.DataFrame) -> pd.DataFrame:
    """Give each home a year built from its block group's parcels, then its county's."""
    homes = homes.sort_values(["county_fips", "fd_id"]).reset_index(drop=True).copy()
    homes["year_built"] = np.nan
    homes["year_built_source"] = "unknown"

    by_block_group = parcels.dropna(subset=["block_group"]).groupby("block_group")["year_built"]
    block_group_years = {key: values.to_numpy() for key, values in by_block_group}
    for block_group, index in homes.groupby("block_group").groups.items():
        years = block_group_years.get(block_group)
        if years is None or len(years) == 0:
            continue
        homes.loc[index, "year_built"] = quantile_years(years, len(index))
        homes.loc[index, "year_built_source"] = "parcel_block_group"

    county_years = {key: values.to_numpy() for key, values in parcels.groupby("county_fips")["year_built"]}
    missing = homes["year_built"].isna()
    for county_fips, index in homes[missing].groupby("county_fips").groups.items():
        years = county_years.get(county_fips)
        if years is None or len(years) == 0:
            continue
        homes.loc[index, "year_built"] = quantile_years(years, len(index))
        homes.loc[index, "year_built_source"] = "parcel_county"

    median = pd.to_numeric(homes["med_yr_blt"], errors="coerce")
    use_median = homes["year_built"].isna() & (median >= EARLIEST_YEAR)
    homes.loc[use_median, "year_built"] = median[use_median]
    homes.loc[use_median, "year_built_source"] = "nsi_block_median"
    homes["year_built"] = homes["year_built"].astype("Int64")
    return homes


def hazus_class(year_built: object, wind_zone: str) -> Optional[str]:
    """Hazus manufactured home class from year built, before tie-down status."""
    if year_built is None or pd.isna(year_built):
        return None
    year = int(year_built)
    if year < HUD_CODE_YEAR:
        return "MHPHUD"
    if year < HUD_1994_FIRST_YEAR:
        return "MH76HUD"
    return f"MH94HUD{wind_zone}"


def install_era(year_built: object) -> Optional[str]:
    if year_built is None or pd.isna(year_built):
        return None
    year = int(year_built)
    if year < FLORIDA_INSTALL_RULE_YEAR:
        return "before_1999"
    if year < FEDERAL_INSTALL_RULE_YEAR:
        return "1999_to_2007"
    return "2008_on"


def build_inventory(
    homes: pd.DataFrame,
    parcels: pd.DataFrame,
    replacement_value: float = MHS_SOUTH_AVERAGE_PRICE,
) -> pd.DataFrame:
    """Join NSI homes and parcel years built into the inventory table."""
    homes = assign_year_built(homes, parcels)
    zone = homes["county_fips"].map(lambda fips: STUDY_COUNTIES[fips].wind_zone)
    from_park = homes["source"].eq("fdoh_park").to_numpy()
    inventory = pd.DataFrame(
        {
            "home_id": np.where(from_park, homes["fd_id"], "nsi_" + homes["fd_id"].astype(str)),
            "home_source": np.where(from_park, "fdoh_park", "nsi"),
            "location_quality": homes["location_quality"],
            "county_fips": homes["county_fips"],
            "county": homes["county_fips"].map(lambda fips: STUDY_COUNTIES[fips].name),
            "latitude": pd.to_numeric(homes["y"], errors="coerce"),
            "longitude": pd.to_numeric(homes["x"], errors="coerce"),
            "census_block": homes["cbfips"],
            "block_group": homes["block_group"],
            "year_built": homes["year_built"],
            "year_built_source": homes["year_built_source"],
            "hazus_class": [hazus_class(year, z) for year, z in zip(homes["year_built"], zone)],
            "wind_zone": zone,
            "install_era": [install_era(year) for year in homes["year_built"]],
            "replacement_value": float(replacement_value),
            "nsi_value": pd.to_numeric(homes["val_struct"], errors="coerce"),
            "nsi_year_built": pd.to_numeric(homes["med_yr_blt"], errors="coerce").astype("Int64"),
            "nsi_source": homes["source"].where(~from_park),
            "weight_low": 1.0,
            "weight_high": 1.0,
        }
    )
    return inventory[list(INVENTORY_COLUMNS)]


def apply_weights(inventory: pd.DataFrame, weights: pd.DataFrame) -> pd.DataFrame:
    """Set each home's weights from its county's row in county_weights()."""
    inventory = inventory.copy()
    by_county = weights.set_index("county_fips")
    inventory["weight_low"] = inventory["county_fips"].map(by_county["weight_low"]).fillna(1.0)
    inventory["weight_high"] = inventory["county_fips"].map(by_county["weight_high"]).fillna(1.0)
    return inventory


def county_weights(
    home_counts: Dict[str, int],
    fema_counts: Dict[str, int],
    acs: Dict[str, tuple] = ACS_MOBILE_HOMES,
) -> pd.DataFrame:
    """Low and high weights for each county, set as in the module docstring.

    A county is short when its homes fall below the ACS estimate less its margin.
    Short counties get the ACS estimate as their high count and FEMA registrations
    over the other counties' registration share as their low count, kept between
    the homes found and the high count. Without FEMA counts the low count is the
    homes found. Every other county gets weight 1.
    """
    rows = []
    for fips, homes in home_counts.items():
        estimate, margin = acs[fips]
        rows.append({"county_fips": fips, "county": STUDY_COUNTIES[fips].name, "homes": homes,
                     "acs_homes": estimate, "acs_margin": margin,
                     "fema_registrations": fema_counts.get(fips),
                     "short": homes < estimate - margin})
    table = pd.DataFrame(rows)
    reference = table[~table["short"] & table["fema_registrations"].notna()]
    share = (reference["fema_registrations"].sum() / reference["homes"].sum()) if len(reference) else np.nan
    table["registration_share"] = share

    low = table["homes"].astype(float)
    high = table["homes"].astype(float)
    short = table["short"]
    high[short] = table.loc[short, "acs_homes"]
    from_fema = short & table["fema_registrations"].notna() & np.isfinite(share)
    low[from_fema] = (table.loc[from_fema, "fema_registrations"].astype(float) / share)
    low = low.clip(lower=table["homes"], upper=high)
    table["homes_low"] = low.round().astype(int)
    table["homes_high"] = high.round().astype(int)
    found = table["homes"].where(table["homes"] > 0)
    table["weight_low"] = (low / found).fillna(1.0)
    table["weight_high"] = (high / found).fillna(1.0)
    table["low_from"] = np.where(from_fema, "fema_registrations", "homes_found")
    table["high_from"] = np.where(short, "acs", "homes_found")
    return table


def summarize(inventory: pd.DataFrame) -> pd.DataFrame:
    """Home counts by county, Hazus class, and install era, found and weighted."""
    summary = (
        inventory.fillna({"hazus_class": "unknown", "install_era": "unknown"})
        .groupby(["county", "hazus_class", "install_era"], dropna=False)
        .agg(homes=("home_id", "size"), homes_low=("weight_low", "sum"), homes_high=("weight_high", "sum"))
        .reset_index()
    )
    summary[["homes_low", "homes_high"]] = summary[["homes_low", "homes_high"]].round(1)
    return summary.sort_values(["county", "hazus_class", "install_era"]).reset_index(drop=True)


def _files(directory: Path, patterns: Sequence[str]) -> List[Path]:
    return sorted(path for pattern in patterns for path in directory.glob(pattern))


def build(
    nsi_dir: Path = NSI_DIR,
    nal_dir: Path = NAL_DIR,
    parks_dir: Path = park_data.PARKS_DIR,
    out_file: Path = INVENTORY_FILE,
    summary_file: Path = SUMMARY_FILE,
    replacement_value: float = MHS_SOUTH_AVERAGE_PRICE,
    fema_dir: Path = fema.FEMA_DIR,
    weights_file: Optional[Path] = None,
) -> pd.DataFrame:
    nsi_paths = [nsi_file(fips, nsi_dir) for fips in STUDY_COUNTIES if nsi_file(fips, nsi_dir).exists()]
    if not nsi_paths:
        raise FileNotFoundError(f"No NSI files in {nsi_dir}. Run the download step first.")
    nal_paths = _files(nal_dir, ("*.csv", "*.zip"))
    if not nal_paths:
        print(f"No NAL files in {nal_dir}, so every year built comes from the NSI block median.")

    with step("Read NSI manufactured homes"):
        homes = read_nsi_homes(nsi_paths)
    with step("Read NAL mobile home parcels"):
        parcels = read_nal_parcels(nal_paths)
    park_inputs = park_data.find_inputs(parks_dir)
    if park_inputs is None:
        print(f"No park list and geocoder results in {parks_dir}, so park homes NSI misses aren't added.")
    else:
        with step("Add park homes NSI misses"):
            located = park_data.locate_parks(park_data.read_park_list(park_inputs[0]),
                                             park_data.read_geocodes(park_inputs[1]))
            extra = park_data.park_homes(located, homes)
            homes = pd.concat([homes, extra], ignore_index=True)
        _print_parks(located, extra)
    with step("Build inventory"):
        inventory = build_inventory(homes, parcels, replacement_value)
        fema_counts = fema.read_counts(_county_names(), fema_dir)
        if not fema_counts:
            print(f"No FEMA registration files in {fema_dir}, so a short county's low count is the homes found.")
        home_counts = {fips: int((inventory["county_fips"] == fips).sum()) for fips in STUDY_COUNTIES}
        weights = county_weights(home_counts, fema_counts)
        inventory = apply_weights(inventory, weights)
        summary = summarize(inventory)
    weights_file = weights_file or summary_file.with_name(WEIGHTS_FILE.name)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    inventory.to_parquet(out_file, index=False)
    inventory.to_csv(out_file.with_suffix(".csv"), index=False)
    summary.to_csv(summary_file, index=False)
    weights.to_csv(weights_file, index=False)
    _print_report(inventory, parcels)
    _print_weights(weights)
    print(f"Wrote {out_file}, its .csv copy, {summary_file}, and {weights_file}")
    return inventory


def _county_names() -> Dict[str, str]:
    return {fips: county.name for fips, county in STUDY_COUNTIES.items()}


def _print_weights(weights: pd.DataFrame) -> None:
    short = weights[weights["short"]]
    if short.empty:
        print("\nEvery county is within the ACS margin, so every home has weight 1.")
        return
    share = weights["registration_share"].iloc[0]
    if np.isfinite(share):
        print(f"\nFEMA Michael registrations were {share:.0%} of the homes found in the counties that match the ACS.")
    for row in short.itertuples():
        low = f"{row.homes_low:,} (" + ("FEMA registrations" if row.low_from == "fema_registrations"
                                       else "homes found") + ")"
        print(f"  {row.county} is short: {row.homes:,} homes found, weighted to a low of {low} "
              f"and a high of {row.homes_high:,} (ACS). Weights {row.weight_low:.2f} and {row.weight_high:.2f}.")


def _print_parks(located: pd.DataFrame, extra: pd.DataFrame) -> None:
    placed = located["location_quality"].value_counts()
    print(f"\nParks: {len(located):,} with {int(located['spaces'].sum()):,} mobile home spaces. "
          + ", ".join(f"{count} placed by {quality.replace('_', ' ')}" for quality, count in placed.items()))
    unplaced = int(located.loc[located["location_quality"] == "unplaced", "spaces"].sum())
    on_site = int(located["spaces"].sum()) - unplaced - len(extra)
    print(f"  Added {len(extra):,} park homes NSI doesn't have. {on_site:,} spaces already had an "
          f"NSI home on the park's grounds" + (f", and {unplaced:,} couldn't be placed." if unplaced else "."))


def _print_report(inventory: pd.DataFrame, parcels: pd.DataFrame) -> None:
    print("\nHomes by county, against the ACS 2019-2023 count of mobile homes:")
    parcel_counts = parcels.groupby("county_fips").size()
    total_acs = 0
    for fips, county in STUDY_COUNTIES.items():
        rows = inventory[inventory["county_fips"] == fips]
        nsi = int((rows["home_source"] == "nsi").sum())
        park = int((rows["home_source"] == "fdoh_park").sum())
        acs, margin = ACS_MOBILE_HOMES[fips]
        total_acs += acs
        print(f"  {county.name}: {len(rows):,} homes ({nsi:,} NSI, {park:,} park), "
              f"ACS {acs:,} +/- {margin:,}, {len(rows) / acs:.0%} of ACS; "
              f"{parcel_counts.get(fips, 0):,} parcels with a year built")
    print(f"  Total: {len(inventory):,} homes, {len(inventory) / total_acs:.0%} of ACS {total_acs:,}")
    print("\nWhere year built came from:")
    for source, count in inventory["year_built_source"].value_counts().items():
        print(f"  {source}: {count:,} ({count / len(inventory):.0%})")
    print("\nHazus class shares:")
    for name, count in inventory["hazus_class"].fillna("unknown").value_counts().sort_index().items():
        print(f"  {name}: {count:,} ({count / len(inventory):.0%})")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("download", help="Download NSI structures and FEMA registrations")
    download.add_argument("--nsi-dir", type=Path, default=NSI_DIR)
    download.add_argument("--fema-dir", type=Path, default=fema.FEMA_DIR)
    build_parser = commands.add_parser("build", help="Build the inventory from the NSI and NAL files")
    build_parser.add_argument("--nsi-dir", type=Path, default=NSI_DIR)
    build_parser.add_argument("--nal-dir", type=Path, default=NAL_DIR)
    build_parser.add_argument("--parks-dir", type=Path, default=park_data.PARKS_DIR)
    build_parser.add_argument("--out", type=Path, default=INVENTORY_FILE)
    build_parser.add_argument("--summary", type=Path, default=SUMMARY_FILE)
    build_parser.add_argument("--replacement-value", type=float, default=MHS_SOUTH_AVERAGE_PRICE)
    build_parser.add_argument("--fema-dir", type=Path, default=fema.FEMA_DIR)
    args = parser.parse_args(argv)

    if args.command == "download":
        download_nsi(nsi_dir=args.nsi_dir)
        fema.download(_county_names(), args.fema_dir)
        print(f"Now put the NAL files for Bay (13), Calhoun (17), and Jackson (42) in {NAL_DIR}")
    else:
        build(args.nsi_dir, args.nal_dir, args.parks_dir, args.out, args.summary,
              args.replacement_value, args.fema_dir)


if __name__ == "__main__":
    main()
