"""Wind hazard at each home: hurricane return levels from Hazus, plus CONUS404.

Two sources go in, both 3-second peak gusts in open terrain, in mph:

- Hazus hurricane winds. The Florida Hazus state database (FL.zip from FEMA's
  Hazus page) has a table, huHazardMapWindSpeed, with each census tract's peak
  gust at the 10-, 20-, 50-, 100-, 200-, 500-, and 1,000-year return periods.
  These come from the same hurricane model the Hazus damage curves were built
  on. The simulation only keeps winds of 50 mph and up, so a return level
  under 50 mph is stored as 0 and read here as missing. The 25-year level is
  interpolated in log return period between the 20- and 50-year levels.
- CONUS404 return levels from checkpoint 2 (the adopted full-grid CSV), for the
  nearest land cell to each home. These cover every kind of storm, but the 4 km
  grid smooths out hurricane cores, so near the coast they run well under the
  Hazus levels (Mexico Beach's 100-year gust is about 54 mph). They're in m/s
  and are converted to mph.

Each home's main hazard is the higher of the two at each return period, and
gust_source says which one it came from. Taking the higher one, instead of
adding the two sources' annual chances, avoids counting the hurricanes CONUS404
already has twice.

The database also has the raw hurricane simulation behind the table
(hu/FL_HUR_50.BIN): every simulated storm's peak gust at each tract it reached,
over 300,000 simulated years. Counting annual maxima from it gives return levels
somewhat higher than the table, by a few mph at the 100-year level, and we don't
know how FEMA built the table from the simulation. So those counted levels are
kept as a high case (gust_high_*).

From the repo folder, with FL.zip in data/raw/hazus/:

    python -m cadence_mh.wind extract
    python -m cadence_mh.wind build

extract unzips the database file and the simulation (about 7.4 GB). build reads
the table and the simulation, writes every Florida tract's levels to
data/hazus_tract_wind.csv, and writes each home's hazard to
data/home_wind_hazard.parquet (and a .csv copy).
"""

from __future__ import annotations

import argparse
import shutil
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from cadence_mh.hazus_db import HazusDatabase

HAZUS_DIR = Path("data") / "raw" / "hazus"
HAZUS_ZIP = HAZUS_DIR / "FL.zip"
HAZUS_MDF = HAZUS_DIR / "FL.mdf"
HAZUS_STORMS = HAZUS_DIR / "FL_HUR_50.BIN"
HAZARD_TABLE = "huHazardMapWindSpeed"
CONUS404_FILE = Path("..") / "full_grid" / "adopted" / "gev_return_periods.csv"
INVENTORY_FILE = Path("data") / "manufactured_home_inventory.parquet"
TRACT_FILE = Path("data") / "hazus_tract_wind.csv"
HOME_FILE = Path("data") / "home_wind_hazard.parquet"

HAZUS_PERIODS = (10, 20, 50, 100, 200, 500, 1000)
PERIODS = (10, 25, 50, 100, 200, 500)  # the return periods CADENCE uses
CONUS404_PERIODS = (10, 25, 50, 100, 200, 500)
SIMULATION_FLOOR_MPH = 50.0
MS_TO_MPH = 2.2369362920544
WIND_BIN_MPH = 0.1  # the simulation stores gusts in tenths of a mph
EARTH_RADIUS_KM = 6371.0


@contextmanager
def step(name: str) -> Iterator[None]:
    print(f"{name}: started", flush=True)
    start = time.perf_counter()
    yield
    print(f"{name}: done in {time.perf_counter() - start:.1f} s", flush=True)


# Hazus database


def extract(zip_path: Path = HAZUS_ZIP, out_dir: Path = HAZUS_DIR) -> None:
    """Unzip the database file and the hurricane simulation. Skips files already there."""
    with zipfile.ZipFile(zip_path) as archive:
        for name in (HAZUS_MDF.name, HAZUS_STORMS.name):
            member = zip_member(archive, name)
            target = out_dir / name
            size = member.file_size
            if target.exists() and target.stat().st_size == size:
                print(f"{target} already there, skipping")
                continue
            with step(f"Unzip {target.name} ({size / 1e9:.1f} GB)"):
                with archive.open(member) as source, open(target, "wb") as sink:
                    shutil.copyfileobj(source, sink, 16 << 20)


def zip_member(archive: zipfile.ZipFile, name: str) -> zipfile.ZipInfo:
    """The archive entry with this file name, in any folder.

    The zip stores the simulation as hu\\FL_HUR_50.BIN, which Python reads as
    hu/FL_HUR_50.BIN on Windows and with the backslash elsewhere.
    """
    for member in archive.infolist():
        if member.filename.replace("\\", "/").rsplit("/", 1)[-1] == name:
            return member
    raise KeyError(f"No {name} in {archive.filename}")


def read_hazard_table(mdf_path: Path = HAZUS_MDF) -> pd.DataFrame:
    """Each tract's Hazus peak gust by return period, in mph. 0 (under 50 mph) becomes missing."""
    with HazusDatabase(mdf_path) as database:
        rows = database.read_table(HAZARD_TABLE)
    table = pd.DataFrame(rows)
    columns = {f"f{period}yr": f"hazus_{period}" for period in HAZUS_PERIODS}
    missing = set(columns) | {"Tract", "OBJECTID"}
    missing -= set(table.columns)
    if missing:
        raise ValueError(f"{HAZARD_TABLE} is missing columns {sorted(missing)}")
    table = table.rename(columns={"OBJECTID": "tract_index", "Tract": "tract", **columns})
    table["tract"] = table["tract"].astype(str).str.strip()
    if not table["tract"].str.fullmatch(r"\d{11}").all():
        raise ValueError(f"{HAZARD_TABLE} has tract ids that aren't 11 digits")
    levels = [f"hazus_{period}" for period in HAZUS_PERIODS]
    table[levels] = table[levels].astype(float).where(table[levels] > 0)
    return table[["tract_index", "tract"] + levels].sort_values("tract_index").reset_index(drop=True)


# Hurricane simulation


def annual_max_histogram(path: Path, tract_count: int) -> tuple:
    """Histogram of each tract's yearly maximum gust in the simulation.

    The file is a run of storm records: year (int32), storm number in the year
    (int16), tract count n (int16), n tract indexes (int16), then n gusts in
    tenths of a mph (int16). Returns the histogram (tract index x gust in tenths)
    and the last year number, which is the length of the simulation.
    """
    data = np.memmap(path, dtype=np.uint8, mode="r")
    size = len(data)
    histogram = np.zeros((tract_count + 1, 4000), np.int32)
    year_max = np.zeros(tract_count + 1, np.int16)
    touched = []
    current_year = None
    last_year = 0
    position = 0
    while position + 8 <= size:
        year = int(data[position:position + 4].view("<i4")[0])
        count = int(data[position + 6:position + 8].view("<i2")[0])
        end = position + 8 + 4 * count
        if count < 0 or end > size:
            raise ValueError(f"{path} has a bad storm record at byte {position}")
        tracts = data[position + 8:position + 8 + 2 * count].view("<i2").astype(np.int64)
        gusts = data[position + 8 + 2 * count:end].view("<i2")
        if year != current_year:
            if touched:
                index = np.unique(np.concatenate(touched))
                histogram[index, year_max[index]] += 1
                year_max[index] = 0
            touched = []
            current_year = year
            last_year = max(last_year, year)
        np.maximum.at(year_max, tracts, gusts)
        touched.append(tracts)
        position = end
    if touched:
        index = np.unique(np.concatenate(touched))
        histogram[index, year_max[index]] += 1
    return histogram, last_year


def levels_from_histogram(histogram: np.ndarray, years: int, periods: Sequence[int]) -> np.ndarray:
    """Return levels (mph) for each tract: the gust that's reached in years / T of the years.

    Missing where it's under the simulation's 50 mph floor.
    """
    exceed = histogram[:, ::-1].cumsum(axis=1)[:, ::-1]  # years with a max at or above each gust
    out = np.full((histogram.shape[0], len(periods)), np.nan)
    for k, period in enumerate(periods):
        reached = exceed >= years / period
        top = np.where(reached.any(axis=1), histogram.shape[1] - 1 - np.argmax(reached[:, ::-1], axis=1), -1)
        level = top * WIND_BIN_MPH
        out[:, k] = np.where(level >= SIMULATION_FLOOR_MPH, level, np.nan)
    return out


# Return periods


def interpolate_period(levels: pd.DataFrame, known: Sequence[int], period: int, prefix: str) -> pd.Series:
    """Level at `period`, linear in log return period between the nearest known ones."""
    below = max(p for p in known if p < period)
    above = min(p for p in known if p > period)
    weight = np.log(period / below) / np.log(above / below)
    low, high = levels[f"{prefix}{below}"], levels[f"{prefix}{above}"]
    return low + (high - low) * weight


def tract_levels(table: pd.DataFrame, histogram: Optional[np.ndarray], years: int) -> pd.DataFrame:
    """Each tract's Hazus table levels at CADENCE's return periods, and the simulation's high case."""
    out = table[["tract_index", "tract"] + [f"hazus_{p}" for p in HAZUS_PERIODS]].copy()
    out["hazus_25"] = interpolate_period(out, HAZUS_PERIODS, 25, "hazus_")
    if histogram is not None:
        counted = levels_from_histogram(histogram, years, PERIODS)
        index = out["tract_index"].to_numpy()
        for k, period in enumerate(PERIODS):
            out[f"simulation_{period}"] = counted[index, k]
    columns = ["tract_index", "tract"] + [f"hazus_{p}" for p in sorted(set(HAZUS_PERIODS) | {25})]
    columns += [f"simulation_{p}" for p in PERIODS if histogram is not None]
    return out[columns]


# CONUS404


def read_conus404(path: Path, latitudes: np.ndarray, longitudes: np.ndarray, margin: float = 0.5) -> pd.DataFrame:
    """CONUS404 land cells around the homes, with gust levels in mph."""
    gusts = [f"rp_{p}_3sec_gust" for p in CONUS404_PERIODS]
    columns = ["latitude", "longitude", "water"] + gusts
    frames = []
    for chunk in pd.read_csv(path, usecols=columns, chunksize=500_000):
        keep = (chunk["latitude"].between(latitudes.min() - margin, latitudes.max() + margin)
                & chunk["longitude"].between(longitudes.min() - margin, longitudes.max() + margin)
                & (chunk["water"] == 0))
        frames.append(chunk[keep])
    cells = pd.concat(frames, ignore_index=True)
    if cells.empty:
        raise ValueError(f"No CONUS404 land cells near the homes in {path}")
    for period in CONUS404_PERIODS:
        cells[f"conus404_{period}"] = cells.pop(f"rp_{period}_3sec_gust") * MS_TO_MPH
    return cells.drop(columns="water")


def nearest_cells(cells: pd.DataFrame, latitudes: np.ndarray, longitudes: np.ndarray) -> tuple:
    """Index of each home's nearest cell, and the distance to it in km."""
    def unit(lat, lon):
        lat, lon = np.radians(lat), np.radians(lon)
        return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    tree = cKDTree(unit(cells["latitude"].to_numpy(), cells["longitude"].to_numpy()))
    chord, index = tree.query(unit(latitudes, longitudes))
    return index, 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord / 2, 0, 1))


# Homes


def home_hazard(inventory: pd.DataFrame, tracts: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """Each home's hurricane, CONUS404, and combined gust levels."""
    homes = inventory[["home_id", "county", "latitude", "longitude", "block_group"]].copy()
    homes["tract"] = homes["block_group"].astype(str).str[:11]
    homes = homes.drop(columns="block_group").merge(tracts, on="tract", how="left")
    unmatched = homes["tract_index"].isna()
    if unmatched.any():
        print(f"  {int(unmatched.sum()):,} homes are in tracts the Hazus table doesn't have.")

    index, distance = nearest_cells(cells, homes["latitude"].to_numpy(), homes["longitude"].to_numpy())
    homes["conus404_km"] = distance
    for period in CONUS404_PERIODS:
        homes[f"conus404_{period}"] = cells[f"conus404_{period}"].to_numpy()[index]

    has_simulation = f"simulation_{PERIODS[0]}" in homes
    for period in PERIODS:
        hurricane = homes[f"hazus_{period}"]
        other = homes[f"conus404_{period}"]
        homes[f"gust_{period}"] = np.fmax(hurricane, other)
        homes[f"gust_source_{period}"] = np.where(hurricane.fillna(-1) >= other, "hazus", "conus404")
        if has_simulation:
            homes[f"gust_high_{period}"] = np.fmax(homes[f"simulation_{period}"], homes[f"gust_{period}"])
    keep = ["home_id", "county", "tract", "conus404_km"]
    for prefix in ("gust_", "gust_high_", "gust_source_", "hazus_", "simulation_", "conus404_"):
        keep += [f"{prefix}{p}" for p in PERIODS if f"{prefix}{p}" in homes]
    return homes[keep]


def build(
    mdf_path: Path = HAZUS_MDF,
    storms_path: Optional[Path] = HAZUS_STORMS,
    conus404_path: Path = CONUS404_FILE,
    inventory_path: Path = INVENTORY_FILE,
    tract_file: Path = TRACT_FILE,
    home_file: Path = HOME_FILE,
    years: Optional[int] = None,
) -> pd.DataFrame:
    if not Path(mdf_path).exists():
        raise FileNotFoundError(f"No {mdf_path}. Put FL.zip in {HAZUS_DIR} and run the extract step.")
    with step(f"Read {HAZARD_TABLE} from {Path(mdf_path).name}"):
        table = read_hazard_table(mdf_path)
    print(f"  {len(table):,} tracts")

    histogram = None
    if storms_path is not None and Path(storms_path).exists():
        with step("Count yearly maximum gusts in the hurricane simulation"):
            histogram, last_year = annual_max_histogram(storms_path, int(table["tract_index"].max()))
        years = years or last_year
        print(f"  {years:,} simulated years")
    else:
        print("No hurricane simulation file, so there's no high case.")
    tracts = tract_levels(table, histogram, years or 0)
    tract_file.parent.mkdir(parents=True, exist_ok=True)
    tracts.to_csv(tract_file, index=False)

    inventory = pd.read_parquet(inventory_path)
    with step("Read CONUS404 land cells around the homes"):
        cells = read_conus404(conus404_path, inventory["latitude"].to_numpy(), inventory["longitude"].to_numpy())
    with step("Join hazard to homes"):
        homes = home_hazard(inventory, tracts, cells)
    homes.to_parquet(home_file, index=False)
    homes.to_csv(home_file.with_suffix(".csv"), index=False)
    _print_report(tracts, homes)
    print(f"Wrote {tract_file}, {home_file}, and its .csv copy")
    return homes


def _print_report(tracts: pd.DataFrame, homes: pd.DataFrame) -> None:
    if "simulation_100" in tracts:
        gap = (tracts["simulation_100"] - tracts["hazus_100"]).dropna()
        print(f"\nAcross Florida, the simulation's 100-year level is {gap.mean():+.1f} mph from the "
              f"Hazus table on average (5th to 95th percentile {gap.quantile(0.05):+.1f} to {gap.quantile(0.95):+.1f}).")
    print("\nMedian gust (mph) by county, main case" + (" [high case]" if "gust_high_100" in homes else "") + ":")
    for county, rows in homes.groupby("county"):
        parts = []
        for period in PERIODS:
            text = f"{period}-yr {rows[f'gust_{period}'].median():.0f}"
            if f"gust_high_{period}" in rows:
                text += f" [{rows[f'gust_high_{period}'].median():.0f}]"
            parts.append(text)
        print(f"  {county}: " + ", ".join(parts))
    print("\nWhere the main case comes from (share of homes using Hazus):")
    for county, rows in homes.groupby("county"):
        shares = ", ".join(f"{p}-yr {(rows[f'gust_source_{p}'] == 'hazus').mean():.0%}" for p in PERIODS)
        print(f"  {county}: {shares}")
    print(f"\nNearest CONUS404 land cell: median {homes['conus404_km'].median():.1f} km, "
          f"max {homes['conus404_km'].max():.1f} km")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    unzip = commands.add_parser("extract", help="Unzip the Hazus database and hurricane simulation")
    unzip.add_argument("--zip", type=Path, default=HAZUS_ZIP)
    build_parser = commands.add_parser("build", help="Build each home's wind hazard")
    build_parser.add_argument("--mdf", type=Path, default=HAZUS_MDF)
    build_parser.add_argument("--storms", type=Path, default=HAZUS_STORMS)
    build_parser.add_argument("--conus404", type=Path, default=CONUS404_FILE)
    build_parser.add_argument("--inventory", type=Path, default=INVENTORY_FILE)
    build_parser.add_argument("--years", type=int, default=None,
                              help="Length of the hurricane simulation (default: its last year number)")
    args = parser.parse_args(argv)
    if args.command == "extract":
        extract(args.zip, args.zip.parent)
    else:
        build(args.mdf, args.storms, args.conus404, args.inventory, years=args.years)


if __name__ == "__main__":
    main()
