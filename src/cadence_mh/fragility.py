"""Wind fragility for each home: Hazus damage functions for manufactured homes.

The damage functions come from the Hazus program database (syHazus_Primary.mdf,
unpacked from the Hazus 7.0 installer by hazus_installer.py). Table
huDamLossFun has, for each wind building type and terrain, the chance of
reaching each damage state (slight, moderate, severe, total) and the mean
building and contents loss ratios and days of lost use, at open-terrain peak
gusts from 50 to 250 mph in 5 mph steps. The manufactured home types (CaseID 3
in huListOfWindBldgTypes) are each Hazus class with and without shutters and
with and without tie-downs. Shutters are rare on manufactured homes, so every
home is modeled without them.

Terrain matters because the gusts are open-terrain values: rougher terrain
slows the wind at the home, so the same gust does less damage. There are curves
for five roughness lengths (huTerrain in syHazus: 0.03, 0.15, 0.35, 0.70, and
1.0 m). Each tract's roughness comes from huTerrain in the Florida state
database, and a home's curve is interpolated linearly in roughness between the
two nearest terrain curves (and clamped at the ends).

Each home gets, at each return period of its step 3 hazard (main and high case),
with and without tie-downs: the chance of each damage state and the building
and contents loss ratios. Whether a home is tied down is set in the stocks
step, so both are kept here.

From the repo folder, after hazus_installer.py and wind.py have run:

    python -m cadence_mh.fragility build

It writes data/hazus_mh_curves.csv (the curves as read), data/home_fragility.parquet
(one row per home, tie-down state, case, and return period), and
data/fragility_summary.csv (averages by county, class, tie-down state, and return period).
"""

from __future__ import annotations

import argparse
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, Optional, Sequence

import numpy as np
import pandas as pd

from cadence_mh.hazus_db import HazusDatabase
from cadence_mh.wind import PERIODS

PROGRAM_DB = Path("data") / "raw" / "hazus" / "app" / "syHazus_Primary.mdf"
STATE_DB = Path("data") / "raw" / "hazus" / "FL.mdf"
INVENTORY_FILE = Path("data") / "manufactured_home_inventory.parquet"
HAZARD_FILE = Path("data") / "home_wind_hazard.parquet"
CURVES_FILE = Path("data") / "hazus_mh_curves.csv"
HOME_FILE = Path("data") / "home_fragility.parquet"
SUMMARY_FILE = Path("data") / "fragility_summary.csv"

MANUFACTURED_CASE = 3  # CaseID of the manufactured home types in huListOfWindBldgTypes
CHARACTERISTICS = re.compile(r"sht(no|ys)mtd(no|ys)")  # shutters, then tie-downs
MEASURES = {1: "p_slight", 2: "p_moderate", 3: "p_severe", 4: "p_total",
            5: "building_loss", 6: "content_loss", 7: "loss_of_use_days"}
DAMAGE_STATES = ("p_slight", "p_moderate", "p_severe", "p_total")
RESULT_MEASURES = DAMAGE_STATES + ("building_loss", "content_loss")
WIND_COLUMN = re.compile(r"WS(\d+)")


@contextmanager
def step(name: str) -> Iterator[None]:
    print(f"{name}: started", flush=True)
    start = time.perf_counter()
    yield
    print(f"{name}: done in {time.perf_counter() - start:.1f} s", flush=True)


# Reading the Hazus tables


def read_curves(program_db: Path = PROGRAM_DB) -> pd.DataFrame:
    """Manufactured home damage functions in long form: one row per class, shutters,
    tie-downs, terrain, measure, and wind speed."""
    with HazusDatabase(program_db) as database:
        types = pd.DataFrame(database.read_table("huListOfWindBldgTypes"))
        terrain = pd.DataFrame(database.read_table("huTerrain"))
        functions = pd.DataFrame(database.read_table("huDamLossFun"))
    return tidy_curves(types, terrain, functions)


def tidy_curves(types: pd.DataFrame, terrain: pd.DataFrame, functions: pd.DataFrame) -> pd.DataFrame:
    types = types[(types["CaseID"] == MANUFACTURED_CASE) & types["sbtName"].astype(str).str.startswith("MH")].copy()
    parsed = types["charDescription"].astype(str).str.fullmatch(CHARACTERISTICS.pattern)
    if not parsed.all():
        raise ValueError(f"Unexpected manufactured home descriptions: {sorted(types.loc[~parsed, 'charDescription'])}")
    flags = types["charDescription"].astype(str).str.extract(CHARACTERISTICS)
    types["shutters"] = flags[0] == "ys"
    types["tie_downs"] = flags[1] == "ys"
    types = types.rename(columns={"sbtName": "hazus_class"})[["wbID", "hazus_class", "shutters", "tie_downs"]]

    wind_columns = {name: int(WIND_COLUMN.fullmatch(name).group(1)) for name in functions.columns
                    if WIND_COLUMN.fullmatch(name)}
    kept = functions[functions["wbID"].isin(types["wbID"]) & functions["DamLossDescID"].isin(MEASURES)]
    curves = kept.melt(id_vars=["wbID", "TERRAINID", "DamLossDescID"], value_vars=list(wind_columns),
                       var_name="wind_column", value_name="value")
    curves["wind_mph"] = curves.pop("wind_column").map(wind_columns)
    curves["measure"] = curves.pop("DamLossDescID").map(MEASURES)
    curves = curves.merge(types, on="wbID")
    z0 = terrain.set_index("TERRAINID")["SURFACEROUGHNESS"].astype(float).round(3)
    curves["terrain_id"] = curves.pop("TERRAINID")
    curves["z0"] = curves["terrain_id"].map(z0)
    curves["value"] = curves["value"].astype(float)
    columns = ["hazus_class", "shutters", "tie_downs", "terrain_id", "z0", "measure", "wind_mph", "value"]
    return curves[columns].sort_values(columns[:-1]).reset_index(drop=True)


def read_tract_roughness(state_db: Path = STATE_DB) -> pd.DataFrame:
    with HazusDatabase(state_db) as database:
        rows = pd.DataFrame(database.read_table("huTerrain", ["Tract", "SURFACEROUGHNESS"]))
    rows = rows.rename(columns={"Tract": "tract", "SURFACEROUGHNESS": "z0"})
    rows["tract"] = rows["tract"].astype(str).str.zfill(11)
    if not rows["tract"].str.fullmatch(r"\d{11}").all():
        raise ValueError("huTerrain has tract ids that aren't 11 digits")
    return rows


# Checks


def check_curves(curves: pd.DataFrame) -> Dict[str, int]:
    """Count the places where the curves don't behave as expected. Small counts are
    rounding in the stored values; large ones would mean the table was read wrong."""
    states = curves[curves["measure"].isin(DAMAGE_STATES)]
    wide = states.pivot_table(index=["hazus_class", "shutters", "tie_downs", "terrain_id", "wind_mph"],
                              columns="measure", values="value")
    tol = 1e-6
    ordered = sum(int((wide[a] + tol < wide[b]).sum()) for a, b in zip(DAMAGE_STATES, DAMAGE_STATES[1:]))
    by_wind = states.sort_values("wind_mph").groupby(["hazus_class", "shutters", "tie_downs", "terrain_id", "measure"])
    rising = int(sum((group["value"].diff() < -0.01).sum() for _, group in by_wind))
    by_terrain = states.sort_values("z0").groupby(["hazus_class", "shutters", "tie_downs", "measure", "wind_mph"])
    rougher = int(sum((group["value"].diff() > 0.01).sum() for _, group in by_terrain))
    return {"damage states out of order": ordered, "drops of more than 0.01 as wind rises": rising,
            "rises of more than 0.01 in rougher terrain": rougher}


# Applying the curves to homes


def curve_array(curves: pd.DataFrame, shutters: bool = False) -> tuple:
    """The curves as an array [class, tie-downs (no, yes), terrain, measure, wind], with
    the class names, terrain roughness lengths, and wind speeds along each axis."""
    subset = curves[curves["shutters"] == shutters]
    classes = sorted(subset["hazus_class"].unique())
    z0 = np.sort(subset["z0"].unique())
    winds = np.sort(subset["wind_mph"].unique())
    measures = list(MEASURES.values())
    array = np.full((len(classes), 2, len(z0), len(measures), len(winds)), np.nan)
    index = (subset["hazus_class"].map({c: k for k, c in enumerate(classes)}).to_numpy(),
             subset["tie_downs"].astype(int).to_numpy(),
             subset["z0"].map({z: k for k, z in enumerate(z0)}).to_numpy(),
             subset["measure"].map({m: k for k, m in enumerate(measures)}).to_numpy(),
             subset["wind_mph"].map({w: k for k, w in enumerate(winds)}).to_numpy())
    array[index] = subset["value"].to_numpy()
    if np.isnan(array).any():
        raise ValueError("Some class, tie-down, terrain, and wind combinations have no curve")
    return array, classes, z0, winds, measures


def evaluate(array: np.ndarray, z0_axis: np.ndarray, winds: np.ndarray, class_index: np.ndarray,
             tie_downs: np.ndarray, z0: np.ndarray, gust: np.ndarray) -> np.ndarray:
    """Each home's curve values (all measures) at its gust, interpolated linearly in
    wind speed and in terrain roughness. Gusts under the lowest curve speed take the
    lowest point, and over the highest take the highest. Missing gusts give missing values."""
    z = np.clip(z0, z0_axis[0], z0_axis[-1])
    upper = np.clip(np.searchsorted(z0_axis, z, side="right"), 1, len(z0_axis) - 1)
    lower = upper - 1
    terrain_weight = (z - z0_axis[lower]) / (z0_axis[upper] - z0_axis[lower])

    step_mph = winds[1] - winds[0]
    position = np.clip((np.nan_to_num(gust, nan=winds[0]) - winds[0]) / step_mph, 0, len(winds) - 1)
    low = np.minimum(position.astype(int), len(winds) - 2)
    wind_weight = position - low

    def at(terrain):
        values = array[class_index, tie_downs, terrain]  # homes x measures x winds
        rows = np.arange(len(class_index))
        return (values[rows, :, low] * (1 - wind_weight)[:, None]
                + values[rows, :, low + 1] * wind_weight[:, None])

    out = at(lower) * (1 - terrain_weight)[:, None] + at(upper) * terrain_weight[:, None]
    out[np.isnan(gust)] = np.nan
    return out


def home_fragility(inventory: pd.DataFrame, hazard: pd.DataFrame, roughness: pd.DataFrame,
                   curves: pd.DataFrame) -> pd.DataFrame:
    """One row per home, tie-down state, case (main, high), and return period."""
    array, classes, z0_axis, winds, measures = curve_array(curves)
    homes = inventory[["home_id", "county", "hazus_class"]].merge(hazard, on=["home_id", "county"], how="left")
    homes = homes.merge(roughness, on="tract", how="left")
    missing = homes["z0"].isna()
    if missing.any():
        fill = float(roughness["z0"].median())
        print(f"  {int(missing.sum()):,} homes have no tract roughness, so they use the Florida median, {fill:.2f} m.")
        homes.loc[missing, "z0"] = fill
    unknown = ~homes["hazus_class"].isin(classes)
    if unknown.any():
        print(f"  {int(unknown.sum()):,} homes have no Hazus class with curves, so they're left out.")
        homes = homes[~unknown]
    class_index = homes["hazus_class"].map({c: k for k, c in enumerate(classes)}).to_numpy()

    frames = []
    cases = {"main": "gust_", "high": "gust_high_"}
    for case, prefix in cases.items():
        for period in PERIODS:
            column = f"{prefix}{period}"
            if column not in homes:
                continue
            gust = homes[column].to_numpy(dtype=float)
            for tied in (False, True):
                values = evaluate(array, z0_axis, winds, class_index, np.full(len(homes), int(tied)),
                                  homes["z0"].to_numpy(), gust)
                frame = pd.DataFrame(values, columns=measures)
                frame.insert(0, "home_id", homes["home_id"].to_numpy())
                frame.insert(1, "county", homes["county"].to_numpy())
                frame.insert(2, "hazus_class", homes["hazus_class"].to_numpy())
                frame.insert(3, "z0", homes["z0"].to_numpy())
                frame.insert(4, "tie_downs", tied)
                frame.insert(5, "case", case)
                frame.insert(6, "period", period)
                frame.insert(7, "gust", gust)
                frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    keys = ["county", "hazus_class", "tie_downs", "case", "period"]
    summary = results.groupby(keys)[["gust", "z0"] + list(RESULT_MEASURES)].mean().round(4)
    summary.insert(0, "homes", results.groupby(keys).size())
    return summary.reset_index()


def build(program_db: Path = PROGRAM_DB, state_db: Path = STATE_DB, inventory_path: Path = INVENTORY_FILE,
          hazard_path: Path = HAZARD_FILE, curves_file: Path = CURVES_FILE, home_file: Path = HOME_FILE,
          summary_file: Path = SUMMARY_FILE) -> pd.DataFrame:
    for path in (program_db, state_db, inventory_path, hazard_path):
        if not Path(path).exists():
            raise FileNotFoundError(f"No {path}. See the module docstring for the steps before this one.")
    with step(f"Read manufactured home damage functions from {Path(program_db).name}"):
        curves = read_curves(program_db)
    combos = curves[["hazus_class", "shutters", "tie_downs"]].drop_duplicates()
    print(f"  {len(combos)} building types, {curves['terrain_id'].nunique()} terrains "
          f"(z0 {', '.join(f'{z:g}' for z in sorted(curves['z0'].unique()))} m), "
          f"{curves['wind_mph'].min()} to {curves['wind_mph'].max()} mph")
    for name, count in check_curves(curves).items():
        print(f"  Check, {name}: {count}")
    curves.to_csv(curves_file, index=False)

    with step(f"Read tract roughness from {Path(state_db).name}"):
        roughness = read_tract_roughness(state_db)
    print(f"  {len(roughness):,} tracts, z0 median {roughness['z0'].median():.2f} m")

    inventory = pd.read_parquet(inventory_path)
    hazard = pd.read_parquet(hazard_path)
    with step("Apply curves to homes"):
        results = home_fragility(inventory, hazard, roughness, curves)
        summary = summarize(results)
    results.to_parquet(home_file, index=False)
    summary.to_csv(summary_file, index=False)
    _print_report(results)
    print(f"Wrote {curves_file}, {home_file}, and {summary_file}")
    return results


def _print_report(results: pd.DataFrame) -> None:
    main = results[results["case"] == "main"]
    print(f"\nHome roughness (z0): median {main['z0'].median():.2f} m, "
          f"5th to 95th percentile {main['z0'].quantile(0.05):.2f} to {main['z0'].quantile(0.95):.2f} m")
    for period in (100, 500):
        rows = main[main["period"] == period]
        print(f"\nAt each home's {period}-year gust, main case (mean over homes):")
        print("  county, tie-downs: P(slight+), P(moderate+), P(severe+), P(total), building loss ratio")
        for (county, tied), group in rows.groupby(["county", "tie_downs"]):
            values = ", ".join(f"{group[m].mean():.1%}" for m in RESULT_MEASURES[:-1])
            print(f"  {county}, {'tied' if tied else 'not tied'}: {values}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build", help="Apply the Hazus curves to each home")
    build_parser.add_argument("--program-db", type=Path, default=PROGRAM_DB)
    build_parser.add_argument("--state-db", type=Path, default=STATE_DB)
    args = parser.parse_args(argv)
    build(args.program_db, args.state_db)


if __name__ == "__main__":
    main()
