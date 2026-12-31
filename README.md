# CADENCE Manufactured Homes

Extends CADENCE to manufactured homes in Bay, Calhoun, and Jackson counties, Florida. Same idea as roofs - how the homes age, how hurricane wind damages them, and when an enhancement pays off. The goal is to rate how resilient the current homes are and rank enhancements (re-anchoring, over-the-roof straps, anchoring carports and porches, and replacing older homes with Wind Zone III homes) by 30-year benefit-cost, plain and weighted by social vulnerability.

The decision-makers are homeowners first, then a county mitigation program. Hurricane Michael (2018) is the test case.

## Steps

| Step | What | Status |
| --- | --- | --- |
| 1 | Decision-maker and actions | Done |
| 2 | Home inventory | Done (Jackson records request pending) |
| 3 | Wind hazard at each home | Done |
| 4 | Wind fragility | Built, needs a run |
| 5 | Stocks and flows | Not started |
| 6 | Enhancements and costs | Not started |
| 7 | Value | Not started |
| 8 | Scenarios | Not started |
| 9 | Michael replay, checks, and write-up | Not started |

Steps 5 through 8 will reuse CADENCE's fragility, stock-and-flow, and scenario code, installed as a package from the CADENCE repo instead of copied here.

## Setup

```shell
conda activate cadence-ui
pip install -e ".[test]"
python -m pytest
```

## Home inventory (step 2)

One row per manufactured home, with its location, year built, Hazus class, install era, and replacement value. It joins the USACE National Structure Inventory (homes on their own parcels) with the Florida DOR parcel roll (actual year built for mobile home parcels), and adds homes in licensed mobile home parks from the Florida Department of Health's park list, which NSI mostly misses.

Against the ACS 2019-2023 count of mobile homes, the inventory has 95% of Bay's, 94% of Calhoun's, and 71% of Jackson's (17,037 homes in all). Bay and Calhoun are within the ACS margin of error. Jackson is short, and FEMA's Hurricane Michael registrations confirm it: Jackson had 3,860 registrations by households in mobile homes, more than the 3,829 homes found, while Bay and Calhoun registered at 84% of their homes. So Jackson's homes are weighted to a low count of 4,615 (its registrations over that 84%) and a high count of 5,426 (the ACS), weights of 1.21 and 1.42. A public records request to the Jackson County Property Appraiser could narrow the range.

See `src/cadence_mh/inventory.py` for how they're joined and weighted, and [data/README.md](data/README.md) for the files.

```shell
python -m cadence_mh.inventory download   # NSI structures and FEMA registrations
# put the NAL files for Bay (13), Calhoun (17), and Jackson (42) in data/raw/nal/
# put the park list and its geocoder results in data/raw/parks/
python -m cadence_mh.inventory build
```

The build prints the homes in each county, where each year built came from, the share of homes in each Hazus class, and the weights for any county short of the ACS.

## Wind hazard (step 3)

Each home's 3-second peak gust in open terrain at the 10- to 500-year return periods, in mph. Hurricane winds come from the Florida Hazus state database (`huHazardMapWindSpeed`, by census tract), the same model the Hazus damage curves were built on. CONUS404 levels from checkpoint 2 cover other storms, and each home takes the higher of the two. The checkpoint 2 grid smooths out hurricane cores, so Mexico Beach's 100-year gust goes from about 54 mph (CONUS404) to about 97 mph (Hazus).

The database also has the raw hurricane simulation (every simulated storm's gust at each tract over 300,000 years). Return levels counted from it run a few mph above the Hazus table, so they're kept as a high case.

```shell
# put FL.zip (Hazus 7.1 hurricane-only state database for Florida) in data/raw/hazus/
python -m cadence_mh.wind extract
python -m cadence_mh.wind build
```

`build` reads the database file directly (`src/cadence_mh/hazus_db.py`), so it doesn't need SQL Server or ArcGIS Pro. It expects the adopted CONUS404 file at `../full_grid/adopted/gev_return_periods.csv` (change it with `--conus404`).

## Wind fragility (step 4)

Each home's chance of slight, moderate, severe, and total damage, and its building and contents loss ratios, at its step 3 gusts, with and without tie-downs. The curves are the Hazus damage functions for manufactured homes (`huDamLossFun`), which ship in the Hazus program database inside FEMA's Hazus 7.0 installer. `hazus_installer.py` unpacks that database without running the installer, so this doesn't need ArcGIS Pro either. Curves depend on terrain, so each home's curve is interpolated between the Hazus terrain curves using its tract's roughness from the Florida state database.

```shell
# put setup.7.0.exe (Hazus 7.0 from FEMA's Hazus page) in data/raw/hazus/
python -m cadence_mh.hazus_installer extract
msiexec /a "<full path>\data\raw\hazus\app\Hazus Pro.msi" /qb TARGETDIR="<full path>\data\raw\hazus\app\files"
python -m cadence_mh.hazus_installer database
python -m cadence_mh.fragility build
```

`python -m cadence_mh.hazus_db <file.mdf> <table>` prints any table's columns and first rows.

## Layout

```text
src/cadence_mh/   package code, one module per step
tests/            tests for each module
data/             downloads and outputs (not committed, see data/README.md)
```
