# CADENCE Manufactured Homes

Extends CADENCE to manufactured homes in Bay, Calhoun, and Jackson counties, Florida. Same idea as roofs - how the homes age, how hurricane wind damages them, and when an enhancement pays off. The goal is to rate how resilient the current homes are and rank enhancements (re-anchoring, over-the-roof straps, anchoring carports and porches, and replacing older homes with Wind Zone III homes) by 30-year benefit-cost, plain and weighted by social vulnerability.

The decision-makers are homeowners first, then a county mitigation program. Hurricane Michael (2018) is the test case.

## Steps

| Step | What | Status |
| --- | --- | --- |
| 1 | Decision-maker and actions | Done |
| 2 | Home inventory | Built, needs a run on the real data |
| 3 | Wind hazard at each home | Not started |
| 4 | Wind fragility | Not started |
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

Against the ACS 2019-2023 count of mobile homes, the inventory has 95% of Bay's, 94% of Calhoun's, and 71% of Jackson's. Bay and Calhoun are within the ACS margin of error. Jackson's remaining homes are most likely on farm or other parcels, which only the county property appraiser's building records would show. See `src/cadence_mh/inventory.py` for how they're joined and [data/README.md](data/README.md) for the files.

```shell
python -m cadence_mh.inventory download
# put the NAL files for Bay (13), Calhoun (17), and Jackson (42) in data/raw/nal/
# put the park list and its geocoder results in data/raw/parks/
python -m cadence_mh.inventory build
```

The build prints the homes in each county, where each year built came from, and the share of homes in each Hazus class.

## Layout

```text
src/cadence_mh/   package code, one module per step
tests/            tests for each module
data/             downloads and outputs (not committed, see data/README.md)
```
