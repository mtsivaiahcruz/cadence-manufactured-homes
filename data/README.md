# Data

Inputs and outputs for `python -m cadence_mh.inventory`. Only this README is committed.

## Inputs

| Folder | What | Where it comes from |
| --- | --- | --- |
| `raw/nsi/` | `nsi_12005.geojson`, `nsi_12013.geojson`, `nsi_12063.geojson` | The `download` step pulls them from the USACE National Structure Inventory API. If the API is down, the same county files are on the NSI downloads page. |
| `raw/parks/` | The Department of Health's "Mobile Home/RV Park Listing" (`.xls`), and the Census geocoder's results for its addresses (a `.csv` with "geocode" in its name) | Florida Department of Health, [Mobile Home and RV Parks](https://www.floridahealth.gov/licensing-regulations/regulated-facilities/mobile-home-rv-parks). Geocode the addresses at the Census Bureau's [batch geocoder](https://geocoding.geo.census.gov/geocoder/geographies/addressbatch?form) (Public_AR_Current, Current_Current). |
| `raw/openfema_michael_{bay,calhoun,jackson}_mh.json` | FEMA's Hurricane Michael (disaster 4399) registrations by households in mobile homes (residence type M), one file per county | The `download` step pulls them from OpenFEMA's [Individuals and Households Program Valid Registrations v2](https://www.fema.gov/openfema-data-page/individuals-and-households-program-valid-registrations-v2), filtered by county FIPS code. |
| `raw/hazus/` | `FL.zip`, the Hazus 7.1 hurricane-only state database for Florida, and the `FL.mdf` and `FL_HUR_50.BIN` that `python -m cadence_mh.wind extract` unzips from it | FEMA's [Hazus page](https://msc.fema.gov/portal/resources/hazus), state database table, Florida, 7.1 hurricane only (about 2.6 GB). |
| `raw/hazus/app/` | What `hazus_installer` unpacks from `setup.7.0.exe` (the Hazus 7.0 installer): `Hazus Pro.msi`, the `files/` folder from `msiexec /a`, and `syHazus_Primary.mdf`, the Hazus program database with the damage functions | FEMA's [Hazus page](https://msc.fema.gov/portal/resources/hazus), Hazus 7.0 application download (about 1.7 GB, needs a reCAPTCHA). |
| `raw/nal/` | The NAL parcel roll for each county, as the `.zip` or `.csv` | Florida Department of Revenue data portal, Property Tax Oversight, NAL files. County numbers: Bay 13, Calhoun 17, Jackson 42. |

## Outputs

| File | What |
| --- | --- |
| `manufactured_home_inventory.parquet` (and `.csv`) | One row per home: `home_id`, county, location, census block and block group, `year_built` and `year_built_source`, `hazus_class`, `wind_zone`, `install_era`, `replacement_value`, plus NSI's own value, median year built, and source |
| `manufactured_home_summary.csv` | Home counts by county, Hazus class, and install era, as found (`homes`) and weighted (`homes_low`, `homes_high`) |
| `hazus_tract_wind.csv` | Every Florida tract's Hazus peak gust at 10 to 1,000 years (`hazus_*`, with 25 years interpolated) and the levels counted from the hurricane simulation (`simulation_*`), in mph. Missing means under 50 mph. |
| `home_wind_hazard.parquet` (and `.csv`) | Each home's gust levels: `gust_*` (main case, the higher of Hazus and CONUS404), `gust_high_*` (high case, with the simulation's levels), `gust_source_*` (which source the main case used), and each source's own levels, in mph. `conus404_km` is the distance to the nearest CONUS404 land cell. |
| `hazus_mh_curves.csv` | The Hazus manufactured home damage functions as read: class, shutters, tie-downs, terrain and its roughness, measure (`p_slight` to `p_total`, `building_loss`, `content_loss`, `loss_of_use_days`), wind speed, and value |
| `home_fragility.parquet` | One row per home, tie-down state, case (`main` or `high` hazard), and return period: the gust, the home's roughness, and each damage state's chance and the loss ratios |
| `fragility_summary.csv` | Averages of those by county, class, tie-down state, case, and return period |
| `county_home_weights.csv` | For each county: homes found, the ACS count and margin, FEMA registrations, whether it's short, the registration share, the low and high counts and weights, and where each came from |

## Columns to know

- `home_source`: `nsi` (a manufactured home in the National Structure Inventory) or `fdoh_park` (a home in a licensed park that NSI doesn't have, from `parks.py`).
- `location_quality`: `nsi_point` (NSI's own point), `park_address` (the park's geocoded address), `same_town` or `same_county` (a park the geocoder couldn't place, put at the average of placed parks in its town or county).

- `year_built_source`: `parcel_block_group` (from mobile home parcels in the same block group), `parcel_county` (the county's parcels, when the block group has none), `nsi_block_median` (NSI's median for all structures in the block), or `unknown`.
- `hazus_class`: `MHPHUD` (before 1976), `MH76HUD` (1976 to 1994), or `MH94HUDII` (1995 on, Wind Zone II). Tie-down status is added in the anchoring step.
- `install_era`: `before_1999`, `1999_to_2007`, or `2008_on`, from year built.
- `weight_low`, `weight_high`: how many homes each home stands for in the low and high counts. 1 outside a county short of the ACS (now only Jackson, at about 1.21 and 1.42).
- `replacement_value`: Census Manufactured Housing Survey average sales price for a new home in the South. Change it with `--replacement-value`.
