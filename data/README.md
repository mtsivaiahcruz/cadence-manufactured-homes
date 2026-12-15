# Data

Inputs and outputs for `python -m cadence_mh.inventory`. Only this README is committed.

## Inputs

| Folder | What | Where it comes from |
| --- | --- | --- |
| `raw/nsi/` | `nsi_12005.geojson`, `nsi_12013.geojson`, `nsi_12063.geojson` | The `download` step pulls them from the USACE National Structure Inventory API. If the API is down, the same county files are on the NSI downloads page. |
| `raw/nal/` | The NAL parcel roll for each county, as the `.zip` or `.csv` | Florida Department of Revenue data portal, Property Tax Oversight, NAL files. County numbers: Bay 13, Calhoun 17, Jackson 42. |

## Outputs

| File | What |
| --- | --- |
| `manufactured_home_inventory.parquet` (and `.csv`) | One row per home: `home_id`, county, location, census block and block group, `year_built` and `year_built_source`, `hazus_class`, `wind_zone`, `install_era`, `replacement_value`, plus NSI's own value, median year built, and source |
| `manufactured_home_summary.csv` | Home counts by county, Hazus class, and install era |

## Columns to know

- `year_built_source`: `parcel_block_group` (from mobile home parcels in the same block group), `parcel_county` (the county's parcels, when the block group has none), `nsi_block_median` (NSI's median for all structures in the block), or `unknown`.
- `hazus_class`: `MHPHUD` (before 1976), `MH76HUD` (1976 to 1994), or `MH94HUDII` (1995 on, Wind Zone II). Tie-down status is added in the anchoring step.
- `install_era`: `before_1999`, `1999_to_2007`, or `2008_on`, from year built.
- `replacement_value`: Census Manufactured Housing Survey average sales price for a new home in the South. Change it with `--replacement-value`.
