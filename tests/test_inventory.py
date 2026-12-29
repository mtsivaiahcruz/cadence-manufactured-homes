import json
import zipfile

import pandas as pd
import pytest

from cadence_mh import inventory as mh


def _feature(fd_id, cbfips, occtype="RES2", med_yr_blt=1985, x=-85.6, y=30.2):
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [x, y]},
        "properties": {
            "fd_id": fd_id,
            "x": x,
            "y": y,
            "cbfips": cbfips,
            "occtype": occtype,
            "bldgtype": "M",
            "source": "P",
            "med_yr_blt": med_yr_blt,
            "val_struct": 50_000,
            "sqft": 1_000,
        },
    }


def _write_nsi(path, features):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return path


def _nal_frame(rows):
    columns = ["CO_NO", "PARCEL_ID", "ASMNT_YR", "DOR_UC", "ACT_YR_BLT", "NO_RES_UNTS", "CENSUS_BK", "OWN_NAME"]
    return pd.DataFrame(rows, columns=columns)


# Bay County block group 12005 001100 1, written with the block digits after it.
BAY_BG = "120050011001"
BAY_BLOCK = BAY_BG + "001"


def test_hazus_class_follows_hud_code_years():
    assert mh.hazus_class(1975, "II") == "MHPHUD"
    assert mh.hazus_class(1976, "II") == "MH76HUD"
    assert mh.hazus_class(1994, "II") == "MH76HUD"
    assert mh.hazus_class(1995, "II") == "MH94HUDII"
    assert mh.hazus_class(2010, "III") == "MH94HUDIII"
    assert mh.hazus_class(pd.NA, "II") is None


def test_install_era_follows_florida_and_federal_rules():
    assert mh.install_era(1998) == "before_1999"
    assert mh.install_era(1999) == "1999_to_2007"
    assert mh.install_era(2007) == "1999_to_2007"
    assert mh.install_era(2008) == "2008_on"
    assert mh.install_era(None) is None


def test_quantile_years_keeps_the_parcel_mix():
    years = [1970, 1980, 1990, 2000]
    assert list(mh.quantile_years(years, 4)) == [1970, 1980, 1990, 2000]
    assert list(mh.quantile_years(years, 8)) == [1970, 1970, 1980, 1980, 1990, 1990, 2000, 2000]
    assert list(mh.quantile_years([2001, 1965], 1)) == [2001]


def test_read_nsi_homes_keeps_res2_in_study_counties(tmp_path):
    path = _write_nsi(
        tmp_path / "nsi.geojson",
        [
            _feature(1, BAY_BLOCK),
            _feature(2, BAY_BLOCK, occtype="RES1-1SNB"),
            _feature(3, "120330001001001"),  # Gulf County
            _feature(1, BAY_BLOCK),  # duplicate
        ],
    )
    homes = mh.read_nsi_homes([path])
    assert list(homes["fd_id"]) == ["1"]
    assert homes.loc[0, "block_group"] == BAY_BG
    assert homes.loc[0, "county_fips"] == "12005"


def test_read_nal_parcels_filters_use_code_county_and_year(tmp_path):
    frame = _nal_frame(
        [
            [13, "A", 2025, "002", 1980, 1, BAY_BLOCK + "0", "x"],  # kept
            [13, "B", 2025, "001", 1980, 1, BAY_BLOCK, "x"],  # single family
            [33, "C", 2025, "002", 1980, 1, "1203300010010010", "x"],  # Gulf County
            [13, "D", 2025, "002", 0, 1, BAY_BLOCK, "x"],  # no year built
            [13, "E", 2025, "002", 2030, 1, BAY_BLOCK, "x"],  # after the roll year
            [13, "F", 2025, "2", 1999, 2, BAY_BLOCK, "x"],  # two units, unpadded code
            [13, "G", 2025, "002", 1970, 1, "", "x"],  # no block group
        ]
    )
    csv_path = tmp_path / "NAL13.csv"
    frame.to_csv(csv_path, index=False)
    parcels = mh.read_nal_parcels([csv_path])
    assert list(parcels["parcel_id"]) == ["A", "F", "F", "G"]
    assert list(parcels["year_built"]) == [1980, 1999, 1999, 1970]
    assert parcels.loc[0, "block_group"] == BAY_BG
    assert pd.isna(parcels.loc[3, "block_group"])
    assert set(parcels["county_fips"]) == {"12005"}


def test_read_nal_parcels_reads_zip(tmp_path):
    csv_path = tmp_path / "NAL42.csv"
    _nal_frame([[42, "J", 2025, "002", 1990, 1, "120630001001001", "x"]]).to_csv(csv_path, index=False)
    zip_path = tmp_path / "Jackson.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.write(csv_path, "NAL42.csv")
    parcels = mh.read_nal_parcels([zip_path])
    assert list(parcels["county_fips"]) == ["12063"]


def test_assign_year_built_uses_block_group_then_county_then_nsi():
    homes = pd.DataFrame(
        {
            "fd_id": [1, 2, 3, 4],
            "cbfips": [BAY_BLOCK, BAY_BLOCK, "120050022001001", "120130001001001"],
            "county_fips": ["12005", "12005", "12005", "12013"],
            "block_group": [BAY_BG, BAY_BG, "120050022001", "120130001001"],
            "med_yr_blt": [1985, 1985, 1985, 1972],
        }
    )
    parcels = pd.DataFrame(
        {
            "county_fips": ["12005", "12005", "12005"],
            "block_group": [BAY_BG, BAY_BG, None],
            "parcel_id": ["A", "B", "C"],
            "year_built": [1970, 2001, 1990],
        }
    )
    result = mh.assign_year_built(homes, parcels)
    assert list(result["year_built"]) == [1970, 2001, 1990, 1972]
    assert list(result["year_built_source"]) == [
        "parcel_block_group",
        "parcel_block_group",
        "parcel_county",
        "nsi_block_median",
    ]


def test_build_writes_inventory_and_summary(tmp_path):
    nsi_dir = tmp_path / "nsi"
    nal_dir = tmp_path / "nal"
    nal_dir.mkdir()
    _write_nsi(mh.nsi_file("12005", nsi_dir), [_feature(1, BAY_BLOCK), _feature(2, BAY_BLOCK)])
    _write_nsi(mh.nsi_file("12063", nsi_dir), [_feature(9, "120630001001001", med_yr_blt=0)])
    _nal_frame(
        [
            [13, "A", 2025, "002", 1972, 1, BAY_BLOCK, "x"],
            [13, "B", 2025, "002", 2009, 1, BAY_BLOCK, "x"],
        ]
    ).to_csv(nal_dir / "NAL13.csv", index=False)

    out = tmp_path / "out" / "inventory.parquet"
    summary = tmp_path / "out" / "summary.csv"
    inventory = mh.build(nsi_dir, nal_dir, parks_dir=tmp_path / "no_parks", out_file=out,
                         summary_file=summary, replacement_value=100_000, fema_dir=tmp_path / "no_fema")

    assert out.exists() and out.with_suffix(".csv").exists() and summary.exists()
    assert (summary.parent / "county_home_weights.csv").exists()
    assert list(inventory.columns) == list(mh.INVENTORY_COLUMNS)
    bay = inventory[inventory["county"] == "Bay"].reset_index(drop=True)
    assert list(bay["hazus_class"]) == ["MHPHUD", "MH94HUDII"]
    assert list(bay["install_era"]) == ["before_1999", "2008_on"]
    jackson = inventory[inventory["county"] == "Jackson"].iloc[0]
    assert jackson["year_built_source"] == "unknown"
    assert pd.isna(jackson["hazus_class"])
    assert (inventory["replacement_value"] == 100_000).all()
    counts = pd.read_csv(summary)
    assert counts["homes"].sum() == 3
    assert "unknown" in set(counts["hazus_class"])


def test_build_needs_nsi_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        mh.build(tmp_path / "nsi", tmp_path / "nal", parks_dir=tmp_path / "parks",
                 out_file=tmp_path / "x.parquet", summary_file=tmp_path / "s.csv")


def test_county_weights_scale_only_short_counties():
    acs = {"12005": (1_000, 100), "12013": (200, 50), "12063": (500, 50)}
    # Bay and Calhoun match the ACS, and 80% of their homes registered with FEMA.
    # Jackson found 300 homes and had 320 registrations, so its low count is 320 / 0.8 = 400.
    weights = mh.county_weights({"12005": 1_000, "12013": 200, "12063": 300},
                                {"12005": 800, "12013": 160, "12063": 320}, acs).set_index("county_fips")
    assert list(weights["short"]) == [False, False, True]
    assert weights.loc["12005", "weight_low"] == 1 and weights.loc["12005", "weight_high"] == 1
    jackson = weights.loc["12063"]
    assert jackson["registration_share"] == pytest.approx(0.8)
    assert jackson["homes_low"] == 400 and jackson["homes_high"] == 500
    assert jackson["weight_low"] == pytest.approx(400 / 300)
    assert jackson["weight_high"] == pytest.approx(500 / 300)
    assert jackson["low_from"] == "fema_registrations" and jackson["high_from"] == "acs"


def test_county_weights_keep_low_between_found_and_acs():
    acs = {"12005": (1_000, 100), "12013": (200, 50), "12063": (500, 50)}
    homes = {"12005": 1_000, "12013": 200, "12063": 300}
    # Few registrations: the low count can't go under the homes found.
    few = mh.county_weights(homes, {"12005": 800, "12013": 160, "12063": 100}, acs).set_index("county_fips")
    assert few.loc["12063", "homes_low"] == 300
    # Many registrations: the low count can't go over the ACS.
    many = mh.county_weights(homes, {"12005": 800, "12013": 160, "12063": 900}, acs).set_index("county_fips")
    assert many.loc["12063", "homes_low"] == 500
    # No FEMA files: the low count is the homes found.
    none = mh.county_weights(homes, {}, acs).set_index("county_fips")
    assert none.loc["12063", "low_from"] == "homes_found" and none.loc["12063", "weight_low"] == 1


def test_build_weights_short_county_homes(tmp_path):
    nsi_dir = tmp_path / "nsi"
    _write_nsi(mh.nsi_file("12063", nsi_dir), [_feature(9, "120630001001001")])
    out = tmp_path / "out" / "inventory.parquet"
    inventory = mh.build(nsi_dir, tmp_path / "nal", parks_dir=tmp_path / "no_parks", out_file=out,
                         summary_file=tmp_path / "out" / "summary.csv", fema_dir=tmp_path / "no_fema")
    row = inventory.iloc[0]
    assert row["weight_low"] == 1
    assert row["weight_high"] == pytest.approx(mh.ACS_MOBILE_HOMES["12063"][0])
    summary = pd.read_csv(tmp_path / "out" / "summary.csv")
    assert summary["homes_high"].sum() == pytest.approx(mh.ACS_MOBILE_HOMES["12063"][0])
