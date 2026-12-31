import struct

import numpy as np
import pandas as pd
import pytest

from cadence_mh import hazus_db, wind


# Hazus database reader


def _numeric(value, scale=8):
    unscaled = int(round(abs(value) * 10 ** scale))
    return bytes([1 if value >= 0 else 0]) + unscaled.to_bytes(16, "little")


SCHEMA = [
    hazus_db.Column(1, "OBJECTID", hazus_db.INT, 4, 10, 0),
    hazus_db.Column(2, "Tract", hazus_db.NVARCHAR, 22, 0, 0),
    hazus_db.Column(3, "f10yr", hazus_db.NUMERIC, 17, 38, 8),
]


def _record(object_id, tract, gust):
    fixed = struct.pack("<i", object_id) + _numeric(gust)
    fixed_end = 4 + len(fixed)
    text = tract.encode("utf-16-le")
    var_start = fixed_end + 2 + 1 + 2 + 2  # column count, null bitmap, var count, one offset
    return (bytes([0x30, 0x00]) + struct.pack("<H", fixed_end) + fixed
            + struct.pack("<H", 3) + bytes([0]) + struct.pack("<H", 1)
            + struct.pack("<H", var_start + len(text)) + text)


def _database(tmp_path, records, object_id=319):
    page = bytearray(hazus_db.PAGE_SIZE)
    page[1] = hazus_db.DATA_PAGE
    struct.pack_into("<H", page, 6, 256)
    struct.pack_into("<h", page, 22, len(records))
    struct.pack_into("<i", page, 24, object_id)
    offset = 96
    for slot, record in enumerate(records):
        page[offset:offset + len(record)] = record
        struct.pack_into("<H", page, hazus_db.PAGE_SIZE - 2 * (slot + 1), offset)
        offset += len(record)
    path = tmp_path / "test.mdf"
    path.write_bytes(bytes(page))
    return path


def test_decode_numeric_reads_sign_and_scale():
    assert hazus_db.decode_numeric(_numeric(53.0), 8) == pytest.approx(53.0)
    assert hazus_db.decode_numeric(_numeric(-1.25), 8) == pytest.approx(-1.25)


def test_decode_record_reads_fixed_and_variable_columns(tmp_path):
    path = _database(tmp_path, [_record(7, "12005000600", 50.3), _record(8, "12063210100", 0.0)])
    with hazus_db.HazusDatabase(path) as database:
        assert list(database.data_pages(319, 256)) == [0]
        rows = [database.decode_record(record, SCHEMA) for record in database.records(0)]
    assert rows[0] == {"OBJECTID": 7, "Tract": "12005000600", "f10yr": pytest.approx(50.3)}
    assert rows[1]["Tract"] == "12063210100" and rows[1]["f10yr"] == 0


def test_zip_member_finds_a_file_in_any_folder(tmp_path):
    import zipfile
    path = tmp_path / "FL.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("FL.mdf", b"x")
        archive.writestr("hu\\FL_HUR_50.BIN", b"y")
    with zipfile.ZipFile(path) as archive:
        assert wind.zip_member(archive, "FL_HUR_50.BIN").file_size == 1
        with pytest.raises(KeyError):
            wind.zip_member(archive, "missing.bin")


def test_decode_record_uses_leaf_offsets_past_a_dropped_column(tmp_path):
    # OBJECTID (bigint), a dropped 8-byte column, SURFACEROUGHNESS (float), then Tract (varchar).
    fixed = struct.pack("<q", 5) + struct.pack("<q", 12005000600) + struct.pack("<d", 0.35)
    text = b"12005000600"
    fixed_end = 4 + len(fixed)
    record = (bytes([0x30, 0x00]) + struct.pack("<H", fixed_end) + fixed + struct.pack("<H", 4) + bytes([0])
              + struct.pack("<H", 1) + struct.pack("<H", fixed_end + 7 + len(text)) + text)
    schema = [
        hazus_db.Column(1, "OBJECTID", hazus_db.BIGINT, 8, 19, 0, 4, 1),
        hazus_db.Column(2, "Tract", hazus_db.VARCHAR, 11, 0, 0, -1, 2),
        hazus_db.Column(3, "SURFACEROUGHNESS", hazus_db.FLOAT, 8, 53, 0, 20, 4),
    ]
    path = _database(tmp_path, [record])
    with hazus_db.HazusDatabase(path) as database:
        row = database.decode_record(next(database.records(0)), schema)
    assert row == {"OBJECTID": 5, "Tract": "12005000600", "SURFACEROUGHNESS": 0.35}


def test_decode_record_reads_a_number_stored_in_a_column_now_listed_as_text(tmp_path):
    # Tract was a bigint, then altered to varchar(11) without rewriting the rows.
    fixed = struct.pack("<q", 5) + struct.pack("<q", 12005000600) + struct.pack("<d", 0.35)
    fixed_end = 4 + len(fixed)
    record = bytes([0x10, 0x00]) + struct.pack("<H", fixed_end) + fixed + struct.pack("<H", 3) + bytes([0])
    schema = [
        hazus_db.Column(1, "OBJECTID", hazus_db.BIGINT, 8, 19, 0, 4, 1, hazus_db.BIGINT, 0),
        hazus_db.Column(2, "Tract", hazus_db.VARCHAR, 11, 0, 0, 12, 2, hazus_db.BIGINT, 0),
        hazus_db.Column(3, "SURFACEROUGHNESS", hazus_db.FLOAT, 8, 53, 0, 20, 3, hazus_db.FLOAT, 0),
    ]
    path = _database(tmp_path, [record])
    with hazus_db.HazusDatabase(path) as database:
        row = database.decode_record(next(database.records(0)), schema)
    assert row == {"OBJECTID": 5, "Tract": "12005000600", "SURFACEROUGHNESS": 0.35}


# Hurricane simulation


def _storm(year, number, tracts, gusts_mph):
    tenths = [int(round(g * 10)) for g in gusts_mph]
    return (struct.pack("<ihh", year, number, len(tracts)) + struct.pack(f"<{len(tracts)}h", *tracts)
            + struct.pack(f"<{len(tenths)}h", *tenths))


def test_annual_max_histogram_keeps_each_years_highest_gust(tmp_path):
    path = tmp_path / "storms.bin"
    path.write_bytes(_storm(1, 1, [1, 2], [60, 80]) + _storm(1, 2, [1], [70]) + _storm(2, 1, [1], [55]))
    histogram, last_year = wind.annual_max_histogram(path, tract_count=2)
    assert last_year == 2
    assert histogram[1, 700] == 1 and histogram[1, 550] == 1 and histogram[1, 600] == 0
    assert histogram[2, 800] == 1

    levels = wind.levels_from_histogram(histogram, years=4, periods=(2, 4))
    # Tract 1 reaches 55 mph in 2 of 4 years and 70 mph in 1. Tract 2 reaches 80 mph in 1.
    assert levels[1].tolist() == pytest.approx([55.0, 70.0])
    assert np.isnan(levels[2, 0]) and levels[2, 1] == pytest.approx(80.0)


def test_annual_max_histogram_rejects_a_cut_off_file(tmp_path):
    path = tmp_path / "storms.bin"
    path.write_bytes(_storm(1, 1, [1, 2], [60, 80])[:-2])
    with pytest.raises(ValueError):
        wind.annual_max_histogram(path, tract_count=2)


# Return periods and homes


def test_interpolate_period_is_linear_in_log_return_period():
    levels = pd.DataFrame({"hazus_20": [60.0], "hazus_50": [80.0]})
    expected = 60 + 20 * np.log(25 / 20) / np.log(50 / 20)
    assert wind.interpolate_period(levels, (10, 20, 50), 25, "hazus_")[0] == pytest.approx(expected)


def test_read_conus404_keeps_nearby_land_cells_in_mph(tmp_path):
    rows = []
    for lat, lon, water in [(30.0, -85.5, 0), (30.0, -85.6, 1), (40.0, -100.0, 0)]:
        row = {"latitude": lat, "longitude": lon, "water": water}
        row.update({f"rp_{p}_3sec_gust": 10.0 + p / 100 for p in wind.CONUS404_PERIODS})
        rows.append(row)
    path = tmp_path / "conus404.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    cells = wind.read_conus404(path, np.array([30.0]), np.array([-85.5]))
    assert len(cells) == 1
    assert cells.loc[0, "conus404_100"] == pytest.approx(11.0 * wind.MS_TO_MPH)


def test_home_hazard_takes_the_higher_source_at_each_period():
    inventory = pd.DataFrame({
        "home_id": ["coast", "inland"], "county": ["Bay", "Jackson"],
        "latitude": [29.95, 30.8], "longitude": [-85.42, -85.2],
        "block_group": ["120050006001", "120632101001"],
    })
    tracts = pd.DataFrame({"tract_index": [1, 2], "tract": ["12005000600", "12063210100"]})
    for period in wind.PERIODS:
        tracts[f"hazus_{period}"] = [50.0 + period / 10, np.nan if period == 10 else 40.0]
        tracts[f"simulation_{period}"] = [55.0 + period / 10, np.nan]
    cells = pd.DataFrame({"latitude": [29.95, 30.8], "longitude": [-85.42, -85.2]})
    for period in wind.CONUS404_PERIODS:
        cells[f"conus404_{period}"] = [45.0, 45.0]

    homes = wind.home_hazard(inventory, tracts, cells).set_index("home_id")
    assert homes.loc["coast", "gust_100"] == 60.0 and homes.loc["coast", "gust_source_100"] == "hazus"
    assert homes.loc["coast", "gust_high_100"] == 65.0
    # Inland, Hazus is under 50 mph (missing) at 10 years and lower than CONUS404 at 25.
    assert homes.loc["inland", "gust_10"] == 45.0 and homes.loc["inland", "gust_source_10"] == "conus404"
    assert homes.loc["inland", "gust_25"] == 45.0 and homes.loc["inland", "gust_source_25"] == "conus404"
    assert homes.loc["inland", "gust_high_25"] == 45.0
    assert homes.loc["coast", "conus404_km"] == pytest.approx(0, abs=1e-6)


def test_decode_record_reads_bit_and_datetime_columns(tmp_path):
    # A datetime (2024-11-16 12:00:00) at offset 4, then a byte holding two bit columns.
    days = (__import__("datetime").date(2024, 11, 16) - __import__("datetime").date(1900, 1, 1)).days
    fixed = struct.pack("<iI", 12 * 3600 * 300, days) + bytes([0b10])
    fixed_end = 4 + len(fixed)
    record = bytes([0x10, 0x00]) + struct.pack("<H", fixed_end) + fixed + struct.pack("<H", 3) + bytes([0])
    schema = [
        hazus_db.Column(1, "SchemeCreated", hazus_db.DATETIME, 8, 23, 3, 4, 1, hazus_db.DATETIME, 0, 0),
        hazus_db.Column(2, "Updateable", hazus_db.BIT, 1, 1, 0, 12, 2, hazus_db.BIT, 0, 0),
        hazus_db.Column(3, "Other", hazus_db.BIT, 1, 1, 0, 12, 3, hazus_db.BIT, 0, 1),
    ]
    path = _database(tmp_path, [record])
    with hazus_db.HazusDatabase(path) as database:
        row = database.decode_record(next(database.records(0)), schema)
    assert row == {"SchemeCreated": "2024-11-16 12:00:00", "Updateable": False, "Other": True}
