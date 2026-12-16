import numpy as np
import pandas as pd

from cadence_mh import parks


def _parks():
    return pd.DataFrame({
        "permit": ["03-1", "03-2", "32-3", "32-4"],
        "county_fips": ["12005", "12005", "12063", "12063"],
        "park_name": ["A", "B", "C", "D"],
        "city": ["Panama City", "Panama City", "Marianna", "Sneads"],
        "spaces": [100, 10, 20, 5],
    })


def _geocodes():
    return pd.DataFrame({
        "permit": ["03-1", "03-2", "32-3"],
        "longitude": [-85.60, -85.62, -85.20],
        "latitude": [30.15, 30.17, 30.78],
        # park B was geocoded into Gulf County, so it's moved
        "census_block": ["120050011001001", "120459602002028", "120632107001016"],
    })


def _nsi_homes(points):
    return pd.DataFrame({
        "fd_id": [str(k) for k in range(len(points))],
        "x": [p[0] for p in points],
        "y": [p[1] for p in points],
        "cbfips": ["120632104001042"] * len(points),
    })


def test_locate_parks_falls_back_to_town_then_county():
    located = parks.locate_parks(_parks(), _geocodes()).set_index("permit")
    assert located.at["03-1", "location_quality"] == "park_address"
    # B's geocode was in another county, so it takes A's spot, the placed park in the same town
    assert located.at["03-2", "location_quality"] == "same_town"
    assert np.isclose(located.at["03-2", "longitude"], -85.60)
    # D has no placed park in Sneads, so it takes the county's average
    assert located.at["32-4", "location_quality"] == "same_county"
    assert np.isclose(located.at["32-4", "longitude"], -85.20)


def test_search_radius_grows_with_spaces():
    radius = parks.search_radius_km([100, 400])
    assert 0.18 < radius[0] < 0.20
    assert np.isclose(radius[1], 2 * radius[0])


def test_nsi_homes_on_site_are_not_added_again():
    located = parks.locate_parks(_parks(), _geocodes())
    # 30 NSI homes right at park A, one far away
    homes = _nsi_homes([(-85.60, 30.15)] * 30 + [(-86.5, 30.9)])
    extra = parks.park_homes(located, homes)
    per_park = extra.groupby(extra["fd_id"].str.split("_").str[1]).size()
    # A: 100 spaces, 30 already in NSI. B shares A's spot and gets capped at its 10 spaces.
    assert per_park["03-1"] == 70
    assert "03-2" not in per_park.index
    assert per_park["32-3"] == 20
    assert per_park["32-4"] == 5
    assert (extra["source"] == "fdoh_park").all()
    assert extra["block_group"].str.len().eq(12).all()


def test_park_homes_without_a_geocoded_block_take_the_nearest_nsi_home_block():
    located = parks.locate_parks(_parks(), _geocodes())
    homes = _nsi_homes([(-85.2, 30.78)])
    extra = parks.park_homes(located, homes)
    sneads = extra[extra["fd_id"].str.startswith("park_32-4_")]
    assert set(sneads["block_group"]) == {"120632104001"}


def test_read_park_list_keeps_study_counties_with_home_spaces(tmp_path):
    frame = pd.DataFrame({
        "Permit Number": ["03-1", "03-2", "01-3"],
        "County Name": ["Bay", "Bay ", "Alachua"],
        "Company Name": ["A", "B", "C"],
        "Location City": ["Panama City", "Panama City", "Gainesville"],
        "Number Mobile Home Spaces": [12, 0, 400],
    })
    path = tmp_path / "parks.xlsx"
    frame.to_excel(path, index=False)
    result = parks.read_park_list(path)
    assert list(result["permit"]) == ["03-1"]
    assert list(result["county_fips"]) == ["12005"]


def test_read_geocodes_keeps_matches(tmp_path):
    path = tmp_path / "GeocodeResults.csv"
    path.write_text(
        '"03-1","1 Main St, Panama City, FL, 32401","Match","Exact","1 MAIN ST","-85.6,30.15","1","L","12","005","001100","1009"\n'
        '"03-2","2 Main St, Panama City, FL, 32401","No_Match"\n'
    )
    result = parks.read_geocodes(path)
    assert list(result["permit"]) == ["03-1"]
    assert result.at[0, "census_block"] == "120050011001009"
