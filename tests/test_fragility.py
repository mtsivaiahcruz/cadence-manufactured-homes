import numpy as np
import pandas as pd
import pytest

from cadence_mh import fragility as fr
from cadence_mh.wind import PERIODS

WINDS = [50, 55, 60]


def _tables():
    types = pd.DataFrame({
        "wbID": [1, 2, 3, 4],
        "sbtName": ["MH94HUDII", "MH94HUDII", "MH94HUDII", "MHPHUD"],
        "charDescription": ["shtnomtdno", "shtnomtdys", "shtysmtdno", "rsgabtnail"],
        "nWindChar": [2, 2, 2, 7],
        "CaseID": [3, 3, 3, 0],  # the last is not a manufactured home type
    })
    terrain = pd.DataFrame({"TERRAINID": [1, 2], "SURFACEROUGHNESS": [0.03, 0.35], "SRDescription": ["Open", "Suburban"]})
    rows = []
    for wb in (1, 2, 3, 4):
        for terrain_id, roughness_factor in ((1, 1.0), (2, 0.5)):
            for measure in range(1, 8):
                tie_factor = 0.5 if wb == 2 else 1.0
                row = {"wbID": wb, "TERRAINID": terrain_id, "DamLossDescID": measure}
                for w in WINDS:
                    # Lower damage states are more likely, so slight > moderate > severe > total.
                    row[f"WS{w}"] = (w / 100) * roughness_factor * tie_factor / measure
                rows.append(row)
    return types, terrain, pd.DataFrame(rows)


def test_tidy_curves_keeps_manufactured_home_types_and_labels_them():
    curves = fr.tidy_curves(*_tables())
    combos = curves[["hazus_class", "shutters", "tie_downs"]].drop_duplicates()
    assert len(combos) == 3
    assert set(curves["z0"]) == {0.03, 0.35}
    assert set(curves["measure"]) == set(fr.MEASURES.values())
    value = curves.query("tie_downs and not shutters and terrain_id == 1 and measure == 'p_slight' and wind_mph == 60")
    assert value["value"].item() == pytest.approx(0.6 * 0.5)


def test_check_curves_finds_no_problems_in_well_formed_curves():
    assert all(count == 0 for count in fr.check_curves(fr.tidy_curves(*_tables())).values())


def test_evaluate_interpolates_in_wind_and_roughness():
    array = np.zeros((1, 2, 2, 1, 3))
    array[0, :, 0, 0] = [0.50, 0.55, 0.60]  # open terrain
    array[0, :, 1, 0] = [0.25, 0.275, 0.30]  # rougher
    z0_axis, winds = np.array([0.03, 0.35]), np.array(WINDS)
    gust = np.array([57.5, 57.5, 40.0, 70.0, np.nan])
    z0 = np.array([0.03, 0.19, 0.03, 1.0, 0.03])
    out = fr.evaluate(array, z0_axis, winds, np.zeros(5, int), np.zeros(5, int), z0, gust)[:, 0]
    assert out[0] == pytest.approx(0.575)
    assert out[1] == pytest.approx(0.5 * 0.575 + 0.5 * 0.2875)
    assert out[2] == pytest.approx(0.50)  # under the lowest speed takes the lowest point
    assert out[3] == pytest.approx(0.30)  # over the highest speed and roughness takes the end
    assert np.isnan(out[4])


def test_home_fragility_gives_each_home_both_tie_down_states():
    curves = fr.tidy_curves(*_tables())
    inventory = pd.DataFrame({"home_id": ["a", "b"], "county": ["Bay", "Jackson"], "hazus_class": ["MH94HUDII", "MHPHUD"]})
    hazard = pd.DataFrame({"home_id": ["a", "b"], "county": ["Bay", "Jackson"], "tract": ["12005000600", "12063210100"]})
    for period in PERIODS:
        hazard[f"gust_{period}"] = 55.0
        hazard[f"gust_high_{period}"] = 60.0
    roughness = pd.DataFrame({"tract": ["12005000600"], "z0": [0.03]})
    results = fr.home_fragility(inventory, hazard, roughness, curves)
    # Home b's class has no manufactured home curves in this test, so only home a is kept.
    assert set(results["home_id"]) == {"a"}
    assert len(results) == 2 * len(PERIODS) * 2  # cases x periods x tie-down states
    row = results.query("case == 'main' and period == 100")
    tied = row[row["tie_downs"]]["p_slight"].item()
    loose = row[~row["tie_downs"]]["p_slight"].item()
    assert loose == pytest.approx(0.55) and tied == pytest.approx(0.275)
    summary = fr.summarize(results)
    assert set(summary["tie_downs"]) == {False, True}
