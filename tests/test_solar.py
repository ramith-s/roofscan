import math

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from roofscan.solar import estimate_roofs, shade_fractions, sun_position

LAT = 10.92  # Coimbatore


def test_winter_noon_sun_is_due_south_at_expected_height():
    el, az = sun_position(LAT, 355, 12.0)
    assert az == pytest.approx(180.0, abs=0.5)
    # noon elevation = 90 - latitude + declination (declination ~ -23.4 deg)
    assert el == pytest.approx(90 - LAT - 23.44, abs=0.3)


def test_morning_sun_is_east_and_afternoon_west():
    _, az_am = sun_position(LAT, 355, 9.0)
    _, az_pm = sun_position(LAT, 355, 15.0)
    assert 90 < az_am < 180
    assert 180 < az_pm < 270
    assert az_am + az_pm == pytest.approx(360.0, abs=0.5)  # symmetric about noon


def test_tall_building_to_the_south_shades_low_roof_in_winter():
    low = box(0, 0, 20, 20)  # 20 x 20 m roof
    tall_south = box(0, -25, 20, -5)  # 5 m gap to the south
    shade = shade_fractions([low, tall_south], np.array([4.0, 30.0]), LAT)
    assert shade[0] > 0.2
    assert shade[1] == 0.0  # the tall one is never shaded by the low one


def test_tall_building_to_the_north_does_not_shade_in_winter():
    low = box(0, 0, 20, 20)
    tall_north = box(0, 25, 20, 45)
    shade = shade_fractions([low, tall_north], np.array([4.0, 30.0]), LAT)
    assert shade[0] == 0.0


def test_unknown_heights_mean_no_shading():
    shade = shade_fractions([box(0, 0, 10, 10), box(0, -15, 10, -5)], np.array([np.nan, 30]), LAT)
    assert shade[0] == 0.0


def _frame(materials, sources=None):
    n = len(materials)
    return pd.DataFrame(
        {
            "material": materials,
            "material_source": sources or ["label"] * n,
            "low_confidence": [False] * n,
            "area_m2": [1000.0] * n,
            "shade_fraction": [0.0] * n,
        }
    )


def test_capacity_follows_material_assumptions():
    out = estimate_roofs(_frame(["metal", "rcc"]), 1500.0)
    metal, rcc = out.iloc[0], out.iloc[1]
    assert metal["kwp"] == pytest.approx(1000 * 0.75 / 7.0, rel=1e-3)
    assert rcc["kwp"] == pytest.approx(1000 * 0.60 / 10.0, rel=1e-3)
    assert metal["annual_kwh"] == pytest.approx(metal["kwp"] * 1500, rel=1e-3)


def test_asbestos_counts_zero_but_reports_reroof_potential():
    out = estimate_roofs(_frame(["asbestos"]), 1500.0).iloc[0]
    assert out["kwp"] == 0
    assert out["kwp_if_reroofed"] > 0
    assert "asbestos" in out["flags"]


def test_unclassified_roof_uses_conservative_assumption_and_is_flagged():
    out = estimate_roofs(_frame([None], ["none"]), 1500.0).iloc[0]
    assert out["kwp"] == pytest.approx(1000 * 0.5 / 10.0, rel=1e-3)
    assert "not classified" in out["flags"]


def test_no_yield_means_no_energy_estimate():
    out = estimate_roofs(_frame(["metal"]), None).iloc[0]
    assert math.isnan(out["annual_kwh"])
