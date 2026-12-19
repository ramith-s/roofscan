import pytest
from shapely.geometry import box, shape

from roofscan.fetch import parse_features
from roofscan.geo import LocalProjection
from roofscan.pvgis import parse_response, request_params


def test_pvgis_response_is_parsed():
    data = {
        "inputs": {
            "meteo_data": {"radiation_db": "PVGIS-SARAH3"},
            "mounting_system": {"fixed": {"slope": {"value": 12}, "azimuth": {"value": 0}}},
        },
        "outputs": {"totals": {"fixed": {"E_y": 1534.27}}},
    }
    out = parse_response(data)
    assert out["specific_yield_kwh_per_kwp"] == 1534.3
    assert out["tilt_deg"] == 12
    assert out["radiation_db"] == "PVGIS-SARAH3"


def test_pvgis_bad_response_raises():
    with pytest.raises(ValueError):
        parse_response({"outputs": {}})


def test_pvgis_asks_for_one_kwp_with_optimal_angles():
    p = request_params(10.92, 76.96)
    assert p["peakpower"] == 1 and p["optimalangles"] == 1 and p["outputformat"] == "json"


def test_earth_engine_output_is_converted():
    info = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "0000000000000000abcd",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [76.95, 10.91],
                            [76.9501, 10.91],
                            [76.9501, 10.9101],
                            [76.95, 10.9101],
                            [76.95, 10.91],
                        ]
                    ],
                },
                "properties": {
                    "confidence": 0.81,
                    "full_plus_code": "7J4VWX9X+2X",
                    "B2_mean": 0.12,
                    "B2_stdDev": 0.01,
                    "height_m": 7.5,
                },
            }
        ],
    }
    feats = parse_features(info)
    p = feats[0]["properties"]
    assert p["building_id"] == "0000000000000000abcd"
    assert p["B2_mean"] == 0.12 and p["B2_std"] == 0.01
    assert p["B12_mean"] is None  # missing bands become None, not an error
    assert p["height_m"] == 7.5


def test_local_projection_round_trip_and_area():
    proj = LocalProjection(76.96, 10.92)
    sq = box(76.96, 10.92, 76.961, 10.921)  # ~109 m x ~111 m
    xy = proj.to_xy(sq)
    assert xy.area == pytest.approx(109.3 * 110.6, rel=0.01)
    back = proj.to_lonlat(xy)
    assert back.equals_exact(shape(sq.__geo_interface__), tolerance=1e-9)
