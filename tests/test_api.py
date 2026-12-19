import pytest
from fastapi.testclient import TestClient

from roofscan.api import create_app
from roofscan.sample import SAMPLE_ID


@pytest.fixture()
def client(data_dir):
    return TestClient(create_app(data_dir, readonly=False))


def test_lists_sample_estate(client):
    estates = client.get("/api/estates").json()
    assert [e["id"] for e in estates] == [SAMPLE_ID]
    assert estates[0]["synthetic"] is True


def test_unknown_estate_is_404(client):
    assert client.get("/api/estates/nope/buildings").status_code == 404


def test_buildings_geojson_before_and_after_training(client):
    fc = client.get(f"/api/estates/{SAMPLE_ID}/buildings").json()
    assert fc["type"] == "FeatureCollection" and len(fc["features"]) > 100
    assert "kwp" not in fc["features"][0]["properties"]
    assert client.get(f"/api/estates/{SAMPLE_ID}/summary").status_code == 404

    r = client.post(f"/api/estates/{SAMPLE_ID}/train")
    assert r.status_code == 200
    summary = client.get(f"/api/estates/{SAMPLE_ID}/summary").json()
    assert summary["total_kwp"] > 0 and summary["model"]["macro_f1"] > 0.5

    props = client.get(f"/api/estates/{SAMPLE_ID}/buildings").json()["features"][0]["properties"]
    assert props["material"] in {"rcc", "metal", "asbestos", "other"}
    assert client.get(f"/api/estates/{SAMPLE_ID}/sharing").json()["schema_version"] == 1
    assert client.get(f"/api/estates/{SAMPLE_ID}/metrics").json()["n_labels"] > 20


def test_label_round_trip_and_validation(client):
    url = f"/api/estates/{SAMPLE_ID}/labels/S-002"
    assert client.put(url, json={"material": "metal"}).status_code == 200
    assert client.get(f"/api/estates/{SAMPLE_ID}/labels").json()["S-002"] == "metal"
    assert client.put(url, json={"material": "gold"}).status_code == 422
    assert client.put(url, json={"material": None}).status_code == 200
    assert "S-002" not in client.get(f"/api/estates/{SAMPLE_ID}/labels").json()


def test_readonly_mode_blocks_writes(data_dir):
    ro = TestClient(create_app(data_dir, readonly=True))
    url = f"/api/estates/{SAMPLE_ID}/labels/S-002"
    assert ro.put(url, json={"material": "rcc"}).status_code == 403
    assert ro.post(f"/api/estates/{SAMPLE_ID}/train").status_code == 403
    assert ro.get("/api/health").json()["readonly"] is True
