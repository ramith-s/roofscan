"""Download building footprints, heights and Sentinel-2 statistics with Google Earth Engine.

Runs wherever Earth Engine is authenticated (Colab is easiest; see
``notebooks/fetch_estate.ipynb``). All heavy work happens on Earth Engine's servers;
only one row per building comes back.

Data used (all free for research and non-commercial use):
  * Google Open Buildings v3 polygons (footprints, 50 cm source imagery)
  * Google Open Buildings 2.5D Temporal v1 (building height, latest year)
  * Copernicus Sentinel-2 L2A surface reflectance (harmonized), dry-season median
"""

from __future__ import annotations

from datetime import datetime, timezone

from .config import Estate, EstatePaths, save_estate
from .features import BANDS
from .geo import write_geojson

OPEN_BUILDINGS = "GOOGLE/Research/open-buildings/v3/polygons"
OPEN_BUILDINGS_TEMPORAL = "GOOGLE/Research/open-buildings-temporal/v1"
SENTINEL2 = "COPERNICUS/S2_SR_HARMONIZED"
# Scene classification classes to drop: 3 cloud shadow, 8/9 cloud, 10 cirrus, 11 snow.
SCL_MASK_CLASSES = (3, 8, 9, 10, 11)
MAX_BUILDINGS = 5000  # Earth Engine's getInfo() limit for one request


def _ee():
    try:
        import ee  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise SystemExit("Install Earth Engine first: pip install 'roofscan[ee]'") from exc
    return ee


def init(project: str) -> None:
    ee = _ee()
    try:
        ee.Initialize(project=project)
    except Exception:  # pragma: no cover - interactive auth path
        ee.Authenticate()
        ee.Initialize(project=project)


def sentinel2_composite(region, start: str, end: str, max_cloud: float = 30.0):
    ee = _ee()

    def mask(img):
        scl = img.select("SCL")
        bad = scl.eq(SCL_MASK_CLASSES[0])
        for c in SCL_MASK_CLASSES[1:]:
            bad = bad.Or(scl.eq(c))
        return img.updateMask(bad.Not())

    col = (
        ee.ImageCollection(SENTINEL2)
        .filterBounds(region)
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
        .map(mask)
    )
    return col.select(list(BANDS)).median().multiply(0.0001), col.size()


def building_heights(region):
    ee = _ee()
    col = ee.ImageCollection(OPEN_BUILDINGS_TEMPORAL).filterBounds(region)
    latest = col.aggregate_max("system:time_start")
    mosaic = col.filter(ee.Filter.eq("system:time_start", latest)).mosaic()
    return mosaic.select("building_height"), latest


def parse_features(info: dict) -> list[dict]:
    """Convert Earth Engine getInfo() output into RoofScan building features."""
    out = []
    for f in info.get("features", []):
        p = f.get("properties", {})
        props = {
            "building_id": str(f.get("id") or p.get("full_plus_code")),
            "confidence": p.get("confidence"),
            "plus_code": p.get("full_plus_code"),
            "height_m": p.get("height_m"),
        }
        for band in BANDS:
            props[f"{band}_mean"] = p.get(f"{band}_mean")
            props[f"{band}_std"] = p.get(f"{band}_stdDev")
        out.append({"type": "Feature", "geometry": f["geometry"], "properties": props})
    return out


def fetch_estate(estate: Estate, paths: EstatePaths, project: str) -> dict:
    """Fetch every building in the estate's bounding box and write buildings.geojson."""
    ee = _ee()
    init(project)
    region = ee.Geometry.Rectangle(list(estate.bbox))

    buildings = (
        ee.FeatureCollection(OPEN_BUILDINGS)
        .filterBounds(region)
        .filter(ee.Filter.gte("confidence", estate.min_building_confidence))
    )
    n = buildings.size().getInfo()
    if n == 0:
        raise SystemExit("No buildings found in this bounding box. Check estate.json bbox.")
    if n > MAX_BUILDINGS:
        raise SystemExit(f"{n} buildings is more than {MAX_BUILDINGS}; use a smaller bbox.")

    s2, n_images = sentinel2_composite(region, estate.composite_start, estate.composite_end)
    stats = s2.reduceRegions(
        collection=buildings,
        reducer=ee.Reducer.mean().combine(ee.Reducer.stdDev(), sharedInputs=True),
        scale=10,
        tileScale=4,
    )
    height, height_time = building_heights(region)
    stats = height.reduceRegions(
        collection=stats,
        reducer=ee.Reducer.median().setOutputs(["height_m"]),
        scale=2,
        tileScale=4,
    )

    features = parse_features(stats.getInfo())
    write_geojson(paths.buildings, features)

    meta = {
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "buildings": len(features),
        "sentinel2_images": n_images.getInfo(),
        "height_year": datetime.fromtimestamp(height_time.getInfo() / 1000, tz=timezone.utc).year,
    }
    estate.notes = [n for n in estate.notes if not n.startswith("fetch:")] + [
        f"fetch: {meta['buildings']} buildings, {meta['sentinel2_images']} Sentinel-2 images "
        f"({estate.composite_start} to {estate.composite_end}), heights from "
        f"{meta['height_year']}, fetched {meta['fetched_at']}"
    ]
    save_estate(estate, paths)
    return meta
