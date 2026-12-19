"""Small geometry helpers: GeoJSON I/O and a local metric projection.

An industrial estate is ~1 km across, so a local equirectangular projection around the
estate centre is accurate to well under 1% and avoids a heavy GIS dependency.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import mapping, shape

M_PER_DEG_LAT = 110_574.0
M_PER_DEG_LON_EQUATOR = 111_320.0


class LocalProjection:
    """Degrees <-> metres around a reference point (x = east, y = north)."""

    def __init__(self, lon0: float, lat0: float) -> None:
        self.lon0 = lon0
        self.lat0 = lat0
        self.kx = M_PER_DEG_LON_EQUATOR * math.cos(math.radians(lat0))
        self.ky = M_PER_DEG_LAT

    def to_xy(self, geom):
        def fwd(coords: np.ndarray) -> np.ndarray:
            out = np.empty_like(coords)
            out[:, 0] = (coords[:, 0] - self.lon0) * self.kx
            out[:, 1] = (coords[:, 1] - self.lat0) * self.ky
            return out

        return shapely.transform(geom, fwd)

    def to_lonlat(self, geom):
        def inv(coords: np.ndarray) -> np.ndarray:
            out = np.empty_like(coords)
            out[:, 0] = coords[:, 0] / self.kx + self.lon0
            out[:, 1] = coords[:, 1] / self.ky + self.lat0
            return out

        return shapely.transform(geom, inv)


def read_geojson(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_geojson(path: Path, features: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fc = {"type": "FeatureCollection", "features": features}
    Path(path).write_text(json.dumps(fc, separators=(",", ":")), encoding="utf-8")


def buildings_frame(geojson: dict, projection: LocalProjection) -> pd.DataFrame:
    """Turn a buildings FeatureCollection into a DataFrame with shape features.

    Adds: ``geometry`` (lon/lat), ``geom_xy`` (metres), ``area_m2``, ``perimeter_m``,
    ``compactness`` (1 = circle) and ``elongation`` (long side / short side of the
    minimum rotated rectangle).
    """
    rows = []
    for feat in geojson.get("features", []):
        props = dict(feat.get("properties") or {})
        if "building_id" not in props:
            raise ValueError("every building feature needs a 'building_id' property")
        geom = shape(feat["geometry"])
        geom_xy = projection.to_xy(geom)
        area = float(geom_xy.area)
        perim = float(geom_xy.length)
        rect = geom_xy.minimum_rotated_rectangle
        sides = _rect_sides(rect)
        props.update(
            geometry=geom,
            geom_xy=geom_xy,
            area_m2=area,
            perimeter_m=perim,
            compactness=(4 * math.pi * area / (perim * perim)) if perim > 0 else 0.0,
            elongation=(max(sides) / min(sides)) if min(sides) > 0 else 1.0,
        )
        rows.append(props)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["building_id"] = df["building_id"].astype(str)
    return df.set_index("building_id", drop=False)


def _rect_sides(rect) -> tuple[float, float]:
    coords = list(rect.exterior.coords) if rect.geom_type == "Polygon" else []
    if len(coords) < 4:
        return (1.0, 1.0)
    a = math.dist(coords[0], coords[1])
    b = math.dist(coords[1], coords[2])
    return (a, b)


def feature(geom, properties: dict) -> dict:
    return {"type": "Feature", "geometry": mapping(geom), "properties": properties}
