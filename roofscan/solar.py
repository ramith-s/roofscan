"""Usable roof area, shading from taller neighbours, and solar capacity per roof.

All numbers here are planning-level estimates, not an installer's site survey.
The assumptions are explicit and can be overridden per estate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shapely
from shapely.affinity import translate
from shapely.strtree import STRtree


@dataclass(frozen=True)
class RoofAssumption:
    usable_fraction: float  # share of the footprint that can carry panels
    m2_per_kwp: float  # roof area needed per kW of panels
    note: str


# "About 100 sq ft (9.3 m2) per kW" is the common Indian rule of thumb for flat
# roofs with tilted rows; flush-mounted panels on sheds need less spacing.
DEFAULT_ASSUMPTIONS: dict[str, RoofAssumption] = {
    "rcc": RoofAssumption(
        0.60,
        10.0,
        "Flat concrete roof: tilted rows need spacing; water tanks, stair rooms and "
        "parapet setbacks take space.",
    ),
    "metal": RoofAssumption(
        0.75, 7.0, "Metal sheet shed: panels mounted flush on the sheets, little row spacing."
    ),
    "asbestos": RoofAssumption(
        0.0,
        7.0,
        "Asbestos cement sheets are fragile and hazardous to drill: counted as zero until "
        "the roof is replaced or strengthened.",
    ),
    "other": RoofAssumption(0.50, 10.0, "Tiled or mixed roof: conservative share."),
}
UNKNOWN_MATERIAL = "other"  # assumption used when a roof has no label or prediction yet
REROOF_AS = "metal"  # what an asbestos roof is assumed to become if replaced

WINTER_SOLSTICE_DOY = 355
SHADE_HOURS = (9.0, 12.0, 15.0)  # local solar time
MAX_SHADOW_M = 80.0


def sun_position(lat_deg: float, day_of_year: int, solar_hour: float) -> tuple[float, float]:
    """Sun elevation and azimuth (degrees; azimuth clockwise from north)."""
    decl = math.radians(23.45 * math.sin(math.radians(360.0 * (284 + day_of_year) / 365.0)))
    lat = math.radians(lat_deg)
    hour_angle = math.radians(15.0 * (solar_hour - 12.0))
    sin_el = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(hour_angle)
    el = math.asin(max(-1.0, min(1.0, sin_el)))
    cos_az = (math.sin(decl) - math.sin(el) * math.sin(lat)) / max(
        1e-9, math.cos(el) * math.cos(lat)
    )
    az = math.degrees(math.acos(max(-1.0, min(1.0, cos_az))))
    if hour_angle > 0:
        az = 360.0 - az
    return math.degrees(el), az


def shadow_polygon(footprint, height_diff_m: float, elevation_deg: float, azimuth_deg: float):
    """Shadow cast by a block of ``height_diff_m`` on a plane at the lower roof's height."""
    if height_diff_m <= 0 or elevation_deg <= 0:
        return None
    length = min(height_diff_m / math.tan(math.radians(elevation_deg)), MAX_SHADOW_M)
    az = math.radians(azimuth_deg)
    dx, dy = -math.sin(az) * length, -math.cos(az) * length  # away from the sun
    moved = translate(footprint, xoff=dx, yoff=dy)
    return shapely.union(footprint, moved).convex_hull


def shade_fractions(
    footprints_xy: list,
    heights: np.ndarray,
    lat_deg: float,
    day_of_year: int = WINTER_SOLSTICE_DOY,
    hours: tuple[float, ...] = SHADE_HOURS,
) -> np.ndarray:
    """Average share of each roof shaded by taller neighbours.

    Uses winter-solstice sun positions, when shadows are longest at this latitude, so
    the result is a conservative (pessimistic) shading estimate. Roofs with unknown
    height neither cast nor receive shade.
    """
    n = len(footprints_xy)
    out = np.zeros(n)
    if n == 0:
        return out
    heights = np.asarray(heights, dtype=float)
    suns = [sun_position(lat_deg, day_of_year, h) for h in hours]
    tree = STRtree(footprints_xy)
    for i, roof in enumerate(footprints_xy):
        if not math.isfinite(heights[i]) or roof.area <= 0:
            continue
        near = tree.query(roof.buffer(MAX_SHADOW_M))
        taller = [
            j for j in near if j != i and math.isfinite(heights[j]) and heights[j] > heights[i]
        ]
        if not taller:
            continue
        shaded = []
        for el, az in suns:
            shadows = [
                shadow_polygon(footprints_xy[j], heights[j] - heights[i], el, az) for j in taller
            ]
            shadows = [s for s in shadows if s is not None]
            if not shadows:
                shaded.append(0.0)
                continue
            covered = shapely.union_all(shadows).intersection(roof).area
            shaded.append(covered / roof.area)
        out[i] = float(np.mean(shaded))
    return np.clip(out, 0.0, 1.0)


def estimate_roofs(
    frame: pd.DataFrame,
    specific_yield_kwh_per_kwp: float | None,
    assumptions: dict[str, RoofAssumption] | None = None,
) -> pd.DataFrame:
    """Add usable area, kWp and yearly kWh for each roof.

    ``frame`` needs ``material``, ``area_m2`` and ``shade_fraction`` columns.
    """
    a = {**DEFAULT_ASSUMPTIONS, **(assumptions or {})}
    df = frame.copy()
    mat = df["material"].fillna(UNKNOWN_MATERIAL).where(df["material"].isin(a), UNKNOWN_MATERIAL)
    usable_frac = mat.map(lambda m: a[m].usable_fraction)
    m2_per_kwp = mat.map(lambda m: a[m].m2_per_kwp)

    df["usable_m2"] = (df["area_m2"] * usable_frac * (1.0 - df["shade_fraction"])).round(1)
    df["kwp"] = (df["usable_m2"] / m2_per_kwp).round(2)

    reroof = a[REROOF_AS]
    df["kwp_if_reroofed"] = np.where(
        mat == "asbestos",
        (
            df["area_m2"]
            * reroof.usable_fraction
            * (1.0 - df["shade_fraction"])
            / reroof.m2_per_kwp
        ).round(2),
        0.0,
    )
    if specific_yield_kwh_per_kwp:
        df["annual_kwh"] = (df["kwp"] * specific_yield_kwh_per_kwp).round(0)
    else:
        df["annual_kwh"] = np.nan

    flags = []
    for m, src, low in zip(
        mat,
        df.get("material_source", pd.Series("", index=df.index)),
        df.get("low_confidence", pd.Series(False, index=df.index)),
        strict=True,
    ):
        f = []
        if m == "asbestos":
            f.append("asbestos roof: needs replacement or a structural check before solar")
        if src == "none":
            f.append("material not classified yet (conservative assumption used)")
        elif src == "model" and bool(low):
            f.append("low-confidence prediction: check this roof")
        flags.append("; ".join(f))
    df["flags"] = flags
    return df
