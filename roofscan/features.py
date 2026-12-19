"""Turn per-building satellite statistics into model features.

Inputs per building (from ``roofscan fetch``):
  * Sentinel-2 surface reflectance, dry-season median composite, averaged over the
    footprint: ``B2_mean`` ... ``B12_mean`` and their spread ``B2_std`` ... ``B12_std``.
  * ``height_m`` from Google's Open Buildings 2.5D Temporal dataset.
  * Footprint shape from ``geo.buildings_frame``.

Why these help tell roofs apart: metal sheets reflect strongly across visible and SWIR,
asbestos cement is a flat mid-grey with relatively high SWIR, weathered concrete is
darker, and clay tiles are red (high B4 vs B2). Metal sheds are also big, long and
low; RCC buildings are smaller and often taller.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

BANDS: tuple[str, ...] = ("B2", "B3", "B4", "B8", "B11", "B12")
BAND_MEAN_COLS = [f"{b}_mean" for b in BANDS]
BAND_STD_COLS = [f"{b}_std" for b in BANDS]

DERIVED_COLS = ["ndvi", "ndbi", "brightness", "swir_ratio", "red_blue_ratio", "nir_red_ratio"]
SHAPE_COLS = ["log_area", "compactness", "elongation", "height_m"]

FEATURE_COLS: list[str] = BAND_MEAN_COLS + BAND_STD_COLS + DERIVED_COLS + SHAPE_COLS


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    b = b.where(b.abs() > 1e-9)
    return a / b


def feature_frame(buildings: pd.DataFrame) -> pd.DataFrame:
    """Return a float DataFrame with exactly ``FEATURE_COLS`` (NaN where data is missing)."""
    df = pd.DataFrame(index=buildings.index)
    for col in BAND_MEAN_COLS + BAND_STD_COLS + ["height_m", "compactness", "elongation"]:
        df[col] = pd.to_numeric(buildings[col], errors="coerce") if col in buildings else np.nan

    b2, b3, b4 = df["B2_mean"], df["B3_mean"], df["B4_mean"]
    b8, b11, b12 = df["B8_mean"], df["B11_mean"], df["B12_mean"]
    df["ndvi"] = _safe_div(b8 - b4, b8 + b4)
    df["ndbi"] = _safe_div(b11 - b8, b11 + b8)
    df["brightness"] = (b2 + b3 + b4) / 3.0
    df["swir_ratio"] = _safe_div(b12, b11)
    df["red_blue_ratio"] = _safe_div(b4, b2)
    df["nir_red_ratio"] = _safe_div(b8, b4)

    area = pd.to_numeric(buildings.get("area_m2", np.nan), errors="coerce")
    df["log_area"] = np.log1p(area)

    return df[FEATURE_COLS].astype(float)
