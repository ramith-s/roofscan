"""Generate a clearly synthetic sample estate for demos and tests.

The sample sits in the Arabian Sea (10.92 N, 74.90 E): Coimbatore's latitude, so sun
angles are realistic, but deliberately not on land so nobody mistakes it for a real
place. The app shows synthetic estates without a basemap and with a banner.

Spectra are drawn from made-up per-material distributions with pixel mixing and a
shared per-block offset (so spatial cross-validation behaves like it would on real
data). Nothing here is a measurement.
"""

from __future__ import annotations

import csv
import math

import numpy as np
from shapely.affinity import rotate
from shapely.geometry import box

from .config import Estate, EstatePaths, save_estate
from .features import BANDS
from .geo import LocalProjection, feature, write_geojson

SAMPLE_ID = "sample-estate"
LON0, LAT0 = 74.90, 10.92

# Invented class means for B2, B3, B4, B8, B11, B12 (surface reflectance, 0-1).
CLASS_SPECTRA = {
    "metal": [0.140, 0.160, 0.180, 0.240, 0.260, 0.220],
    "asbestos": [0.110, 0.120, 0.140, 0.200, 0.270, 0.240],
    "rcc": [0.090, 0.100, 0.120, 0.180, 0.240, 0.210],
    "other": [0.070, 0.090, 0.140, 0.210, 0.280, 0.220],
}
VEGETATION = [0.04, 0.07, 0.05, 0.35, 0.20, 0.10]
GROUND = [0.10, 0.13, 0.16, 0.23, 0.30, 0.26]

MAIN_MIX = {"metal": 0.40, "asbestos": 0.25, "rcc": 0.25, "other": 0.10}
SECOND_MIX = {"rcc": 0.6, "other": 0.4}


def _size(rng: np.random.Generator, material: str) -> tuple[float, float, float]:
    """(width, length, height) in metres."""
    if material == "metal":
        return rng.uniform(15, 24), rng.uniform(32, 52), rng.uniform(7, 10)
    if material == "asbestos":
        return rng.uniform(12, 20), rng.uniform(22, 38), rng.uniform(5, 8)
    if material == "rcc":
        floors = rng.integers(1, 5)
        return rng.uniform(10, 18), rng.uniform(12, 22), 1.0 + 3.3 * floors
    return rng.uniform(8, 12), rng.uniform(9, 15), rng.uniform(4, 6)


def _spectrum(rng, material, area, block_offset):
    base = np.array(CLASS_SPECTRA[material])
    veg = rng.beta(1.5, 8.0) * 0.5
    ground = min(0.6, 150.0 / max(area, 1.0)) * rng.uniform(0.5, 1.0)
    mix = (1 - veg - ground) * base + veg * np.array(VEGETATION) + ground * np.array(GROUND)
    mean = mix + block_offset + rng.normal(0, 0.016, size=len(BANDS))
    std = 0.008 + 0.03 * (veg + ground) + np.abs(rng.normal(0, 0.004, size=len(BANDS)))
    return np.clip(mean, 0.005, 0.6), std


def generate(paths: EstatePaths, seed: int = 7, label_share: float = 0.6) -> Estate:
    rng = np.random.default_rng(seed)
    proj = LocalProjection(LON0, LAT0)
    features, truth, consumption = [], [], []
    block_w, block_h, road = 64.0, 60.0, 12.0
    n_bx, n_by = 8, 6
    x0 = -(n_bx * (block_w + road)) / 2
    y0 = -(n_by * (block_h + road)) / 2
    bid = 0

    for bx in range(n_bx):
        for by in range(n_by):
            block_offset = rng.normal(0, 0.008, size=len(BANDS))
            bx0 = x0 + bx * (block_w + road)
            by0 = y0 + by * (block_h + road)
            for plot in range(2):
                px0 = bx0 + plot * block_w / 2 + 2
                pw, ph = block_w / 2 - 4, block_h - 4
                materials = [rng.choice(list(MAIN_MIX), p=list(MAIN_MIX.values()))]
                if rng.random() < 0.4:
                    materials.append(rng.choice(list(SECOND_MIX), p=list(SECOND_MIX.values())))
                cursor = by0 + 2
                for mat in materials:
                    w, length, h = _size(rng, mat)
                    w = min(w, pw)
                    length = min(length, by0 + 2 + ph - cursor)
                    if length < 6:
                        break
                    geom = box(px0 + (pw - w) / 2, cursor, px0 + (pw + w) / 2, cursor + length)
                    geom = rotate(geom, rng.normal(0, 2.0), origin="centroid")
                    cursor += length + 3
                    area = geom.area
                    mean, std = _spectrum(rng, mat, area, block_offset)
                    bid += 1
                    b_id = f"S-{bid:03d}"
                    props = {
                        "building_id": b_id,
                        "confidence": round(rng.uniform(0.75, 0.98), 3),
                        "height_m": round(float(h + rng.normal(0, 0.6)), 1),
                    }
                    for band, m, s in zip(BANDS, mean, std, strict=True):
                        props[f"{band}_mean"] = round(float(m), 4)
                        props[f"{band}_std"] = round(float(s), 4)
                    features.append(feature(proj.to_lonlat(geom), props))
                    truth.append((b_id, mat))
                    intensity = {"metal": 110, "asbestos": 170, "rcc": 260, "other": 130}[mat]
                    use = area * intensity * rng.uniform(0.4, 1.8)
                    consumption.append((b_id, round(float(use), 0)))

    paths.root.mkdir(parents=True, exist_ok=True)
    write_geojson(paths.buildings, features)

    xs = [c for f in features for ring in [f["geometry"]["coordinates"][0]] for c in ring]
    lons = [c[0] for c in xs]
    lats = [c[1] for c in xs]
    pad = 0.0005
    estate = Estate(
        id=SAMPLE_ID,
        name="Sample estate (synthetic data)",
        bbox=[min(lons) - pad, min(lats) - pad, max(lons) + pad, max(lats) + pad],
        synthetic=True,
        description="Made-up buildings, spectra, labels and electricity use for trying the "
        "app. Not a real place.",
        specific_yield_kwh_per_kwp=1450.0,
        specific_yield_source="synthetic placeholder (real estates use PVGIS)",
        notes=[f"generated by roofscan.sample with seed {seed}"],
    )
    save_estate(estate, paths)

    order = rng.permutation(len(truth))
    labeled = set(order[: int(math.floor(label_share * len(truth)))].tolist())
    with paths.labels.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["building_id", "material", "labeled_at"])
        for i, (b_id, mat) in enumerate(truth):
            if i in labeled:
                w.writerow([b_id, mat, "synthetic"])
    with (paths.root / "truth.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["building_id", "material"])
        w.writerows(truth)
    with paths.consumption.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["building_id", "annual_kwh"])
        w.writerows(consumption)
    return estate
