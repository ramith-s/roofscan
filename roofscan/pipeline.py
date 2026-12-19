"""End-to-end steps that read and write an estate folder."""

from __future__ import annotations

import csv
import json
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import model as roof_model
from .config import MATERIALS, Estate, EstatePaths, load_estate
from .features import feature_frame
from .geo import LocalProjection, buildings_frame, read_geojson
from .sharing import sharing_plan
from .solar import estimate_roofs, shade_fractions

DEFAULT_BLOCK_M = 150.0
_label_lock = threading.Lock()

RESULT_COLUMNS = [
    "building_id",
    "material",
    "material_source",
    "label",
    "predicted_material",
    "confidence",
    "low_confidence",
    "area_m2",
    "height_m",
    "shade_fraction",
    "usable_m2",
    "kwp",
    "kwp_if_reroofed",
    "annual_kwh",
    "flags",
]


# ---------------------------------------------------------------- loading


def projection_for(estate: Estate) -> LocalProjection:
    lon, lat = estate.center
    return LocalProjection(lon, lat)


def load_buildings(paths: EstatePaths, estate: Estate | None = None) -> pd.DataFrame:
    estate = estate or load_estate(paths)
    if not paths.buildings.exists():
        raise FileNotFoundError(
            f"No buildings yet for '{estate.id}'. Run `roofscan fetch {estate.id}` first."
        )
    return buildings_frame(read_geojson(paths.buildings), projection_for(estate))


def read_labels(paths: EstatePaths) -> pd.Series:
    if not paths.labels.exists():
        return pd.Series(dtype=str, name="material")
    df = pd.read_csv(paths.labels, dtype=str)
    if df.empty:
        return pd.Series(dtype=str, name="material")
    df = df.dropna(subset=["building_id", "material"])
    df = df[df["material"].isin(MATERIALS)]
    return df.drop_duplicates("building_id", keep="last").set_index("building_id")["material"]


def write_label(paths: EstatePaths, building_id: str, material: str | None) -> None:
    """Set (or clear, with ``material=None``) the hand label for one building."""
    if material is not None and material not in MATERIALS:
        raise ValueError(f"material must be one of {MATERIALS}")
    with _label_lock:
        rows: dict[str, dict] = {}
        if paths.labels.exists():
            with paths.labels.open(newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    rows[row["building_id"]] = row
        if material is None:
            rows.pop(building_id, None)
        else:
            rows[building_id] = {
                "building_id": building_id,
                "material": material,
                "labeled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        paths.labels.parent.mkdir(parents=True, exist_ok=True)
        tmp = paths.labels.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["building_id", "material", "labeled_at"])
            w.writeheader()
            for row in rows.values():
                w.writerow({k: row.get(k, "") for k in ["building_id", "material", "labeled_at"]})
        tmp.replace(paths.labels)


def read_consumption(paths: EstatePaths) -> pd.Series | None:
    if not paths.consumption.exists():
        return None
    df = pd.read_csv(paths.consumption, dtype={"building_id": str})
    return df.set_index("building_id")["annual_kwh"].astype(float)


# ---------------------------------------------------------------- steps


def evaluate_and_train(paths: EstatePaths, block_m: float = DEFAULT_BLOCK_M) -> dict:
    estate = load_estate(paths)
    b = load_buildings(paths, estate)
    feats = feature_frame(b)
    ts = roof_model.make_training_set(
        feats, read_labels(paths), roof_model.centroids_xy(b["geom_xy"]), block_m
    )
    return roof_model.train(ts, paths.model_dir, block_m=block_m)


def run(paths: EstatePaths) -> dict:
    """Classify every roof, estimate solar, build the sharing plan, write results."""
    estate = load_estate(paths)
    b = load_buildings(paths, estate)
    feats = feature_frame(b)
    labels = read_labels(paths)
    bundle = roof_model.load_model(paths.model_file)

    frame = pd.DataFrame(index=b.index)
    frame["building_id"] = b["building_id"]
    frame["area_m2"] = b["area_m2"].round(1)
    frame["height_m"] = pd.to_numeric(b.get("height_m", np.nan), errors="coerce").round(1)
    frame["label"] = labels.reindex(b.index)

    if bundle is not None:
        pred = roof_model.predict(bundle, feats)
        frame = frame.join(pred)
    else:
        frame["predicted_material"] = np.nan
        frame["confidence"] = np.nan
        frame["low_confidence"] = False

    has_label = frame["label"].notna()
    has_pred = frame["predicted_material"].notna()
    frame["material"] = frame["label"].where(has_label, frame["predicted_material"])
    frame["material_source"] = np.where(has_label, "label", np.where(has_pred, "model", "none"))

    lat = estate.center[1]
    frame["shade_fraction"] = shade_fractions(
        list(b["geom_xy"]), frame["height_m"].to_numpy(dtype=float), lat
    ).round(3)

    est = estimate_roofs(frame, estate.specific_yield_kwh_per_kwp)
    est = est[RESULT_COLUMNS]
    est.to_csv(paths.results, index=False)

    plan = None
    consumption = read_consumption(paths)
    if consumption is not None and estate.specific_yield_kwh_per_kwp:
        plan = sharing_plan(est.set_index("building_id")["annual_kwh"], consumption)
        paths.sharing_plan.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    elif paths.sharing_plan.exists():
        paths.sharing_plan.unlink()

    summary = build_summary(estate, est, paths, plan)
    paths.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_summary(estate: Estate, est: pd.DataFrame, paths: EstatePaths, plan: dict | None) -> dict:
    metrics = json.loads(paths.metrics.read_text()) if paths.metrics.exists() else None
    by_material = est["material"].fillna("unclassified").value_counts().to_dict()
    asbestos = est["material"] == "asbestos"
    summary = {
        "estate_id": estate.id,
        "estate_name": estate.name,
        "synthetic": estate.synthetic,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "buildings": int(len(est)),
        "labeled": int(est["label"].notna().sum()),
        "classified_by_model": int((est["material_source"] == "model").sum()),
        "unclassified": int((est["material_source"] == "none").sum()),
        "by_material": {str(k): int(v) for k, v in by_material.items()},
        "roof_area_m2": round(float(est["area_m2"].sum()), 0),
        "usable_area_m2": round(float(est["usable_m2"].sum()), 0),
        "total_kwp": round(float(est["kwp"].sum()), 1),
        "annual_mwh": round(float(est["annual_kwh"].sum()) / 1000.0, 1)
        if est["annual_kwh"].notna().any()
        else None,
        "specific_yield_kwh_per_kwp": estate.specific_yield_kwh_per_kwp,
        "specific_yield_source": estate.specific_yield_source,
        "asbestos_roofs": int(asbestos.sum()),
        "extra_kwp_if_asbestos_reroofed": round(float(est["kwp_if_reroofed"].sum()), 1),
        "shaded_roofs": int((est["shade_fraction"] > 0.05).sum()),
        "model": None,
        "sharing": plan["totals"] if plan else None,
    }
    if metrics:
        best = metrics["selected_model"]
        summary["model"] = {
            "name": best,
            "macro_f1": metrics["models"][best]["macro_f1_mean"],
            "baseline_macro_f1": metrics["models"][roof_model.BASELINE]["macro_f1_mean"],
            "n_labels": metrics["n_labels"],
            "trained_at": metrics["trained_at"],
        }
    return summary
