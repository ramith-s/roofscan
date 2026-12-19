"""Roof-material classifier: training, spatial cross-validation and prediction.

Evaluation uses *spatial* cross-validation: buildings are grouped into square blocks
(150 m by default) and whole blocks are held out together. Neighbouring roofs share
satellite pixels and often the same builder, so a random split would leak information
and overstate accuracy. Every model is compared with a majority-class baseline.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_COLS

MIN_LABELS = 20
MIN_PER_CLASS = 3
LOW_CONFIDENCE = 0.5


class NotEnoughLabels(ValueError):
    pass


def candidate_models() -> dict[str, object]:
    return {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=0,
                n_jobs=2,
            ),
        ),
        "gradient_boosting": HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.08,
            max_iter=200,
            class_weight="balanced",
            random_state=0,
        ),
    }


BASELINE = "majority_baseline"


def spatial_blocks(xy: np.ndarray, block_m: float = 150.0) -> np.ndarray:
    """Assign each (x, y) point in metres to a square block id."""
    bx = np.floor(xy[:, 0] / block_m).astype(int)
    by = np.floor(xy[:, 1] / block_m).astype(int)
    _, ids = np.unique(np.stack([bx, by], axis=1), axis=0, return_inverse=True)
    return ids.ravel()


@dataclass
class TrainingSet:
    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    dropped_classes: dict[str, int]


def make_training_set(
    features: pd.DataFrame, labels: pd.Series, centroids_xy: np.ndarray, block_m: float
) -> TrainingSet:
    """Align features with labels, drop rare classes, and compute spatial groups.

    ``labels`` is indexed by building_id; ``centroids_xy`` rows follow ``features``.
    """
    labels = labels.dropna()
    labels = labels[labels.index.isin(features.index)]
    counts = labels.value_counts()
    rare = counts[counts < MIN_PER_CLASS]
    labels = labels[~labels.isin(rare.index)]
    if len(labels) < MIN_LABELS:
        raise NotEnoughLabels(
            f"Need at least {MIN_LABELS} labelled roofs (with {MIN_PER_CLASS}+ per material); "
            f"have {len(labels)}."
        )
    if labels.nunique() < 2:
        raise NotEnoughLabels("Need labels for at least two different roof materials.")
    pos = features.index.get_indexer(labels.index)
    groups = spatial_blocks(centroids_xy[pos], block_m)
    return TrainingSet(
        X=features.iloc[pos],
        y=labels.to_numpy(dtype=str),
        groups=groups,
        dropped_classes={str(k): int(v) for k, v in rare.items()},
    )


def cross_validate(ts: TrainingSet, n_splits: int = 5) -> dict:
    """Spatial CV for every candidate model. Returns scores and out-of-fold predictions."""
    n_groups = len(np.unique(ts.groups))
    n_splits = max(2, min(n_splits, n_groups))
    if n_groups < 2:
        raise NotEnoughLabels("Labelled roofs all fall in one spatial block; label a wider area.")
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=0)
    folds = list(cv.split(ts.X, ts.y, ts.groups))

    results: dict[str, dict] = {}
    for name, proto in candidate_models().items():
        oof = np.empty(len(ts.y), dtype=object)
        f1s, accs = [], []
        for train_idx, test_idx in folds:
            model = clone(proto)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(ts.X.iloc[train_idx], ts.y[train_idx])
            pred = model.predict(ts.X.iloc[test_idx])
            oof[test_idx] = pred
            f1s.append(f1_score(ts.y[test_idx], pred, average="macro", zero_division=0))
            accs.append(accuracy_score(ts.y[test_idx], pred))
        results[name] = {
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_std": float(np.std(f1s)),
            "accuracy_mean": float(np.mean(accs)),
            "oof": oof.astype(str),
        }
    return {"n_splits": n_splits, "n_blocks": n_groups, "models": results}


def select_model(cv: dict) -> str:
    scores = {k: v["macro_f1_mean"] for k, v in cv["models"].items() if k != BASELINE}
    return max(scores, key=scores.get)


def train(ts: TrainingSet, out_dir: Path, block_m: float, n_splits: int = 5) -> dict:
    """Cross-validate all candidates, fit the best one on all labels, and save it."""
    cv = cross_validate(ts, n_splits=n_splits)
    best = select_model(cv)
    classes = sorted(np.unique(ts.y).tolist())
    oof = cv["models"][best]["oof"]
    p, r, f, s = precision_recall_fscore_support(ts.y, oof, labels=classes, zero_division=0)
    cm = confusion_matrix(ts.y, oof, labels=classes)

    model = clone(candidate_models()[best])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(ts.X, ts.y)
        imp = permutation_importance(
            model, ts.X, ts.y, n_repeats=5, random_state=0, scoring="f1_macro"
        )
    order = np.argsort(imp.importances_mean)[::-1][:8]
    importances = [
        {"feature": ts.X.columns[i], "importance": round(float(imp.importances_mean[i]), 4)}
        for i in order
    ]

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_labels": int(len(ts.y)),
        "class_counts": {c: int((ts.y == c).sum()) for c in classes},
        "dropped_rare_classes": ts.dropped_classes,
        "spatial_block_m": block_m,
        "cv_folds": cv["n_splits"],
        "cv_blocks": cv["n_blocks"],
        "selected_model": best,
        "models": {
            k: {kk: round(vv, 4) for kk, vv in v.items() if kk != "oof"}
            for k, v in cv["models"].items()
        },
        "per_class": {
            c: {
                "precision": round(float(p[i]), 4),
                "recall": round(float(r[i]), 4),
                "f1": round(float(f[i]), 4),
                "support": int(s[i]),
            }
            for i, c in enumerate(classes)
        },
        "confusion_matrix": {"labels": classes, "matrix": cm.tolist()},
        "top_features": importances,
        "note": "Scores are out-of-fold from spatial cross-validation (whole blocks held out).",
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "features": FEATURE_COLS, "classes": classes, "name": best},
        out_dir / "model.joblib",
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def load_model(path: Path) -> dict | None:
    if not Path(path).exists():
        return None
    return joblib.load(path)


def predict(bundle: dict, features: pd.DataFrame) -> pd.DataFrame:
    """Predict material and confidence for every building."""
    X = features[bundle["features"]]
    model = bundle["model"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        proba = model.predict_proba(X)
    classes = np.asarray(model.classes_)
    best = proba.argmax(axis=1)
    conf = proba[np.arange(len(best)), best]
    out = pd.DataFrame(
        {
            "predicted_material": classes[best],
            "confidence": np.round(conf, 3),
        },
        index=features.index,
    )
    out["low_confidence"] = out["confidence"] < LOW_CONFIDENCE
    return out


def centroids_xy(geoms_xy: pd.Series) -> np.ndarray:
    pts = [g.centroid for g in geoms_xy]
    return np.array([[p.x, p.y] for p in pts]) if pts else np.zeros((0, 2))


def describe(metrics: dict) -> str:
    """One-paragraph plain-text report for the CLI."""
    best = metrics["selected_model"]
    m = metrics["models"][best]
    base = metrics["models"][BASELINE]
    lines = [
        f"Labelled roofs: {metrics['n_labels']}  {metrics['class_counts']}",
        f"Spatial CV: {metrics['cv_folds']} folds over {metrics['cv_blocks']} blocks "
        f"of {metrics['spatial_block_m']:.0f} m",
        "",
        f"{'model':<22}{'macro-F1':>10}{'± sd':>8}{'accuracy':>10}",
    ]
    for name, s in metrics["models"].items():
        mark = "  <- selected" if name == best else ""
        lines.append(
            f"{name:<22}{s['macro_f1_mean']:>10.3f}{s['macro_f1_std']:>8.3f}"
            f"{s['accuracy_mean']:>10.3f}{mark}"
        )
    gain = m["macro_f1_mean"] - base["macro_f1_mean"]
    lines += [
        "",
        f"Selected {best}: macro-F1 {m['macro_f1_mean']:.3f} (+{gain:.3f} over majority baseline)",
    ]
    if not math.isfinite(gain):
        lines.append("warning: scores not finite")
    return "\n".join(lines)
