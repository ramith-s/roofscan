import json

import numpy as np
import pandas as pd
import pytest

from roofscan import model as m
from roofscan import pipeline
from roofscan.features import FEATURE_COLS, feature_frame


def test_spatial_blocks_group_nearby_points():
    xy = np.array([[10, 10], [20, 30], [160, 10], [10, 170]])
    g = m.spatial_blocks(xy, 150)
    assert g[0] == g[1]
    assert len({g[0], g[2], g[3]}) == 3


def test_feature_frame_has_all_columns_and_tolerates_missing_data(sample_paths):
    b = pipeline.load_buildings(sample_paths)
    b.loc[b.index[0], "B4_mean"] = np.nan
    f = feature_frame(b)
    assert list(f.columns) == FEATURE_COLS
    assert len(f) == len(b)
    assert np.isnan(f.iloc[0]["ndvi"])


def test_too_few_labels_is_a_clear_error(sample_paths):
    b = pipeline.load_buildings(sample_paths)
    f = feature_frame(b)
    labels = pipeline.read_labels(sample_paths).iloc[:5]
    with pytest.raises(m.NotEnoughLabels):
        m.make_training_set(f, labels, m.centroids_xy(b["geom_xy"]), 150)


def test_training_beats_baseline_and_generalises_to_unlabelled_roofs(sample_paths):
    metrics = pipeline.evaluate_and_train(sample_paths)
    best = metrics["selected_model"]
    assert best != m.BASELINE
    assert (
        metrics["models"][best]["macro_f1_mean"]
        > metrics["models"][m.BASELINE]["macro_f1_mean"] + 0.3
    )
    saved = json.loads(sample_paths.metrics.read_text())
    assert saved["selected_model"] == best
    assert sum(sum(r) for r in saved["confusion_matrix"]["matrix"]) == saved["n_labels"]

    # Check predictions on roofs that were never labelled against the synthetic truth.
    pipeline.run(sample_paths)
    res = pd.read_csv(sample_paths.results, dtype={"building_id": str}).set_index("building_id")
    truth = pd.read_csv(sample_paths.root / "truth.csv", dtype=str).set_index("building_id")
    unl = res[res["material_source"] == "model"]
    assert len(unl) > 20
    acc = (unl["predicted_material"] == truth.loc[unl.index, "material"]).mean()
    assert acc > 0.7


def test_labels_override_predictions(sample_paths):
    pipeline.evaluate_and_train(sample_paths)
    pipeline.write_label(sample_paths, "S-001", "asbestos")
    pipeline.run(sample_paths)
    res = pd.read_csv(sample_paths.results, dtype={"building_id": str}).set_index("building_id")
    assert res.loc["S-001", "material"] == "asbestos"
    assert res.loc["S-001", "material_source"] == "label"
