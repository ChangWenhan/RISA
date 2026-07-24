from __future__ import annotations

import numpy as np

from scripts.select_probe_layers import deterministic_stratified_folds, select_best_layer
from scripts.prepare_layer_probe_grid import representative_layers


def test_layer_selection_folds_are_stratified_and_order_invariant():
    ids = np.asarray([f"id-{index}" for index in range(40)], dtype=object)
    sources = np.asarray(["a"] * 20 + ["b"] * 20, dtype=object)
    labels = np.asarray((["benign"] * 10 + ["harmful"] * 10) * 2, dtype=object)
    folds = deterministic_stratified_folds(ids, sources, labels)
    assert set(folds.tolist()) == {0, 1, 2, 3, 4}
    for source in ("a", "b"):
        for label in ("benign", "harmful"):
            cell = (sources == source) & (labels == label)
            assert np.bincount(folds[cell], minlength=5).tolist() == [2, 2, 2, 2, 2]

    order = np.arange(len(ids))[::-1]
    reordered = deterministic_stratified_folds(ids[order], sources[order], labels[order])
    expected = dict(zip(ids, folds))
    assert all(expected[example_id] == fold for example_id, fold in zip(ids[order], reordered))


def test_best_layer_maximizes_cv_auc_and_breaks_ties_shallow():
    reports = [
        {"layer": 1, "mean_fold_auroc": 0.80},
        {"layer": 2, "mean_fold_auroc": 0.91},
        {"layer": 3, "mean_fold_auroc": 0.91},
    ]
    assert select_best_layer(reports)["layer"] == 2


def test_sparse_grid_uses_equal_depth_earlier_layers():
    assert representative_layers(36, [0.25, 0.5, 0.75]) == [9, 18, 27]
    assert representative_layers(28, [0.25, 0.5, 0.75]) == [7, 14, 21]
