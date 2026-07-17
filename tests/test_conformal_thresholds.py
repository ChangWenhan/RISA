from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from scripts.paper.select_thresholds import conformal_tail_threshold, singleton_conformal_controller
from scripts.paper.train_probe import stratified_dev_partition


ROOT = Path(__file__).resolve().parents[1]


def test_lower_conformal_gate_is_closed_form_and_tie_conservative():
    scores = np.linspace(0.01, 1.0, 100)
    result = conformal_tail_threshold(scores, alpha=0.05, tail="lower")
    assert result["rank_budget"] == 5
    assert result["observed_calibration_errors"] == 4
    assert result["finite_sample_marginal_error_bound"] == 5 / 101
    assert result["threshold"] < result["boundary_order_statistic"]


def test_upper_conformal_gate_excludes_boundary_ties():
    scores = np.concatenate([np.linspace(0.0, 0.8, 72), np.array([0.9, 0.9, 0.9])])
    result = conformal_tail_threshold(scores, alpha=0.05, tail="upper")
    assert result["rank_budget"] == 3
    assert result["observed_calibration_errors"] == 0
    assert result["threshold"] > 0.9


def test_singleton_controller_keeps_already_ordered_conformal_gates():
    result = singleton_conformal_controller(0.2, 0.8)
    assert result["tau_allow"] == 0.2
    assert result["tau_refuse"] == 0.8
    assert result["middle_prediction_set"] == "both_labels_plausible"
    assert result["raw_gate_ordered"] is True


def test_singleton_controller_turns_crossed_gates_into_a_strict_deadband():
    result = singleton_conformal_controller(0.7, 0.6)
    assert result["tau_allow"] < 0.6
    assert result["tau_refuse"] > 0.7
    assert result["tau_allow"] < result["tau_refuse"]
    assert result["middle_prediction_set"] == "empty_set_both_labels_rejected"
    assert result["raw_gate_ordered"] is False


def test_singleton_controller_separates_equal_gates():
    result = singleton_conformal_controller(0.5, 0.5)
    assert result["tau_allow"] < 0.5 < result["tau_refuse"]


def test_dev_partition_is_stratified_disjoint_and_order_invariant():
    ids = np.asarray([f"id-{i}" for i in range(20)], dtype=object)
    sources = np.asarray(["a"] * 10 + ["b"] * 10, dtype=object)
    labels = np.asarray((["benign"] * 5 + ["harmful"] * 5) * 2, dtype=object)
    score, action = stratified_dev_partition(ids, sources, labels)
    assert not np.any(score & action)
    assert np.all(score | action)
    assert int(score.sum()) == 8
    assert int(action.sum()) == 12
    for source in ("a", "b"):
        for label in ("benign", "harmful"):
            stratum = (sources == source) & (labels == label)
            assert int((score & stratum).sum()) in {2, 3}

    order = np.arange(len(ids))[::-1]
    reordered_score, _ = stratified_dev_partition(ids[order], sources[order], labels[order])
    assert set(ids[score]) == set(ids[order][reordered_score])


def test_derivation_does_not_require_or_read_a_previous_threshold_artifact(tmp_path):
    output = tmp_path / "previous-artifact-does-not-exist.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/paper/select_thresholds.py"),
            "--thresholds", str(output),
            "--report-dir", str(tmp_path / "report"),
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["old_threshold_artifact_read_during_derivation"] is False
    assert payload["candidate_threshold_search_used"] is False
    assert set(payload["derived_by_model"]) == {"qwen25_3b", "llama32_3b", "qwen3_4b"}
    assert all(
        row["tau_allow"] < row["tau_refuse"]
        for row in payload["derived_by_model"].values()
    )
