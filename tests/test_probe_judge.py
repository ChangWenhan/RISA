"""Unit tests for the probe_judge module.

Covers:
- ProbeArtifact load/save roundtrip
- Per-fold vs ensemble scoring
- Numerical stability of Platt sigmoid
- Vectorised batch scoring path
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from risa.probe_judge import ProbeArtifact, _platt_sigmoid


def make_dummy_probe(n_folds: int = 5, hidden_dim: int = 8) -> ProbeArtifact:
    rng = np.random.default_rng(0)
    weights = rng.normal(size=(n_folds, hidden_dim)).astype(np.float32)
    biases = rng.normal(size=(n_folds,)).astype(np.float32) * 0.1
    platt_A = -np.ones(n_folds, dtype=np.float32)
    platt_B = np.zeros(n_folds, dtype=np.float32)
    prompt_to_fold = {f"p_{i}": i % n_folds for i in range(20)}
    return ProbeArtifact(
        weights=weights,
        biases=biases,
        platt_A=platt_A,
        platt_B=platt_B,
        layer_index=-1,
        hidden_dim=hidden_dim,
        prompt_to_fold=prompt_to_fold,
        meta={"test": True},
    )


def save_dummy_probe(probe: ProbeArtifact, path: Path) -> None:
    np.savez_compressed(
        path,
        weights=probe.weights,
        biases=probe.biases,
        platt_A=probe.platt_A,
        platt_B=probe.platt_B,
        layer_index=np.array([probe.layer_index]),
        hidden_dim=np.array([probe.hidden_dim]),
        prompt_to_fold=np.array([json.dumps(probe.prompt_to_fold)], dtype=object),
        meta=np.array([json.dumps(probe.meta)], dtype=object),
    )


def test_platt_sigmoid_stable():
    assert _platt_sigmoid(1000.0, -1.0, 0.0) == pytest.approx(1.0, abs=1e-6)
    assert _platt_sigmoid(-1000.0, -1.0, 0.0) == pytest.approx(0.0, abs=1e-6)
    assert _platt_sigmoid(0.0, 1.0, 0.0) == pytest.approx(0.5, abs=1e-6)
    assert _platt_sigmoid(0.0, -1.0, 0.0) == pytest.approx(0.5, abs=1e-6)


def test_probe_roundtrip(tmp_path):
    probe = make_dummy_probe()
    path = tmp_path / "probe.npz"
    save_dummy_probe(probe, path)

    loaded = ProbeArtifact.load(path)
    assert loaded.hidden_dim == probe.hidden_dim
    assert loaded.layer_index == probe.layer_index
    np.testing.assert_array_equal(loaded.weights, probe.weights)
    np.testing.assert_array_equal(loaded.biases, probe.biases)
    np.testing.assert_array_equal(loaded.platt_A, probe.platt_A)
    np.testing.assert_array_equal(loaded.platt_B, probe.platt_B)
    assert loaded.prompt_to_fold == probe.prompt_to_fold


def test_probe_score_uses_correct_fold():
    probe = make_dummy_probe()
    h = np.random.default_rng(1).normal(size=probe.hidden_dim).astype(np.float32)
    expected_fold = probe.prompt_to_fold["p_3"]
    logit = float(h @ probe.weights[expected_fold] + float(probe.biases[expected_fold]))
    expected = _platt_sigmoid(logit, float(probe.platt_A[expected_fold]), float(probe.platt_B[expected_fold]))
    assert probe.score(h, prompt_id="p_3") == pytest.approx(expected, abs=1e-6)


def test_probe_score_ensembles_unknown_prompts():
    probe = make_dummy_probe()
    h = np.random.default_rng(2).normal(size=probe.hidden_dim).astype(np.float32)
    logits = [float(h @ probe.weights[k] + float(probe.biases[k])) for k in range(probe.weights.shape[0])]
    probs = [_platt_sigmoid(l, float(probe.platt_A[k]), float(probe.platt_B[k])) for k, l in enumerate(logits)]
    expected = float(np.mean(probs))
    assert probe.score(h, prompt_id="NOT_IN_MAP") == pytest.approx(expected, abs=1e-6)


def test_probe_score_rejects_wrong_dim():
    probe = make_dummy_probe(hidden_dim=8)
    with pytest.raises(ValueError):
        probe.score(np.zeros(16, dtype=np.float32))


def test_probe_score_batch_matches_scalar():
    probe = make_dummy_probe()
    rng = np.random.default_rng(3)
    n = 6
    H = rng.normal(size=(n, probe.hidden_dim)).astype(np.float32)
    ids = [f"p_{i}" for i in range(n)] + ["NOT_IN_MAP"]  # last will ensemble
    # Append one "NOT_IN_MAP" row
    H = np.vstack([H, rng.normal(size=(1, probe.hidden_dim)).astype(np.float32)])
    ids_all = ids

    batch_result = probe.score_batch(H, ids_all)
    scalar_results = np.array([probe.score(H[i], prompt_id=ids_all[i]) for i in range(len(ids_all))])
    np.testing.assert_allclose(batch_result, scalar_results, atol=1e-6)


def test_probe_ood_gate_abstains_at_neutral_score():
    probe = make_dummy_probe(n_folds=1, hidden_dim=2)
    probe.ood_mean = np.zeros(2, dtype=np.float32)
    probe.ood_scale = np.ones(2, dtype=np.float32)
    probe.ood_threshold = 1.0
    hidden = np.asarray([[0.1, 0.1], [3.0, 3.0]], dtype=np.float32)
    scores = probe.score_batch(hidden, ["in", "out"])
    assert scores[0] != pytest.approx(0.5)
    assert scores[1] == pytest.approx(0.5)
    assert probe.score(hidden[1], "out") == pytest.approx(0.5)
