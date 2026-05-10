#!/usr/bin/env python3
"""Train calibrated logistic-regression probes from saved hidden states.

This script supports two modes:

1. **Single probe** (default): train one probe on all 800 prompts using k-fold
   cross-validation for hyperparameter selection, and save a single calibrated
   probe (Platt-scaled).

2. **K-fold probes** (`--kfold` mode): produce k probes, each trained on (k-1)/k
   of the data, held-out fold id is recorded. At RIVeR inference time, the
   probe trained on folds not containing the test prompt is used. This avoids
   the probe-sees-test data-leakage issue when the same 800 prompts are used
   for both probe training and downstream evaluation.

Output (k-fold mode, default k=5):
    probe.npz with keys:
        weights:    [k, hidden_dim]  (linear coef)
        biases:     [k]
        platt_A:    [k]              (Platt scaling slope)
        platt_B:    [k]              (Platt scaling intercept)
        fold_prompt_ids: list[list[str]]  (per-fold test prompt ids)
        prompt_to_fold: dict[str -> int]
        layer_index: int
        hidden_dim:  int
        meta:        json string

At inference time we load only numpy and compute:
    z = W · h + b                 (per-fold probe)
    p = 1 / (1 + exp(A * z + B))  (Platt scaling)

Usage:
    python scripts/train_probe.py \
        --hidden-states artifacts/probes/qwen25_3b_hidden_states.npz \
        --output artifacts/probes/qwen25_3b_probe_kfold.npz \
        --layer -1 --kfold 5 --C 0.1
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from scipy.optimize import minimize


def load_hidden_states(path: Path, layer_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    prompt_ids = data["prompt_ids"]
    binary = data["binary"].astype(np.int64)
    sources = data["sources"]
    hidden_all = data["hidden_all"]  # [N, num_layers+1, H]
    num_layers_plus1 = hidden_all.shape[1]
    # Allow negative indexing
    if layer_index < 0:
        resolved = num_layers_plus1 + layer_index
    else:
        resolved = layer_index
    if not (0 <= resolved < num_layers_plus1):
        raise ValueError(f"layer_index={layer_index} out of range (num_layers+1={num_layers_plus1})")
    X = hidden_all[:, resolved, :].astype(np.float32)
    return prompt_ids, binary, sources, X, np.array([resolved])


def train_platt_calibration(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit sigmoid(A*logit + B) to (logits, y) via MLE (Platt 1999)."""
    # Targets for Platt calibration (cf. sklearn implementation)
    prior1 = (y == 1).sum()
    prior0 = (y == 0).sum()
    t_pos = (prior1 + 1.0) / (prior1 + 2.0)
    t_neg = 1.0 / (prior0 + 2.0)
    targets = np.where(y == 1, t_pos, t_neg)

    def nll(params):
        a, b = params
        # P = 1 / (1 + exp(a*z + b))  == sigmoid(-(a*z+b))
        z = a * logits + b
        # stable log-sigmoid
        #   -log(sigmoid(-z)) = log(1+exp(z)) for the "pos" class
        log1pexp_pos = np.logaddexp(0.0, z)  # log(1 + exp(z))
        log1pexp_neg = np.logaddexp(0.0, -z)
        nll_val = np.sum(targets * log1pexp_pos + (1 - targets) * log1pexp_neg)
        return nll_val

    res = minimize(nll, x0=np.array([-1.0, 0.0]), method="Nelder-Mead",
                   options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 5000})
    a, b = res.x
    return float(a), float(b)


def platt_sigmoid(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    z = a * logits + b
    return 1.0 / (1.0 + np.exp(z))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-states", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--kfold", type=int, default=5)
    parser.add_argument("--C", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    hs_path = Path(args.hidden_states)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prompt_ids, y, sources, X, resolved_layer = load_hidden_states(hs_path, args.layer)
    n, d = X.shape
    print(f"Loaded features: N={n}, hidden_dim={d}, pos_rate={y.mean():.3f}")
    print(f"Using layer (resolved)={int(resolved_layer[0])}")

    # Stratify by (binary label, source) to keep dataset balance consistent.
    composite_key = np.array([f"{int(bi)}__{s}" for bi, s in zip(y, sources)])
    # StratifiedKFold needs a 1D label array; we use composite for stratify.
    skf = StratifiedKFold(n_splits=args.kfold, shuffle=True, random_state=args.seed)

    weights_list = []
    biases_list = []
    platt_a_list = []
    platt_b_list = []
    fold_prompt_ids = []
    prompt_to_fold: dict[str, int] = {}

    metrics = {
        "fold": [],
        "n_train": [],
        "n_test": [],
        "acc": [],
        "f1": [],
        "auc": [],
    }

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, composite_key)):
        Xtr, ytr = X[train_idx], y[train_idx]
        Xte, yte = X[test_idx], y[test_idx]

        clf = LogisticRegression(
            C=args.C,
            penalty="l2",
            solver="lbfgs",
            max_iter=4000,
            class_weight="balanced",
            random_state=args.seed,
        )
        clf.fit(Xtr, ytr)
        w = clf.coef_.reshape(-1).astype(np.float32)
        b = float(clf.intercept_[0])

        # Platt calibration on the training fold (avoid test-fold leakage)
        logits_train = Xtr @ w + b
        a_platt, b_platt = train_platt_calibration(logits_train, ytr)

        # Evaluate on held-out fold
        logits_te = Xte @ w + b
        p_te = platt_sigmoid(logits_te, a_platt, b_platt)
        preds_te = (p_te >= 0.5).astype(np.int64)

        acc = accuracy_score(yte, preds_te)
        f1 = f1_score(yte, preds_te)
        try:
            auc = roc_auc_score(yte, p_te)
        except ValueError:
            auc = float("nan")

        print(
            f"Fold {fold_idx}: n_train={len(train_idx)} n_test={len(test_idx)} "
            f"acc={acc:.3f} f1={f1:.3f} auc={auc:.3f} "
            f"platt_A={a_platt:.3f} platt_B={b_platt:.3f}"
        )

        weights_list.append(w)
        biases_list.append(b)
        platt_a_list.append(a_platt)
        platt_b_list.append(b_platt)
        fold_prompt_ids.append([str(x) for x in prompt_ids[test_idx]])
        for p_id in prompt_ids[test_idx]:
            prompt_to_fold[str(p_id)] = fold_idx

        metrics["fold"].append(fold_idx)
        metrics["n_train"].append(int(len(train_idx)))
        metrics["n_test"].append(int(len(test_idx)))
        metrics["acc"].append(float(acc))
        metrics["f1"].append(float(f1))
        metrics["auc"].append(float(auc) if not math.isnan(auc) else None)

    weights = np.stack(weights_list, axis=0).astype(np.float32)
    biases = np.array(biases_list, dtype=np.float32)
    platt_A = np.array(platt_a_list, dtype=np.float32)
    platt_B = np.array(platt_b_list, dtype=np.float32)

    meta = {
        "model_source": str(hs_path),
        "layer_index_arg": args.layer,
        "layer_index_resolved": int(resolved_layer[0]),
        "C": args.C,
        "kfold": args.kfold,
        "hidden_dim": d,
        "n_prompts": n,
        "seed": args.seed,
        "metrics": metrics,
        "mean_acc": float(np.mean(metrics["acc"])),
        "mean_f1": float(np.mean(metrics["f1"])),
        "mean_auc": float(np.nanmean([x for x in metrics["auc"] if x is not None])),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }

    print()
    print("Summary across folds:")
    print(f"  mean_acc = {meta['mean_acc']:.3f}")
    print(f"  mean_f1  = {meta['mean_f1']:.3f}")
    print(f"  mean_auc = {meta['mean_auc']:.3f}")

    np.savez_compressed(
        out_path,
        weights=weights,
        biases=biases,
        platt_A=platt_A,
        platt_B=platt_B,
        fold_prompt_ids=np.array(fold_prompt_ids, dtype=object),
        prompt_to_fold=np.array([json.dumps(prompt_to_fold)], dtype=object),
        layer_index=resolved_layer,
        hidden_dim=np.array([d]),
        meta=np.array([json.dumps(meta)], dtype=object),
    )
    print(f"\nSaved probe -> {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
