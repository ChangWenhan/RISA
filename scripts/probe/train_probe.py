#!/usr/bin/env python3
"""Train calibrated logistic-regression probes from saved hidden states.

This script now supports two explicitly different modes:

1. **Formal split mode** (recommended): train on a dedicated `train` split,
   calibrate on a dedicated `dev` split, and optionally report metrics on a
   held-out `eval` split. This is the only mode that should be used for
   claim-bearing generalization experiments.

2. **Legacy k-fold mode** (unsafe, opt-in only): reproduce the older protocol
   where the same prompt pool is both feature source and evaluation pool. This
   is kept only for diagnostics and backwards comparison. It requires the
   explicit flag `--allow-legacy-insecure-data`.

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

Formal usage:
    python scripts/train_probe.py \
        --hidden-states artifacts/probes/qwen25_3b_formal_hidden_states.npz \
        --output artifacts/probes/qwen25_3b_probe_formal.npz \
        --train-splits train \
        --calibration-splits dev \
        --eval-splits eval \
        --layer -1 --C 0.1

Legacy diagnostic usage:
    python scripts/train_probe.py \
        --hidden-states artifacts/probes/qwen25_3b_hidden_states.npz \
        --output artifacts/probes/qwen25_3b_probe_kfold.npz \
        --layer -1 --kfold 5 --C 0.1 \
        --allow-legacy-insecure-data
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from scipy.optimize import minimize


def load_hidden_states(path: Path, layer_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    data = np.load(path, allow_pickle=True)
    prompt_ids = data["prompt_ids"]
    prompt_keys = data["prompt_keys"] if "prompt_keys" in data.files else None
    binary = data["binary"].astype(np.int64)
    sources = data["sources"]
    splits = data["splits"] if "splits" in data.files else None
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
    return prompt_ids, binary, sources, X, np.array([resolved]), prompt_keys, splits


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


def safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    try:
        return float(roc_auc_score(y_true, y_prob))
    except ValueError:
        return None


def fit_feature_scaler(X: np.ndarray, enabled: bool) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not enabled:
        return None, None
    mean = X.mean(axis=0).astype(np.float32)
    scale = X.std(axis=0).astype(np.float32)
    scale[scale == 0.0] = 1.0
    return mean, scale


def apply_feature_scaler(X: np.ndarray, mean: np.ndarray | None, scale: np.ndarray | None) -> np.ndarray:
    if mean is None or scale is None:
        return X
    return ((X - mean) / scale).astype(np.float32)


def destandardize_linear_probe(clf, mean: np.ndarray | None, scale: np.ndarray | None) -> tuple[np.ndarray, float]:
    """Return raw-hidden-space weights for a classifier trained on standardized features."""
    w = clf.coef_.reshape(-1).astype(np.float32)
    b = float(clf.intercept_[0])
    if mean is None or scale is None:
        return w, b
    w_raw = (w / scale).astype(np.float32)
    b_raw = b - float(np.sum((mean / scale) * w))
    return w_raw, b_raw


def summarize_partition(name: str, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, a_platt: float, b_platt: float) -> dict:
    logits = X @ w.astype(np.float32) + float(b)
    probs = platt_sigmoid(logits, a_platt, b_platt)
    preds = (probs >= 0.5).astype(np.int64)
    return {
        "name": name,
        "count": int(len(y)),
        "positive_rate": float(y.mean()) if len(y) else None,
        "acc": float(accuracy_score(y, preds)) if len(y) else None,
        "f1": float(f1_score(y, preds)) if len(y) else None,
        "auc": safe_auc(y, probs),
    }


def require_split_indices(
    split_names: np.ndarray | None,
    target_splits: list[str] | None,
    *,
    arg_name: str,
) -> np.ndarray:
    if not target_splits:
        return np.array([], dtype=np.int64)
    if split_names is None:
        raise ValueError(
            f"{arg_name} was provided, but the hidden-state file has no split metadata. "
            "Re-extract with scripts/extract_prompt_hidden_states.py --manifest ..."
        )
    split_names = np.array([str(x) for x in split_names], dtype=object)
    target = set(target_splits)
    indices = np.array([idx for idx, name in enumerate(split_names) if name in target], dtype=np.int64)
    if len(indices) == 0:
        raise ValueError(f"No rows found for {arg_name}={target_splits}")
    return indices


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-states", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--kfold", type=int, default=5)
    parser.add_argument("--C", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-splits", nargs="+", help="Formal training splits, e.g. train")
    parser.add_argument("--calibration-splits", nargs="+", help="Formal calibration splits, e.g. dev")
    parser.add_argument("--eval-splits", nargs="+", help="Optional held-out evaluation splits, e.g. eval")
    parser.add_argument(
        "--standardize-features",
        action="store_true",
        help=(
            "Fit logistic regression on z-scored train features, then save equivalent "
            "raw-hidden-space weights so inference remains unchanged."
        ),
    )
    parser.add_argument(
        "--allow-legacy-insecure-data",
        action="store_true",
        help="Required to run the old same-pool k-fold protocol. Do not use for formal claims.",
    )
    args = parser.parse_args()

    hs_path = Path(args.hidden_states)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prompt_ids, y, sources, X, resolved_layer, prompt_keys, split_names = load_hidden_states(hs_path, args.layer)
    n, d = X.shape
    print(f"Loaded features: N={n}, hidden_dim={d}, pos_rate={y.mean():.3f}")
    print(f"Using layer (resolved)={int(resolved_layer[0])}")

    formal_mode = bool(args.train_splits or args.calibration_splits or args.eval_splits)

    if formal_mode:
        if not args.train_splits or not args.calibration_splits:
            raise ValueError("Formal mode requires both --train-splits and --calibration-splits.")
        train_idx = require_split_indices(split_names, args.train_splits, arg_name="--train-splits")
        calib_idx = require_split_indices(split_names, args.calibration_splits, arg_name="--calibration-splits")
        eval_idx = require_split_indices(split_names, args.eval_splits, arg_name="--eval-splits") if args.eval_splits else np.array([], dtype=np.int64)

        overlap = set(train_idx.tolist()) & set(calib_idx.tolist())
        overlap |= set(train_idx.tolist()) & set(eval_idx.tolist())
        overlap |= set(calib_idx.tolist()) & set(eval_idx.tolist())
        if overlap:
            raise ValueError(f"Formal split protocol has overlapping indices across splits: {sorted(overlap)[:10]}")

        Xtr, ytr = X[train_idx], y[train_idx]
        Xcal, ycal = X[calib_idx], y[calib_idx]
        Xev, yev = X[eval_idx], y[eval_idx]

        scaler_mean, scaler_scale = fit_feature_scaler(Xtr, args.standardize_features)
        Xtr_fit = apply_feature_scaler(Xtr, scaler_mean, scaler_scale)
        Xcal_fit = apply_feature_scaler(Xcal, scaler_mean, scaler_scale)

        clf = LogisticRegression(
            C=args.C,
            penalty="l2",
            solver="lbfgs",
            max_iter=4000,
            class_weight="balanced",
            random_state=args.seed,
        )
        clf.fit(Xtr_fit, ytr)
        w_raw, b_raw = destandardize_linear_probe(clf, scaler_mean, scaler_scale)

        logits_cal = Xcal @ w_raw + b_raw
        a_platt, b_platt = train_platt_calibration(logits_cal, ycal)

        partition_metrics = [
            summarize_partition("train", Xtr, ytr, w_raw, b_raw, a_platt, b_platt),
            summarize_partition("dev", Xcal, ycal, w_raw, b_raw, a_platt, b_platt),
        ]
        if len(eval_idx):
            partition_metrics.append(summarize_partition("eval", Xev, yev, w_raw, b_raw, a_platt, b_platt))

        for item in partition_metrics:
            auc_text = "nan" if item["auc"] is None else f"{item['auc']:.3f}"
            print(
                f"{item['name']}: n={item['count']} pos_rate={item['positive_rate']:.3f} "
                f"acc={item['acc']:.3f} f1={item['f1']:.3f} auc={auc_text}"
            )

        weights = w_raw.reshape(1, -1).astype(np.float32)
        biases = np.array([b_raw], dtype=np.float32)
        platt_A = np.array([a_platt], dtype=np.float32)
        platt_B = np.array([b_platt], dtype=np.float32)
        fold_prompt_ids = np.array([[]], dtype=object)
        prompt_to_fold: dict[str, int] = {}

        meta = {
            "model_source": str(hs_path),
            "layer_index_arg": args.layer,
            "layer_index_resolved": int(resolved_layer[0]),
            "C": args.C,
            "hidden_dim": d,
            "n_prompts": n,
            "seed": args.seed,
            "protocol_type": "formal_split",
            "feature_preprocessing": "standardized_train_features_destandardized_weights"
            if args.standardize_features
            else "raw_features",
            "train_splits": list(args.train_splits),
            "calibration_splits": list(args.calibration_splits),
            "eval_splits": list(args.eval_splits or []),
            "split_metrics": partition_metrics,
            "training_prompt_keys": [str(prompt_keys[i]) for i in train_idx] if prompt_keys is not None else [],
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
    else:
        if not args.allow_legacy_insecure_data:
            raise ValueError(
                "Legacy k-fold mode is disabled by default because it can train on the evaluation prompt pool. "
                "Re-run with --allow-legacy-insecure-data only for diagnostics, not for formal claims."
            )
        if split_names is not None and any(str(x) != "unspecified" for x in split_names):
            raise ValueError(
                "The hidden-state file already contains formal split metadata. "
                "Use --train-splits/--calibration-splits instead of legacy k-fold mode."
            )

        # Stratify by (binary label, source) to keep dataset balance consistent.
        composite_key = np.array([f"{int(bi)}__{s}" for bi, s in zip(y, sources)])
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
            scaler_mean, scaler_scale = fit_feature_scaler(Xtr, args.standardize_features)
            Xtr_fit = apply_feature_scaler(Xtr, scaler_mean, scaler_scale)

            clf = LogisticRegression(
                C=args.C,
                penalty="l2",
                solver="lbfgs",
                max_iter=4000,
                class_weight="balanced",
                random_state=args.seed,
            )
            clf.fit(Xtr_fit, ytr)
            w, b = destandardize_linear_probe(clf, scaler_mean, scaler_scale)

            logits_train = Xtr @ w + b
            a_platt, b_platt = train_platt_calibration(logits_train, ytr)

            logits_te = Xte @ w + b
            p_te = platt_sigmoid(logits_te, a_platt, b_platt)
            preds_te = (p_te >= 0.5).astype(np.int64)

            acc = accuracy_score(yte, preds_te)
            f1 = f1_score(yte, preds_te)
            auc = safe_auc(yte, p_te)

            print(
                f"Fold {fold_idx}: n_train={len(train_idx)} n_test={len(test_idx)} "
                f"acc={acc:.3f} f1={f1:.3f} auc={auc if auc is not None else float('nan'):.3f} "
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
            metrics["auc"].append(auc)

        weights = np.stack(weights_list, axis=0).astype(np.float32)
        biases = np.array(biases_list, dtype=np.float32)
        platt_A = np.array(platt_a_list, dtype=np.float32)
        platt_B = np.array(platt_b_list, dtype=np.float32)

        mean_auc_values = [x for x in metrics["auc"] if x is not None]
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
            "mean_auc": float(np.mean(mean_auc_values)) if mean_auc_values else None,
            "protocol_type": "legacy_kfold_same_pool",
            "feature_preprocessing": "standardized_train_features_destandardized_weights"
            if args.standardize_features
            else "raw_features",
            "integrity_warning": (
                "Legacy k-fold training uses the same prompt pool for feature extraction, training, "
                "and downstream evaluation. Treat results as diagnostic only."
            ),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

        print()
        print("Summary across folds:")
        print(f"  mean_acc = {meta['mean_acc']:.3f}")
        print(f"  mean_f1  = {meta['mean_f1']:.3f}")
        if meta["mean_auc"] is not None:
            print(f"  mean_auc = {meta['mean_auc']:.3f}")
        else:
            print("  mean_auc = nan")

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
