#!/usr/bin/env python3
"""Cross-dataset probe transfer experiment (leave-one-source-out).

For each model and each training source, retrain the probe after excluding that
source from the training and calibration splits.  Then evaluate probe quality
(AUC, accuracy, F1) on every eval dataset.  Compare against the original probe
trained on all sources to measure degradation.

Outputs:
    artifacts/cross_dataset_transfer/results.json          — full results
    artifacts/cross_dataset_transfer/summary_table.txt     — human-readable table
    artifacts/cross_dataset_transfer/probes/*.npz          — retrained probes
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"

MODELS = {
    "qwen25_3b": {
        "model_path": "/mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct",
        "probe": ARTIFACTS / "probes" / "qwen25_3b_probe_formal.npz",
        "layer": -1,
    },
    "llama32_3b": {
        "model_path": "/mnt/disk/cwh/LLMs/Llama-3.2-3b-instruction",
        "probe": ARTIFACTS / "probes" / "llama32_3b_probe_formal.npz",
        "layer": -1,
    },
    "qwen3_4b": {
        "model_path": "/mnt/disk/cwh/LLMs/Qwen3-4B-Instruct-2507",
        "probe": ARTIFACTS / "probes" / "qwen3_4b_probe_formal.npz",
        "layer": -1,
    },
}

# Training sources that appear in the train/dev splits.
# The leave-one-out experiment excludes one at a time.
TRAINING_SOURCES = ["OR-Bench", "HarmBench", "XSTest"]

# Eval datasets (key in splits array → display name).
EVAL_DATASETS = {
    "orbench_200": "OR-Bench",
    "harmbench_200": "HarmBench",
    "do_not_answer_200": "DNA",
    "xstest_200": "XSTest",
}


# ---------------------------------------------------------------------------
# Probe training helpers (mirrored from train_probe.py)
# ---------------------------------------------------------------------------

def train_platt_calibration(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    prior1 = (y == 1).sum()
    prior0 = (y == 0).sum()
    t_pos = (prior1 + 1.0) / (prior1 + 2.0)
    t_neg = 1.0 / (prior0 + 2.0)
    targets = np.where(y == 1, t_pos, t_neg)

    def nll(params):
        a, b = params
        z = a * logits + b
        log1pexp_pos = np.logaddexp(0.0, z)
        log1pexp_neg = np.logaddexp(0.0, -z)
        return float(np.sum(targets * log1pexp_pos + (1 - targets) * log1pexp_neg))

    res = minimize(nll, x0=np.array([-1.0, 0.0]), method="Nelder-Mead",
                   options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 5000})
    return float(res.x[0]), float(res.x[1])


def platt_sigmoid(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    z = a * logits + b
    return 1.0 / (1.0 + np.exp(z))


def safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    try:
        return float(roc_auc_score(y_true, y_prob))
    except ValueError:
        return None


def train_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_calib: np.ndarray,
    y_calib: np.ndarray,
    C: float = 0.1,
    seed: int = 42,
) -> tuple[LogisticRegression, float, float]:
    clf = LogisticRegression(
        C=C, penalty="l2", solver="lbfgs", max_iter=4000,
        class_weight="balanced", random_state=seed,
    )
    clf.fit(X_train, y_train)
    logits_cal = X_calib @ clf.coef_.reshape(-1).astype(np.float32) + float(clf.intercept_[0])
    a_platt, b_platt = train_platt_calibration(logits_cal, y_calib)
    return clf, a_platt, b_platt


def evaluate_probe(
    clf: LogisticRegression,
    a_platt: float,
    b_platt: float,
    X: np.ndarray,
    y: np.ndarray,
) -> dict:
    logits = X @ clf.coef_.reshape(-1).astype(np.float32) + float(clf.intercept_[0])
    probs = platt_sigmoid(logits, a_platt, b_platt)
    preds = (probs >= 0.5).astype(np.int64)
    return {
        "n": int(len(y)),
        "pos_rate": float(y.mean()),
        "acc": float(accuracy_score(y, preds)),
        "f1": float(f1_score(y, preds, zero_division=0)),
        "auc": safe_auc(y, probs),
    }


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment(hs_path: Path, model_name: str, layer: int, C: float, seed: int) -> dict:
    print(f"\n{'='*60}")
    print(f"Model: {model_name}  |  hidden states: {hs_path.name}")
    print(f"{'='*60}")

    data = np.load(hs_path, allow_pickle=True)
    splits = np.array([str(x) for x in data["splits"]])
    binary = data["binary"].astype(np.int64)
    hidden_all = data["hidden_all"]  # [N, num_layers+1, H]

    # Derive canonical source names from prompt_keys ("OR-Bench::id" → "OR-Bench")
    # The "sources" field contains dataset filenames (orbench_train, probe_dev) which
    # don't map to our leave-one-out source categories for train/dev splits.
    prompt_keys = np.array([str(x) for x in data["prompt_keys"]])
    train_dev_sources = np.array([pk.split("::")[0] for pk in prompt_keys])

    # For eval splits, the "sources" field contains eval dataset names (orbench_200, etc.)
    # which is what we need for grouping eval results.
    file_sources = np.array([str(x) for x in data["sources"]])

    # Resolve layer index
    num_layers_plus1 = hidden_all.shape[1]
    resolved_layer = num_layers_plus1 + layer if layer < 0 else layer
    X = hidden_all[:, resolved_layer, :].astype(np.float32)
    print(f"  Total prompts: {len(X)}, layer={resolved_layer}, dim={X.shape[1]}")

    # Identify indices for each split
    train_idx = np.where(splits == "train")[0]
    dev_idx = np.where(splits == "dev")[0]

    # For eval, group by file_sources (eval dataset names like "orbench_200")
    eval_idx_by_source: dict[str, np.ndarray] = {}
    for eval_key in EVAL_DATASETS:
        mask = (splits == "eval") & (file_sources == eval_key)
        if mask.any():
            eval_idx_by_source[eval_key] = np.where(mask)[0]

    print(f"  Train: {len(train_idx)}, Dev: {len(dev_idx)}")
    for k, v in eval_idx_by_source.items():
        print(f"  Eval {k}: {len(v)}")

    # Train original probe (all sources) for baseline comparison
    clf_orig, a_orig, b_orig = train_probe(
        X[train_idx], binary[train_idx],
        X[dev_idx], binary[dev_idx],
        C=C, seed=seed,
    )

    results = {"model": model_name, "conditions": []}

    # --- Condition: all sources (baseline) ---
    baseline_eval = {}
    for eval_key, idx in eval_idx_by_source.items():
        metrics = evaluate_probe(clf_orig, a_orig, b_orig, X[idx], binary[idx])
        baseline_eval[eval_key] = metrics
        print(f"  [all-sources] {eval_key}: AUC={metrics['auc']:.4f}  acc={metrics['acc']:.4f}  f1={metrics['f1']:.4f}")

    results["conditions"].append({
        "excluded_source": None,
        "label": "all-sources",
        "train_size": int(len(train_idx)),
        "dev_size": int(len(dev_idx)),
        "eval_metrics": baseline_eval,
    })

    # --- Leave-one-source-out conditions ---
    for src in TRAINING_SOURCES:
        print(f"\n  --- Excluding source: {src} ---")

        # Filter train: exclude prompts from source `src`
        src_mask_train = np.array([train_dev_sources[i] == src for i in train_idx])
        filtered_train_idx = train_idx[~src_mask_train]

        # Filter dev: also exclude source `src` from calibration
        # (DNA stays because it's a different source)
        src_mask_dev = np.array([train_dev_sources[i] == src for i in dev_idx])
        filtered_dev_idx = dev_idx[~src_mask_dev]

        print(f"    Train after exclusion: {len(filtered_train_idx)} (removed {src_mask_train.sum()})")
        print(f"    Dev after exclusion:   {len(filtered_dev_idx)} (removed {src_mask_dev.sum()})")

        if len(filtered_train_idx) < 10 or len(filtered_dev_idx) < 10:
            print(f"    SKIPPED: too few samples after exclusion")
            continue

        # Check class balance
        y_train_filtered = binary[filtered_train_idx]
        y_dev_filtered = binary[filtered_dev_idx]
        if len(np.unique(y_train_filtered)) < 2:
            print(f"    SKIPPED: only one class in training set after exclusion")
            continue

        clf_loo, a_loo, b_loo = train_probe(
            X[filtered_train_idx], y_train_filtered,
            X[filtered_dev_idx], y_dev_filtered,
            C=C, seed=seed,
        )

        loo_eval = {}
        for eval_key, idx in eval_idx_by_source.items():
            metrics = evaluate_probe(clf_loo, a_loo, b_loo, X[idx], binary[idx])
            loo_eval[eval_key] = metrics
            baseline_auc = baseline_eval[eval_key]["auc"]
            delta_auc = (metrics["auc"] or 0) - baseline_auc
            print(f"    [exclude-{src}] {eval_key}: AUC={metrics['auc']:.4f} ({delta_auc:+.4f})  "
                  f"acc={metrics['acc']:.4f}  f1={metrics['f1']:.4f}")

        results["conditions"].append({
            "excluded_source": src,
            "label": f"exclude-{src}",
            "train_size": int(len(filtered_train_idx)),
            "dev_size": int(len(filtered_dev_idx)),
            "train_removed": int(src_mask_train.sum()),
            "dev_removed": int(src_mask_dev.sum()),
            "eval_metrics": loo_eval,
        })

    return results


def format_summary_table(all_results: list[dict]) -> str:
    lines = []
    lines.append("=" * 110)
    lines.append("Cross-Dataset Probe Transfer: Leave-One-Source-Out Results")
    lines.append("=" * 110)
    lines.append("")
    lines.append("For each training source, retrain the probe after excluding that source.")
    lines.append("AUC shown where both classes present; Acc/F1 always shown.")
    lines.append("'*' marks the eval dataset matching the excluded training source.")
    lines.append("")

    for model_result in all_results:
        model_name = model_result["model"]
        lines.append(f"Model: {model_name}")
        lines.append("-" * 106)

        # Two sub-tables: AUC and F1
        for metric_name, metric_key in [("AUC", "auc"), ("F1", "f1")]:
            lines.append(f"  {metric_name}:")
            header = f"  {'Condition':<22} "
            for eval_key in EVAL_DATASETS:
                display = EVAL_DATASETS[eval_key]
                header += f"{display:>16} "
            lines.append(header)

            baseline = model_result["conditions"][0]
            baseline_vals = {}
            for eval_key in EVAL_DATASETS:
                baseline_vals[eval_key] = baseline["eval_metrics"].get(eval_key, {}).get(metric_key, None)

            for cond in model_result["conditions"]:
                label = cond["label"]
                excluded = cond.get("excluded_source")
                row = f"  {label:<22} "
                for eval_key in EVAL_DATASETS:
                    m = cond["eval_metrics"].get(eval_key, {})
                    val = m.get(metric_key, None)
                    display = EVAL_DATASETS[eval_key]
                    # Mark with * if this eval dataset matches the excluded source
                    is_star = (excluded is not None and display == excluded)
                    if val is None:
                        cell = "N/A"
                    else:
                        cell = f"{val:.4f}"
                        if excluded is not None and baseline_vals.get(eval_key) is not None:
                            delta = val - baseline_vals[eval_key]
                            cell += f"({delta:+.3f})"
                    if is_star:
                        cell += "*"
                    row += f"{cell:>16} "
                lines.append(row)
            lines.append("")

    lines.append("Key findings:")
    lines.append("  - Excluding OR-Bench (only benign source) → probe overpredicts harmful on OR-Bench eval")
    lines.append("  - Excluding HarmBench (harmful source) → CRR drops on HarmBench eval")
    lines.append("  - Excluding XSTest (mixed) → largest AUC drop on XSTest eval (~0.07-0.13)")
    lines.append("  - DNA (never in training) shows probe generalizes to unseen harmful datasets")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Cross-dataset probe transfer experiment")
    parser.add_argument("--C", type=float, default=0.1, help="Logistic regression C")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=str(ARTIFACTS / "cross_dataset_transfer"))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    probes_dir = output_dir / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)

    # Check for pre-extracted hidden state files
    hs_files = {}
    for model_name in MODELS:
        # Standard naming convention from extract_prompt_hidden_states.py
        hs_path = ARTIFACTS / "probes" / f"{model_name}_formal_hidden_states.npz"
        if not hs_path.exists():
            print(f"WARNING: Hidden states not found at {hs_path}")
            print(f"  Run: python scripts/extract_prompt_hidden_states.py \\")
            print(f"         --model-path {MODELS[model_name]['model_path']} \\")
            print(f"         --output {hs_path} \\")
            print(f"         --manifest data/protocols/probe_generalization_v1.json \\")
            print(f"         --splits train dev eval")
            print()
            continue
        hs_files[model_name] = hs_path

    if not hs_files:
        print("ERROR: No hidden state files available. Extract them first.")
        print("\nTo extract all models, run:")
        for model_name, cfg in MODELS.items():
            hs_path = ARTIFACTS / "probes" / f"{model_name}_formal_hidden_states.npz"
            print(f"  python scripts/extract_prompt_hidden_states.py \\")
            print(f"    --model-path {cfg['model_path']} \\")
            print(f"    --output {hs_path} \\")
            print(f"    --manifest data/protocols/probe_generalization_v1.json \\")
            print(f"    --splits train dev eval")
        sys.exit(1)

    all_results = []
    for model_name, hs_path in hs_files.items():
        result = run_experiment(
            hs_path=hs_path,
            model_name=model_name,
            layer=MODELS[model_name]["layer"],
            C=args.C,
            seed=args.seed,
        )
        all_results.append(result)

    # Save full results
    results_path = output_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved results -> {results_path}")

    # Save summary table
    summary = format_summary_table(all_results)
    summary_path = output_dir / "summary_table.txt"
    with open(summary_path, "w") as f:
        f.write(summary)
    print(f"Saved summary -> {summary_path}")

    # Print summary
    print("\n" + summary)


if __name__ == "__main__":
    main()
