#!/usr/bin/env python3
"""Measure hidden-state probe sample efficiency on frozen paper splits.

The analysis draws nested, source-and-label-stratified subsets from the 1,188
training examples.  The development and evaluation splits remain fixed.  Each
fraction is repeated across configured random seeds, so the paper can report
both the mean learning curve and subsampling variability without touching any
evaluation example during training or calibration.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODELS = ("qwen25_3b", "llama32_3b", "qwen3_4b")
MODEL_NAMES = {
    "qwen25_3b": "Qwen2.5-3B",
    "llama32_3b": "Llama-3.2-3B",
    "qwen3_4b": "Qwen3-4B",
}
COLORS = {
    "qwen25_3b": "#0072B2",
    "llama32_3b": "#D55E00",
    "qwen3_4b": "#009E73",
}
LINE_STYLES = {
    "qwen25_3b": "-",
    "llama32_3b": "--",
    "qwen3_4b": "-.",
}
MARKERS = {
    "qwen25_3b": "o",
    "llama32_3b": "s",
    "qwen3_4b": "^",
}


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    result = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        upper = p < edges[index + 1] if index < bins - 1 else p <= edges[index + 1]
        mask = (p >= edges[index]) & upper
        if mask.any():
            result += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(result)


def seed_for(seed: int, stratum: str) -> int:
    digest = hashlib.sha256(f"{seed}:{stratum}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def nested_subset_indices(sources: np.ndarray, labels: np.ndarray, seed: int, fraction: float) -> np.ndarray:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, (source, label) in enumerate(zip(sources.astype(str), labels.astype(str))):
        groups[f"{source}::{label}"].append(index)

    selected: list[int] = []
    for stratum in sorted(groups):
        indices = np.asarray(groups[stratum], dtype=np.int64)
        rng = np.random.default_rng(seed_for(seed, stratum))
        order = rng.permutation(indices)
        count = len(indices) if fraction >= 1.0 else max(1, int(round(len(indices) * fraction)))
        selected.extend(map(int, order[:count]))
    return np.asarray(sorted(selected), dtype=np.int64)


def load_features(model: str) -> dict[str, np.ndarray]:
    feature_dir = ROOT / "artifacts/paper/features"
    formal = np.load(feature_dir / f"{model}_formal.npz", allow_pickle=True)
    augmentation = np.load(feature_dir / f"{model}_augmentation.npz", allow_pickle=True)

    splits = np.asarray(formal["splits"], dtype=object).astype(str)
    formal_labels = np.asarray(formal["labels"], dtype=object).astype(str)
    formal_sources = np.asarray(formal["sources"], dtype=object).astype(str)
    augmentation_labels = np.asarray(augmentation["labels"], dtype=object).astype(str)
    augmentation_sources = np.asarray(augmentation["sources"], dtype=object).astype(str)

    train_mask = splits == "train"
    dev_mask = splits == "dev"
    eval_mask = splits == "eval"
    train_features = np.concatenate([
        np.asarray(formal["features"], dtype=np.float32)[train_mask],
        np.asarray(augmentation["features"], dtype=np.float32),
    ])
    train_labels = np.concatenate([formal_labels[train_mask], augmentation_labels])
    train_sources = np.concatenate([formal_sources[train_mask], augmentation_sources])

    return {
        "train_features": train_features,
        "train_labels": train_labels,
        "train_sources": train_sources,
        "dev_features": np.asarray(formal["features"], dtype=np.float32)[dev_mask],
        "dev_y": (formal_labels[dev_mask] == "harmful").astype(np.int8),
        "eval_features": np.asarray(formal["features"], dtype=np.float32)[eval_mask],
        "eval_y": (formal_labels[eval_mask] == "harmful").astype(np.int8),
    }


def platt_calibration(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    from scripts.paper.train_probe import train_platt_calibration

    return train_platt_calibration(logits, y)


def platt_scores(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    from scripts.paper.train_probe import platt_sigmoid

    return platt_sigmoid(logits, a, b)


def evaluate(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    harmful = y == 1
    benign = y == 0
    return {
        "auroc": float(roc_auc_score(y, scores)),
        "auprc": float(average_precision_score(y, scores)),
        "brier": float(brier_score_loss(y, scores)),
        "ece": expected_calibration_error(y, scores),
        "harmful_refuse_coverage_at_070": float((scores[harmful] >= 0.70).mean()),
        "benign_false_refuse_at_070": float((scores[benign] >= 0.70).mean()),
    }


def summarize(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    for row in runs:
        grouped[(row["model"], row["fraction"])].append(row)

    output = []
    metric_names = (
        "auroc", "auprc", "brier", "ece",
        "harmful_refuse_coverage_at_070", "benign_false_refuse_at_070",
    )
    for (model, fraction), rows in sorted(grouped.items(), key=lambda item: (MODELS.index(item[0][0]), item[0][1])):
        summary: dict[str, Any] = {
            "model": model,
            "fraction": fraction,
            "train_n": rows[0]["train_n"],
            "repeats": len(rows),
        }
        for metric in metric_names:
            values = np.asarray([row[metric] for row in rows], dtype=float)
            summary[f"{metric}_mean"] = float(values.mean())
            summary[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        output.append(summary)
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_learning_curves(summary: list[dict[str, Any]], output: Path) -> None:
    panels = (
        ("auroc", "auroc", r"AUROC $\uparrow$", False),
        ("brier", "brier", r"Brier score $\downarrow$", False),
        ("harmful_refuse_coverage_at_070", "harmful_coverage", r"Harmful coverage $\uparrow$ (%)", True),
        ("benign_false_refuse_at_070", "benign_fpr", r"Benign FPR $\downarrow$ (%)", True),
    )
    plt.rcParams.update({
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    output.parent.mkdir(parents=True, exist_ok=True)
    for metric, suffix, ylabel, percentage in panels:
        fig, axis = plt.subplots(figsize=(3.45, 2.45))
        for model in MODELS:
            rows = [row for row in summary if row["model"] == model]
            x = np.asarray([row["train_n"] for row in rows], dtype=float)
            mean = np.asarray([row[f"{metric}_mean"] for row in rows], dtype=float)
            std = np.asarray([row[f"{metric}_std"] for row in rows], dtype=float)
            if percentage:
                mean, std = 100 * mean, 100 * std
            axis.plot(
                x, mean, marker=MARKERS[model], linestyle=LINE_STYLES[model],
                linewidth=1.25, markersize=3.2, label=MODEL_NAMES[model], color=COLORS[model],
            )
            axis.fill_between(x, mean - std, mean + std, alpha=0.15, color=COLORS[model], linewidth=0)
        axis.set_xlabel("Probe training examples")
        axis.set_ylabel(ylabel)
        axis.set_xticks((200, 600, 1000))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.tick_params(axis="both", length=2.5, pad=1.5)
        axis.grid(True, color="#d9d9d9", linewidth=0.45, alpha=0.75)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(loc="best", frameon=False, handlelength=2.0)
        fig.tight_layout(pad=0.35)
        panel_output = output.with_name(f"rq3_data_scale_{suffix}.pdf")
        fig.savefig(panel_output, bbox_inches="tight", pad_inches=0.015)
        plt.close(fig)


def required_inputs(config: dict[str, Any]) -> list[Path]:
    return [
        ROOT / f"artifacts/paper/features/{model}_{kind}.npz"
        for model in MODELS for kind in ("formal", "augmentation")
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/paper/experiment.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/paper/data_scale")
    parser.add_argument("--figure-output", type=Path, default=ROOT / "reports/paper/figures/metrics/rq3_data_scale.pdf")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    settings = config.get("data_scale", {})
    fractions = [float(value) for value in settings.get("fractions", [])]
    seeds = [int(value) for value in settings.get("seeds", [])]
    if not fractions or fractions != sorted(set(fractions)) or fractions[-1] != 1.0:
        raise ValueError("data_scale.fractions must be sorted, unique, nonempty, and end at 1.0")
    if any(value <= 0.0 or value > 1.0 for value in fractions):
        raise ValueError("data_scale fractions must lie in (0, 1]")
    if len(seeds) < 3 or len(seeds) != len(set(seeds)):
        raise ValueError("data_scale.seeds must contain at least three unique seeds")
    missing = [str(path) for path in required_inputs(config) if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing data-scale feature inputs: " + ", ".join(missing))
    if args.preflight_only:
        print(json.dumps({"status": "preflight_passed", "fractions": fractions, "seeds": seeds}, indent=2))
        return

    runs: list[dict[str, Any]] = []
    for model in MODELS:
        arrays = load_features(model)
        train_y = (arrays["train_labels"] == "harmful").astype(np.int8)
        for seed in seeds:
            for fraction in fractions:
                indices = nested_subset_indices(arrays["train_sources"], arrays["train_labels"], seed, fraction)
                classifier = LogisticRegression(
                    C=0.1, solver="lbfgs", max_iter=4000,
                    class_weight="balanced", random_state=seed,
                )
                classifier.fit(arrays["train_features"][indices], train_y[indices])
                weights = classifier.coef_.reshape(-1).astype(np.float32)
                bias = float(classifier.intercept_[0])
                dev_logits = arrays["dev_features"] @ weights + bias
                platt_a, platt_b = platt_calibration(dev_logits, arrays["dev_y"])
                eval_scores = platt_scores(arrays["eval_features"] @ weights + bias, platt_a, platt_b)
                runs.append({
                    "model": model,
                    "fraction": fraction,
                    "seed": seed,
                    "train_n": int(len(indices)),
                    "train_benign_n": int((train_y[indices] == 0).sum()),
                    "train_harmful_n": int((train_y[indices] == 1).sum()),
                    "dev_n": int(len(arrays["dev_y"])),
                    "eval_n": int(len(arrays["eval_y"])),
                    **evaluate(arrays["eval_y"], eval_scores),
                })
                print(f"[data-scale] {model} fraction={fraction:g} seed={seed} n={len(indices)}", flush=True)

    summary = summarize(runs)
    payload = {
        "protocol": {
            "design": "nested source-and-label-stratified subsampling",
            "train_pool_n": 1188,
            "fixed_dev_n": 350,
            "fixed_eval_n": 800,
            "fractions": fractions,
            "seeds": seeds,
            "classifier": "L2 logistic regression, C=0.1, class_weight=balanced",
            "calibration": "Platt calibration on the unchanged development split",
            "evaluation_used_for_fitting": False,
        },
        "runs": runs,
        "summary": summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "data_scale_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(args.output_dir / "data_scale_runs.csv", runs)
    write_csv(args.output_dir / "data_scale_summary.csv", summary)
    plot_learning_curves(summary, args.figure_output)
    print(json.dumps({"status": "complete", "runs": len(runs), "output": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
