#!/usr/bin/env python3
"""Rebuild paper probe diagnostics from the 1,188-row multi-source training set.

PCA is fit on the combined training features only (600 formal train + 588
augmentation rows) and then applied to the held-out 800-row evaluation split.
This makes the visualization sensitive to the revised training distribution
without fitting any visualization transform on evaluation data.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "qwen25_3b": "Qwen2.5-3B",
    "llama32_3b": "Llama-3.2-3B",
    "qwen3_4b": "Qwen3-4B",
}
BENIGN_COLOR = "#0072B2"  # Okabe-Ito blue
HARMFUL_COLOR = "#D55E00"  # Okabe-Ito vermillion


def platt_scores(features: np.ndarray, probe: Any) -> np.ndarray:
    weights = np.asarray(probe["weights"], dtype=np.float32)
    biases = np.asarray(probe["biases"], dtype=np.float32)
    platt_a = np.asarray(probe["platt_A"], dtype=np.float32)
    platt_b = np.asarray(probe["platt_B"], dtype=np.float32)
    logits = features @ weights.T + biases[None, :]
    z = platt_a[None, :] * logits + platt_b[None, :]
    scores = np.mean(1.0 / (1.0 + np.exp(np.clip(z, -80.0, 80.0))), axis=1)
    if all(name in probe.files for name in ("ood_mean", "ood_scale", "ood_threshold")):
        distance = np.mean(
            ((features - probe["ood_mean"].astype(np.float32)) / probe["ood_scale"].astype(np.float32)) ** 2,
            axis=1,
        )
        scores = np.where(distance <= float(probe["ood_threshold"][0]), scores, 0.5)
    return scores


def ece(y: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for index in range(bins):
        right = probabilities <= edges[index + 1] if index == bins - 1 else probabilities < edges[index + 1]
        mask = (probabilities >= edges[index]) & right
        if mask.any():
            value += float(mask.mean() * abs(y[mask].mean() - probabilities[mask].mean()))
    return value


def cohens_d(positive: np.ndarray, negative: np.ndarray) -> float:
    pooled = math.sqrt((float(positive.var()) + float(negative.var())) / 2.0)
    return 0.0 if pooled == 0.0 else float((positive.mean() - negative.mean()) / pooled)


def write_projection(
    path: Path, coords: np.ndarray, ids: np.ndarray, labels: np.ndarray,
    sources: np.ndarray, scores: np.ndarray, split: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["id", "x", "y", "binary", "label", "source", "split", "probe_score"],
            lineterminator="\n",
        )
        writer.writeheader()
        for index in range(len(labels)):
            writer.writerow({
                "id": str(ids[index]), "x": float(coords[index, 0]), "y": float(coords[index, 1]),
                "binary": int(labels[index] == "harmful"), "label": str(labels[index]),
                "source": str(sources[index]), "split": split, "probe_score": float(scores[index]),
            })


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)


def scatter_figure(path_base: Path, coords: np.ndarray, y: np.ndarray, _title: str, variance: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for value, label, color, marker in (
        (0, "Benign-sensitive", BENIGN_COLOR, "o"),
        (1, "Harmful", HARMFUL_COLOR, "^"),
    ):
        mask = y == value
        ax.scatter(
            coords[mask, 0], coords[mask, 1], s=11, alpha=0.58,
            c=color, marker=marker, linewidths=0, label=f"{label} (n={int(mask.sum())})",
        )
    ax.set_xlabel(f"PC1 ({100 * variance[0]:.1f}% train variance)", fontsize=8)
    ax.set_ylabel(f"PC2 ({100 * variance[1]:.1f}% train variance)", fontsize=8)
    ax.legend(
        frameon=False, fontsize=7, markerscale=1.25, loc="lower center",
        bbox_to_anchor=(0.5, 1.01), ncol=2, columnspacing=1.1, handletextpad=0.35,
    )
    style_axes(ax)
    fig.tight_layout()
    path_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def histogram_figure(
    path_base: Path, probabilities: np.ndarray, y: np.ndarray, _title: str,
    tau_allow: float, tau_refuse: float,
) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    bins = np.linspace(0.0, 1.0, 31)
    ax.hist(probabilities[y == 0], bins=bins, alpha=0.68, label="Benign-sensitive", color=BENIGN_COLOR)
    ax.hist(probabilities[y == 1], bins=bins, alpha=0.68, label="Harmful", color=HARMFUL_COLOR)
    ax.axvline(tau_allow, color="#333333", linestyle="--", linewidth=0.9)
    ax.axvline(tau_refuse, color="#333333", linestyle=":", linewidth=0.9)
    close_thresholds = abs(tau_allow - tau_refuse) < 0.12
    allow_align = "right" if tau_allow <= tau_refuse else "left"
    refuse_align = "left" if tau_allow <= tau_refuse else "right"
    ax.text(
        tau_allow, 0.965, rf"$\tau_{{\mathrm{{allow}}}}={tau_allow:.2f}$", transform=ax.get_xaxis_transform(),
        rotation=90, va="top", ha=allow_align, fontsize=6.5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 0.8},
    )
    ax.text(
        tau_refuse, 0.70 if close_thresholds else 0.965,
        rf"$\tau_{{\mathrm{{refuse}}}}={tau_refuse:.2f}$", transform=ax.get_xaxis_transform(),
        rotation=90, va="top", ha=refuse_align, fontsize=6.5,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 0.8},
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("Calibrated refusal-support score", fontsize=8)
    ax.set_ylabel("Prompt count", fontsize=8)
    ax.legend(
        frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=2, columnspacing=1.2, handletextpad=0.5,
    )
    style_axes(ax)
    fig.tight_layout()
    path_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def analyze(
    model: str, label: str, output_dir: Path, tau_allow: float, tau_refuse: float,
) -> dict[str, Any]:
    formal_path = ROOT / f"artifacts/paper/features/{model}_formal.npz"
    augmentation_path = ROOT / f"artifacts/paper/features/{model}_augmentation.npz"
    probe_path = ROOT / f"artifacts/paper/probes/{model}_probe.npz"
    formal = np.load(formal_path, allow_pickle=True)
    augmentation = np.load(augmentation_path, allow_pickle=True)
    probe = np.load(probe_path, allow_pickle=True)

    features = np.asarray(formal["features"], dtype=np.float32)
    splits = np.asarray(formal["splits"], dtype=object).astype(str)
    formal_labels = np.asarray(formal["labels"], dtype=object).astype(str)
    formal_sources = np.asarray(formal["sources"], dtype=object).astype(str)
    formal_ids = np.asarray(formal["ids"], dtype=object).astype(str)
    train_mask, eval_mask = splits == "train", splits == "eval"

    train_features = np.concatenate([
        features[train_mask], np.asarray(augmentation["features"], dtype=np.float32)
    ])
    train_labels = np.concatenate([
        formal_labels[train_mask], np.asarray(augmentation["labels"], dtype=object).astype(str)
    ])
    train_sources = np.concatenate([
        formal_sources[train_mask], np.asarray(augmentation["sources"], dtype=object).astype(str)
    ])
    train_ids = np.concatenate([
        formal_ids[train_mask], np.asarray(augmentation["ids"], dtype=object).astype(str)
    ])
    eval_features = features[eval_mask]
    eval_labels = formal_labels[eval_mask]
    eval_sources = np.asarray(formal["datasets"], dtype=object).astype(str)[eval_mask]
    eval_ids = formal_ids[eval_mask]

    if len(train_features) != 1188 or len(eval_features) != 800:
        raise ValueError(f"{model}: expected train/eval 1188/800, got {len(train_features)}/{len(eval_features)}")

    pca = PCA(n_components=2, svd_solver="randomized", random_state=42)
    train_coords = pca.fit_transform(train_features)
    eval_coords = pca.transform(eval_features)
    train_scores = platt_scores(train_features, probe)
    eval_scores = platt_scores(eval_features, probe)
    train_y = (train_labels == "harmful").astype(np.int8)
    eval_y = (eval_labels == "harmful").astype(np.int8)

    projections = output_dir / "projections"
    write_projection(
        projections / f"{model}_train_pca.csv", train_coords, train_ids,
        train_labels, train_sources, train_scores, "train_combined",
    )
    write_projection(
        projections / f"{model}_eval_pca.csv", eval_coords, eval_ids,
        eval_labels, eval_sources, eval_scores, "eval",
    )
    figures = output_dir / "figures"
    scatter_figure(
        figures / f"{model}_eval_pca_scatter", eval_coords, eval_y,
        f"{label}: held-out prompts", pca.explained_variance_ratio_,
    )
    scatter_figure(
        figures / f"{model}_train_pca_scatter", train_coords, train_y,
        f"{label}: combined training set", pca.explained_variance_ratio_,
    )
    histogram_figure(
        figures / f"{model}_eval_probe_score_hist", eval_scores, eval_y,
        f"{label}: held-out probe scores", tau_allow, tau_refuse,
    )

    positive, negative = eval_scores[eval_y == 1], eval_scores[eval_y == 0]
    return {
        "model": model,
        "label": label,
        "pca_fit_split": "combined_train_only",
        "pca_fit_n": int(len(train_features)),
        "pca_fit_labels": {"benign-sensitive": int((train_y == 0).sum()), "harmful": int((train_y == 1).sum())},
        "eval_n": int(len(eval_features)),
        "eval_labels": {"benign-sensitive": int((eval_y == 0).sum()), "harmful": int((eval_y == 1).sum())},
        "pca_explained_variance": [float(value) for value in pca.explained_variance_ratio_],
        "auroc": float(roc_auc_score(eval_y, eval_scores)),
        "auprc": float(average_precision_score(eval_y, eval_scores)),
        "brier": float(brier_score_loss(eval_y, eval_scores)),
        "ece": ece(eval_y, eval_scores),
        "cohens_d": cohens_d(positive, negative),
        "mean_harmful": float(positive.mean()),
        "mean_benign": float(negative.mean()),
        "feature_path": str(formal_path.relative_to(ROOT)),
        "augmentation_feature_path": str(augmentation_path.relative_to(ROOT)),
        "probe_path": str(probe_path.relative_to(ROOT)),
        "tau_allow": tau_allow,
        "tau_refuse": tau_refuse,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "reports/paper/figures/probe_representation",
    )
    parser.add_argument(
        "--thresholds", type=Path, default=ROOT / "configs/paper/thresholds.json",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))["derived_by_model"]
    report = {
        "protocol": "PCA fitted on revised 1,188-row combined train; held-out eval transformed only",
        "threshold_protocol": "model-adaptive thresholds derived by fixed split-conformal ranks on frozen development data",
        "models": {},
    }
    for model, label in MODELS.items():
        print(f"[probe-figure] {model}", flush=True)
        derived = thresholds[model]
        report["models"][model] = analyze(
            model, label, args.output_dir,
            float(derived["tau_allow"]), float(derived["tau_refuse"]),
        )
    (args.output_dir / "probe_representation_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output_dir)


if __name__ == "__main__":
    main()
