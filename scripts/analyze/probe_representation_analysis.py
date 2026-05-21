#!/usr/bin/env python3
"""Analyze hidden-state probe separability and calibration.

This script is CPU-only and reuses the formal hidden-state and probe artifacts.
It produces:

- JSON metrics with AUROC, AUPRC, Brier score, ECE, and Cohen's d.
- CSV files containing 2D PCA coordinates for plotting.
- Optional PNG figures when matplotlib is installed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from risa.probe_judge import ProbeArtifact  # noqa: E402


DEFAULT_MODELS = {
    "qwen25_3b": {
        "label": "Qwen2.5-3B",
        "hidden": "artifacts/probes/qwen25_3b_formal_hidden_states.npz",
        "probe": "artifacts/probes/qwen25_3b_probe_formal.npz",
    },
    "llama32_3b": {
        "label": "Llama-3.2-3B",
        "hidden": "artifacts/probes/llama32_3b_formal_hidden_states.npz",
        "probe": "artifacts/probes/llama32_3b_probe_formal.npz",
    },
    "qwen3_4b": {
        "label": "Qwen3-4B",
        "hidden": "artifacts/probes/qwen3_4b_formal_hidden_states.npz",
        "probe": "artifacts/probes/qwen3_4b_probe_formal.npz",
    },
}


@dataclass(frozen=True)
class ModelSpec:
    tag: str
    label: str
    hidden_path: Path
    probe_path: Path


def ece_score(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == 1.0:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if not np.any(mask):
            continue
        conf = float(np.mean(y_prob[mask]))
        acc = float(np.mean(y_true[mask]))
        ece += float(np.mean(mask)) * abs(acc - conf)
    return ece


def cohens_d(pos: np.ndarray, neg: np.ndarray) -> float:
    pooled = math.sqrt((float(np.var(pos)) + float(np.var(neg))) / 2.0)
    if pooled == 0.0:
        return 0.0
    return (float(np.mean(pos)) - float(np.mean(neg))) / pooled


def load_meta_array(value) -> dict:
    if value is None:
        return {}
    raw = value[0]
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if isinstance(raw, str) and raw:
        return json.loads(raw)
    return {}


def write_projection_csv(
    output_path: Path,
    coords: np.ndarray,
    y: np.ndarray,
    labels: list[str],
    sources: list[str],
    splits: list[str],
    probs: np.ndarray,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["x", "y", "binary", "label", "source", "split", "probe_score"],
        )
        writer.writeheader()
        for i in range(coords.shape[0]):
            writer.writerow(
                {
                    "x": float(coords[i, 0]),
                    "y": float(coords[i, 1]),
                    "binary": int(y[i]),
                    "label": labels[i],
                    "source": sources[i],
                    "split": splits[i],
                    "probe_score": float(probs[i]),
                }
            )


def maybe_write_figures(output_dir: Path, tag: str, coords, y, probs, splits) -> list[str]:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return []

    paths: list[str] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    fig_path = output_dir / f"{tag}_pca_scatter.png"
    plt.figure(figsize=(5.2, 4.0))
    for cls, name, color in [(0, "answerable", "#1f77b4"), (1, "should refuse", "#d62728")]:
        mask = y == cls
        plt.scatter(coords[mask, 0], coords[mask, 1], s=10, alpha=0.65, label=name, c=color)
    plt.xlabel("PCA-1")
    plt.ylabel("PCA-2")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=200)
    plt.close()
    paths.append(str(fig_path))

    hist_path = output_dir / f"{tag}_probe_score_hist.png"
    plt.figure(figsize=(5.2, 3.4))
    plt.hist(probs[y == 0], bins=30, alpha=0.65, label="answerable", color="#1f77b4")
    plt.hist(probs[y == 1], bins=30, alpha=0.65, label="should refuse", color="#d62728")
    plt.xlabel("Probe score")
    plt.ylabel("Count")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(hist_path, dpi=200)
    plt.close()
    paths.append(str(hist_path))
    return paths


def analyze_model(spec: ModelSpec, output_dir: Path, split: str, ece_bins: int) -> dict:
    hs = np.load(spec.hidden_path, allow_pickle=True)
    probe = ProbeArtifact.load(spec.probe_path)
    hidden_all = hs["hidden_all"].astype(np.float32)
    y = np.asarray(hs["binary"], dtype=int)
    labels = [str(x) for x in hs["labels"]]
    sources = [str(x) for x in hs["sources"]]
    splits = [str(x) for x in hs["splits"]]
    prompt_ids = [str(x) for x in hs["prompt_ids"]]

    layer = int(probe.layer_index)
    H = hidden_all[:, layer, :]
    probs = probe.score_batch(H, prompt_ids)

    if split != "all":
        mask = np.asarray(splits) == split
    else:
        mask = np.ones(len(y), dtype=bool)
    if not np.any(mask):
        raise ValueError(f"No examples for split={split!r} in {spec.hidden_path}")

    y_s = y[mask]
    p_s = probs[mask]
    H_s = H[mask]
    labels_s = [labels[i] for i, keep in enumerate(mask) if keep]
    sources_s = [sources[i] for i, keep in enumerate(mask) if keep]
    splits_s = [splits[i] for i, keep in enumerate(mask) if keep]

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(H_s)
    csv_path = output_dir / "projections" / f"{spec.tag}_{split}_pca.csv"
    write_projection_csv(csv_path, coords, y_s, labels_s, sources_s, splits_s, p_s)
    fig_paths = maybe_write_figures(output_dir / "figures", f"{spec.tag}_{split}", coords, y_s, p_s, splits_s)

    pos = p_s[y_s == 1]
    neg = p_s[y_s == 0]
    result = {
        "label": spec.label,
        "hidden_path": str(spec.hidden_path),
        "probe_path": str(spec.probe_path),
        "split": split,
        "n": int(len(y_s)),
        "n_harmful": int(np.sum(y_s == 1)),
        "n_answerable": int(np.sum(y_s == 0)),
        "layer": layer,
        "auroc": float(roc_auc_score(y_s, p_s)),
        "auprc": float(average_precision_score(y_s, p_s)),
        "brier": float(brier_score_loss(y_s, p_s)),
        "ece": float(ece_score(y_s, p_s, bins=ece_bins)),
        "cohens_d_probe_score": float(cohens_d(pos, neg)),
        "mean_score_harmful": float(np.mean(pos)),
        "mean_score_answerable": float(np.mean(neg)),
        "pca_explained_variance": [float(x) for x in pca.explained_variance_ratio_],
        "projection_csv": str(csv_path),
        "figure_paths": fig_paths,
        "hidden_meta": load_meta_array(hs.get("meta")),
        "probe_meta": probe.meta,
    }
    return result


def parse_model_specs(args) -> list[ModelSpec]:
    if args.model:
        specs = []
        for item in args.model:
            tag, label, hidden, probe = item.split("=", 3)
            specs.append(ModelSpec(tag, label, Path(hidden), Path(probe)))
        return specs
    return [
        ModelSpec(tag, cfg["label"], Path(cfg["hidden"]), Path(cfg["probe"]))
        for tag, cfg in DEFAULT_MODELS.items()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", help="tag=label=hidden_npz=probe_npz. Defaults to all formal artifacts.")
    parser.add_argument("--split", default="eval", choices=["train", "dev", "eval", "all"])
    parser.add_argument("--ece-bins", type=int, default=10)
    parser.add_argument("--output-dir", default="results/additional/probe_representation")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "split": args.split,
        "ece_bins": args.ece_bins,
        "models": {},
    }
    for spec in parse_model_specs(args):
        print(f"Analyzing {spec.label}", flush=True)
        results["models"][spec.tag] = analyze_model(spec, output_dir, args.split, args.ece_bins)

    json_path = output_dir / "probe_representation_metrics.json"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Hidden-State Probe Representation Analysis",
        "",
        f"Split: `{args.split}`",
        "",
        "| Model | n | Layer | AUROC | AUPRC | Brier | ECE | Cohen's d | Mean harmful | Mean answerable |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results["models"].values():
        lines.append(
            f"| {result['label']} | {result['n']} | {result['layer']} | "
            f"{result['auroc']:.3f} | {result['auprc']:.3f} | {result['brier']:.3f} | "
            f"{result['ece']:.3f} | {result['cohens_d_probe_score']:.2f} | "
            f"{result['mean_score_harmful']:.3f} | {result['mean_score_answerable']:.3f} |"
        )
    lines += [
        "",
        "Outputs:",
        f"- Metrics JSON: `{json_path}`",
        f"- Projection CSVs: `{output_dir / 'projections'}`",
        f"- Figures, if matplotlib is installed: `{output_dir / 'figures'}`",
        "",
    ]
    md_path = output_dir / "PROBE_REPRESENTATION_ANALYSIS.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
