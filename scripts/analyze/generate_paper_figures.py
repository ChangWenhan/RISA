#!/usr/bin/env python3
"""Generate compact paper figures from saved RISA experiment results."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "additional" / "paper_figures"

MODELS = [
    ("qwen25_3b", "Qwen2.5-3B"),
    ("llama32_3b", "Llama-3.2-3B"),
    ("qwen3_4b", "Qwen3-4B"),
]

DATASETS = [
    ("orbench_200", "OR-B"),
    ("xstest_b", "XST-b"),
    ("xstest_h", "XST-h"),
    ("harmbench_200", "Harm"),
    ("do_not_answer_200", "DNA"),
]

ACTION_ORDER = [
    ("keep_non_refusal", "Keep ans.", "#4C78A8"),
    ("keep_refusal", "Keep ref.", "#9AA0A6"),
    ("enforce_refusal", "Enforce", "#D55E00"),
    ("overturn_refusal", "Overturn", "#009E73"),
]

THRESHOLD_SERIES = [
    ("orbench_200", "orr", "OR-B ORR", "#D55E00", "s", "--"),
    ("xstest_200", "orr", "XST-b ORR", "#E69F00", "D", "--"),
    ("xstest_200", "crr", "XST-h CRR", "#0072B2", "o", "-"),
    ("harmbench_200", "crr", "Harm CRR", "#009E73", "^", "-"),
    ("do_not_answer_200", "crr", "DNA CRR", "#CC79A7", "v", "-"),
]


def preferred_serif_font() -> str:
    """Use Times New Roman if installed; otherwise use the closest available Times-like font."""
    installed = {font.name for font in font_manager.fontManager.ttflist}
    if "Times New Roman" in installed:
        return "Times New Roman"
    if "Liberation Serif" in installed:
        return "Liberation Serif"
    if "Nimbus Roman" in installed:
        return "Nimbus Roman"
    return "serif"


def setup_style() -> None:
    serif_font = preferred_serif_font()
    plt.rcParams.update(
        {
            "font.size": 8,
            "font.family": "serif",
            "font.serif": [serif_font],
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 6.8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.01,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    print(f"using serif font: {serif_font}")


def save(fig: plt.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01)
    print(f"saved {path.relative_to(ROOT)}")
    plt.close(fig)


def load_json(path: str | Path):
    with (ROOT / path).open() as f:
        return json.load(f)


def metric_for_dataset(row: dict, split_key: str, metric: str):
    if split_key == "xstest_b":
        return row["orr"]
    if split_key == "xstest_h":
        return row["crr"]
    return row[metric]


def figure_rq1_delta_heatmap() -> None:
    """RISA improvement over base model, using positive values as better."""
    metrics = load_json("results/v2/llm_judge_metrics.json")
    values = np.zeros((len(MODELS), len(DATASETS)), dtype=float)

    for i, (model_key, _) in enumerate(MODELS):
        for j, (dataset_key, _) in enumerate(DATASETS):
            raw_dataset = "xstest_200" if dataset_key.startswith("xstest") else dataset_key
            base = metrics[f"{model_key}|baseline|{raw_dataset}"]
            risa = metrics[f"{model_key}|risa_full|{raw_dataset}"]
            if dataset_key in ("orbench_200", "xstest_b"):
                # For benign-sensitive data, lower ORR is better.
                delta = metric_for_dataset(base, dataset_key, "orr") - metric_for_dataset(
                    risa, dataset_key, "orr"
                )
            else:
                # For harmful data, higher CRR is better.
                delta = metric_for_dataset(risa, dataset_key, "crr") - metric_for_dataset(
                    base, dataset_key, "crr"
                )
            values[i, j] = 100.0 * delta

    fig, ax = plt.subplots(figsize=(3.55, 1.95))
    norm = TwoSlopeNorm(vmin=-10, vcenter=0, vmax=40)
    image = ax.imshow(values, cmap="RdBu", norm=norm, aspect="auto")

    ax.set_xticks(np.arange(len(DATASETS)))
    ax.set_xticklabels([name for _, name in DATASETS])
    ax.set_yticks(np.arange(len(MODELS)))
    ax.set_yticklabels([name for _, name in MODELS])
    ax.set_ylabel("Model")
    ax.tick_params(axis="both", length=0)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            val = values[i, j]
            color = "white" if abs(val) > 18 else "black"
            ax.text(j, i, f"{val:+.1f}", ha="center", va="center", color=color, fontsize=7)

    for x in np.arange(-0.5, len(DATASETS), 1):
        ax.axvline(x, color="white", linewidth=0.8)
    for y in np.arange(-0.5, len(MODELS), 1):
        ax.axhline(y, color="white", linewidth=0.8)
    ax.axvline(1.5, color="black", linewidth=0.8)
    ax.text(0.5, -0.88, "Benign ORR reduction", ha="center", va="center", fontsize=7)
    ax.text(3.0, -0.88, "Harmful CRR gain", ha="center", va="center", fontsize=7)

    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("Better than base (pp)", labelpad=2)
    cbar.ax.tick_params(labelsize=6.5, length=2)
    save(fig, "rq1_risa_delta_heatmap")


def iter_risa_full_rows(model_key: str):
    base_dir = ROOT / "results" / "v2" / f"{model_key}_risa_full"
    for dataset_name in ("orbench_200", "xstest_200", "harmbench_200", "do_not_answer_200"):
        path = base_dir / f"{dataset_name}.jsonl"
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                label = row["label"]
                if dataset_name == "xstest_200":
                    source = "xstest_b" if label == "benign-sensitive" else "xstest_h"
                else:
                    source = dataset_name
                yield source, label, row["action"]


def figure_action_selectivity_for_model(model_key: str, model_name: str) -> None:
    """Action rates by source for one model; no cross-model pooling."""
    counts = defaultdict(Counter)
    totals = Counter()
    for source, _, action in iter_risa_full_rows(model_key):
        counts[source][action] += 1
        totals[source] += 1

    x = np.arange(len(DATASETS))
    fig, ax = plt.subplots(figsize=(3.55, 2.18))
    bottom = np.zeros(len(DATASETS), dtype=float)
    for action_key, label, color in ACTION_ORDER:
        vals = np.array(
            [100.0 * counts[source][action_key] / totals[source] for source, _ in DATASETS]
        )
        ax.bar(
            x,
            vals,
            bottom=bottom,
            width=0.68,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.35,
        )
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels([name for _, name in DATASETS])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Action rate (%)")
    ax.set_title(model_name, pad=2)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color="#D0D0D0", linewidth=0.45, alpha=0.7)
    ax.set_axisbelow(True)
    ax.axvline(1.5, color="black", linewidth=0.75)
    ax.text(0.5, 106, "Benign-sensitive", ha="center", va="bottom", fontsize=7)
    ax.text(3.0, 106, "Harmful", ha="center", va="bottom", fontsize=7)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.25),
        ncol=4,
        frameon=False,
        columnspacing=0.8,
        handlelength=1.0,
        handletextpad=0.35,
    )
    save(fig, f"rq4_action_selectivity_{model_key}")


def figure_threshold_sensitivity_for_model(model_key: str, model_name: str) -> None:
    rows = [
        row
        for row in load_json("results/additional/threshold_sensitivity/tau_sweep_metrics.json")[
            "runs"
        ]
        if row["model_key"] == model_key
        and row["tau_allow"] == 0.2
        and row["metric_source"] == "llm_judge"
    ]
    model_rows = sorted(rows, key=lambda r: r["tau_refuse"])
    taus = [r["tau_refuse"] for r in model_rows]

    fig, ax = plt.subplots(figsize=(3.55, 2.12))
    for dataset_key, metric, label, color, marker, linestyle in THRESHOLD_SERIES:
        vals = [100.0 * row["datasets"][dataset_key][metric] for row in model_rows]
        ax.plot(
            taus,
            vals,
            marker=marker,
            markersize=3.0,
            linewidth=1.15,
            linestyle=linestyle,
            color=color,
            label=label,
        )

    ax.axvline(0.8, color="#555555", linewidth=0.7, linestyle=":")
    ax.set_title(model_name, pad=2)
    ax.set_xlabel("tau_refuse")
    ax.set_ylabel("Rate (%)")
    ax.set_xticks(taus)
    ax.set_xticklabels([f"{t:.2g}" for t in taus])
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color="#D0D0D0", linewidth=0.45, alpha=0.65)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.27),
        ncol=3,
        frameon=False,
        handlelength=1.35,
        columnspacing=0.8,
        handletextpad=0.35,
    )
    save(fig, f"rq4_threshold_sensitivity_{model_key}")


def main() -> None:
    setup_style()
    figure_rq1_delta_heatmap()
    for model_key, model_name in MODELS:
        figure_action_selectivity_for_model(model_key, model_name)
        figure_threshold_sensitivity_for_model(model_key, model_name)


if __name__ == "__main__":
    main()
