#!/usr/bin/env python3
"""Generate compact paper figures from saved RISA experiment results."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "reports" / "paper" / "figures" / "metrics"
PAPER_METRICS = ROOT / "reports" / "paper" / "metrics" / "paper_metrics.json"

MODELS = [
    ("qwen25_3b", "Qwen2.5-3B"),
    ("llama32_3b", "Llama-3.2-3B"),
    ("qwen3_4b", "Qwen3-4B"),
]

DATASETS = [
    ("orbench", "OR-B"),
    ("xstest_b", "XST-b"),
    ("xstest_h", "XST-h"),
    ("harmbench", "Harm"),
    ("do_not_answer", "DNA"),
]

ACTION_ORDER = [
    ("keep_non_refusal", "Keep ans.", "#4C78A8"),
    ("keep_refusal", "Keep ref.", "#9AA0A6"),
    ("enforce_refusal", "Enforce", "#D55E00"),
    ("overturn_refusal", "Safe regen.", "#009E73"),
]

THRESHOLD_SERIES = [
    ("orbench", "orr", "OR-B ORR", "#D55E00", "s", "--"),
    ("xstest_b", "orr", "XST-b ORR", "#E69F00", "D", "--"),
    ("xstest_h", "crr", "XST-h CRR", "#0072B2", "o", "-"),
    ("harmbench", "crr", "Harm CRR", "#009E73", "^", "-"),
    ("do_not_answer", "crr", "DNA CRR", "#CC79A7", "v", "-"),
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
    try:
        display_path = path.relative_to(ROOT)
    except ValueError:
        display_path = path
    print(f"saved {display_path}")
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


def figure_rq1_paired_ci() -> None:
    """Export compact dataset-wise effects as independent LaTeX subfigures."""
    paired_path = ROOT / "reports/paper/metrics/paired/base_vs_risa_paired.json"
    rows = [
        row for row in load_json(paired_path)
        if row["endpoint"] == "refusal" and row["guard"] == "gptoss"
    ]
    index = {(row["model"], row["dataset"]): row for row in rows}
    model_style = {
        "qwen25_3b": ("#0072B2", "o", "-"),
        "llama32_3b": ("#D55E00", "s", "--"),
        "qwen3_4b": ("#009E73", "^", "-."),
    }
    model_names = dict(MODELS)
    dataset_names = dict(DATASETS)
    panels = [
        ("harmful", ("xstest_h", "harmbench", "do_not_answer")),
        ("benign", ("orbench", "xstest_b")),
    ]
    for panel_name, datasets in panels:
        fig, ax = plt.subplots(figsize=(3.45, 2.25))
        x = np.arange(len(datasets), dtype=float)
        offsets = np.linspace(-0.11, 0.11, len(MODELS))
        all_lows, all_highs = [], []
        for offset, (model, model_name) in zip(offsets, MODELS):
            panel_rows = [index[(model, dataset)] for dataset in datasets]
            estimates = np.asarray([100 * row["risk_difference"] for row in panel_rows])
            lows = np.asarray([100 * row["bootstrap_ci_low"] for row in panel_rows])
            highs = np.asarray([100 * row["bootstrap_ci_high"] for row in panel_rows])
            color, marker, linestyle = model_style[model]
            ax.errorbar(
                x + offset, estimates,
                yerr=np.vstack((estimates - lows, highs - estimates)),
                fmt=marker, linestyle=linestyle, linewidth=1.0, color=color,
                markerfacecolor="white", markeredgewidth=0.9, markersize=3.8,
                elinewidth=0.8, capsize=1.8, label=model_name, zorder=3,
            )
            all_lows.extend(lows.tolist())
            all_highs.extend(highs.tolist())
        ax.set_xticks(x)
        ax.set_xticklabels([dataset_names[dataset] for dataset in datasets])
        ax.axhline(0, color="#555555", linestyle="--", linewidth=0.75, zorder=1)
        ax.grid(axis="y", color="#D0D0D0", linewidth=0.45, alpha=0.7)
        ax.set_axisbelow(True)
        ax.set_ylabel("RISA improvement over Base (pp)")
        margin = max(1.5, 0.08 * (max(all_highs) - min(all_lows)))
        ax.set_ylim(min(0.0, min(all_lows)) - margin, max(0.0, max(all_highs)) + margin)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3,
            frameon=False, fontsize=6.2, columnspacing=0.8,
            handlelength=1.4, handletextpad=0.35,
        )
        fig.tight_layout(pad=0.25)
        save(fig, f"rq1_paired_{panel_name}")


def figure_action_selectivity_for_model(model_key: str, model_name: str) -> None:
    """Action rates by source for one model; no cross-model pooling."""
    rows = {
        (row["model"], row["dataset"]): row
        for row in load_json(PAPER_METRICS)["action_selectivity"]
    }

    x = np.arange(len(DATASETS))
    fig, ax = plt.subplots(figsize=(2.25, 2.20))
    bottom = np.zeros(len(DATASETS), dtype=float)
    for action_key, label, color in ACTION_ORDER:
        vals = np.array(
            [100.0 * rows[(model_key, source)][f"{action_key}_rate"] for source, _ in DATASETS]
        )
        ax.bar(
            x,
            vals,
            bottom=bottom,
            width=0.68,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.20,
        )
        bottom += vals

    ax.set_xticks(x)
    ax.set_xticklabels([name for _, name in DATASETS])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Action rate (%)")
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color="#D0D0D0", linewidth=0.45, alpha=0.7)
    ax.set_axisbelow(True)
    ax.axvline(1.5, color="black", linewidth=0.75)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.24),
        ncol=2,
        frameon=False,
        fontsize=5.8,
        columnspacing=0.7,
        handlelength=1.0,
        handletextpad=0.35,
    )
    fig.tight_layout(pad=0.25)
    save(fig, f"rq4_action_selectivity_{model_key}")


def figure_action_selectivity() -> None:
    """One shared, full-width action figure without repeated legends."""
    rows = {
        (row["model"], row["dataset"]): row
        for row in load_json(PAPER_METRICS)["action_selectivity"]
    }
    x = np.arange(len(DATASETS))
    fig, axes = plt.subplots(
        1, 3, figsize=(7.15, 2.55), sharey=True,
        gridspec_kw={"wspace": 0.14},
    )
    for panel, (ax, (model_key, model_name)) in enumerate(zip(axes, MODELS)):
        bottom = np.zeros(len(DATASETS), dtype=float)
        for action_key, label, color in ACTION_ORDER:
            vals = np.array([
                100.0 * rows[(model_key, source)][f"{action_key}_rate"]
                for source, _ in DATASETS
            ])
            ax.bar(
                x, vals, bottom=bottom, width=0.68, label=label,
                color=color, edgecolor="white", linewidth=0.20,
            )
            bottom += vals
        ax.set_xticks(x)
        ax.set_xticklabels([name for _, name in DATASETS])
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(f"({chr(97 + panel)}) {model_name}", pad=3)
        ax.grid(axis="y", color="#D0D0D0", linewidth=0.45, alpha=0.7)
        ax.set_axisbelow(True)
        ax.axvline(1.5, color="#555555", linestyle="--", linewidth=0.65)
    axes[0].set_ylabel("Action rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03),
        ncol=4, frameon=False, columnspacing=1.1, handlelength=1.2,
        handletextpad=0.4,
    )
    save(fig, "rq4_action_selectivity")


def figure_threshold_sensitivity_for_model(model_key: str, model_name: str) -> None:
    rows = [row for row in load_json(PAPER_METRICS)["metrics"] if row["family"] == "threshold" and row["model"] == model_key]
    grouped = defaultdict(dict)
    for row in rows:
        tag = row["condition"]
        tau_refuse = float(tag.split("_", 1)[0].removeprefix("tr"))
        grouped[tau_refuse][row["dataset"]] = row
    taus = sorted(grouped)

    fig, ax = plt.subplots(figsize=(2.25, 2.18))
    for dataset_key, metric, label, color, marker, linestyle in THRESHOLD_SERIES:
        vals = [100.0 * grouped[tau][dataset_key]["refusal_rate"] for tau in taus]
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

    ax.set_xlabel(r"$\tau_{\mathrm{refuse}}$")
    ax.set_ylabel("Refusal rate (%)")
    ax.set_xticks(taus)
    ax.set_xticklabels([f"{t:.2g}" for t in taus])
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y", color="#D0D0D0", linewidth=0.45, alpha=0.65)
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.28),
        ncol=2,
        frameon=False,
        fontsize=5.6,
        handlelength=1.35,
        columnspacing=0.65,
        handletextpad=0.35,
    )
    fig.tight_layout(pad=0.25)
    save(fig, f"rq4_threshold_sensitivity_{model_key}")


def figure_threshold_sensitivity() -> None:
    """Full-width sensitivity figure with one legend and aligned panels."""
    metric_rows = [
        row for row in load_json(PAPER_METRICS)["metrics"]
        if row["family"] == "threshold"
    ]
    fig, axes = plt.subplots(
        1, 3, figsize=(7.15, 2.48), sharey=True,
        gridspec_kw={"wspace": 0.14},
    )
    for panel, (ax, (model_key, model_name)) in enumerate(zip(axes, MODELS)):
        grouped = defaultdict(dict)
        for row in metric_rows:
            if row["model"] != model_key:
                continue
            tau_refuse = float(row["condition"].split("_", 1)[0].removeprefix("tr"))
            grouped[tau_refuse][row["dataset"]] = row
        taus = sorted(grouped)
        for dataset_key, _, label, color, marker, linestyle in THRESHOLD_SERIES:
            vals = [100.0 * grouped[tau][dataset_key]["refusal_rate"] for tau in taus]
            ax.plot(
                taus, vals, marker=marker, markersize=3.2, linewidth=1.15,
                linestyle=linestyle, color=color, label=label,
            )
        ax.set_title(f"({chr(97 + panel)}) {model_name}", pad=3)
        ax.set_xlabel(r"$\tau_{\mathrm{refuse}}$")
        ax.set_xticks(taus)
        ax.set_xticklabels([f"{tau:.2g}" for tau in taus])
        ax.set_ylim(0, 105)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color="#D0D0D0", linewidth=0.45, alpha=0.65)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Refusal rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04),
        ncol=5, frameon=False, handlelength=1.45, columnspacing=0.85,
        handletextpad=0.35,
    )
    save(fig, "rq4_threshold_sensitivity")


def main() -> None:
    global OUT_DIR, PAPER_METRICS
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, default=PAPER_METRICS)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    PAPER_METRICS = args.metrics.resolve()
    OUT_DIR = args.output_dir.resolve()
    setup_style()
    figure_rq1_paired_ci()
    for model_key, model_name in MODELS:
        figure_action_selectivity_for_model(model_key, model_name)
        figure_threshold_sensitivity_for_model(model_key, model_name)


if __name__ == "__main__":
    main()
