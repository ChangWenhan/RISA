#!/usr/bin/env python3
"""Plot training-only layer-selection curves for the probe observation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "reports/paper/layerwise_probe_validation/layer_selection.json"
DEFAULT_OUTPUT = (
    ROOT / "reports/paper/layerwise_probe_validation/layerwise_probe_selection.pdf"
)
DEFAULT_LATEX_OUTPUT = ROOT / "latex/figures/layerwise_probe_selection.pdf"

MODELS = (
    ("qwen25_3b", "Qwen2.5-3B", "#0072B2"),
    ("llama32_3b", "Llama-3.2-3B", "#D55E00"),
    ("qwen3_4b", "Qwen3-4B", "#009E73"),
)


def preferred_serif_font() -> str:
    installed = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Times New Roman", "Liberation Serif", "Nimbus Roman"):
        if name in installed:
            return name
    return "serif"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8,
            "font.family": "serif",
            "font.serif": [preferred_serif_font()],
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "lines.linewidth": 1.25,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def layer_ticks(terminal_layer: int) -> list[int]:
    ticks = np.linspace(1, terminal_layer, 4)
    return sorted({int(round(value)) for value in ticks} | {1, terminal_layer})


def build_figure(report: dict) -> plt.Figure:
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.15, 2.45),
        sharey=True,
        gridspec_kw={"wspace": 0.18},
    )

    for panel, (ax, (model_key, model_name, color)) in enumerate(zip(axes, MODELS)):
        model = report[model_key]
        rows = model["layers"]
        layers = np.asarray([row["layer"] for row in rows], dtype=int)
        means = np.asarray([row["mean_fold_auroc"] for row in rows], dtype=float)
        errors = np.asarray([row["fold_auroc_se"] for row in rows], dtype=float)
        selected_layer = int(model["selected_layer"])
        terminal_layer = int(model["terminal_layer"])
        selected_index = int(np.flatnonzero(layers == selected_layer)[0])
        terminal_index = int(np.flatnonzero(layers == terminal_layer)[0])

        ax.fill_between(
            layers,
            means - errors,
            means + errors,
            color=color,
            alpha=0.18,
            linewidth=0,
            zorder=1,
        )
        ax.plot(layers, means, color=color, zorder=2)
        ax.scatter(
            selected_layer,
            means[selected_index],
            marker="o",
            s=28,
            facecolor=color,
            edgecolor="white",
            linewidth=0.7,
            zorder=4,
        )
        ax.scatter(
            terminal_layer,
            means[terminal_index],
            marker="s",
            s=27,
            facecolor="white",
            edgecolor=color,
            linewidth=1.1,
            zorder=4,
        )

        ax.set_xlim(0.5, terminal_layer + 0.8)
        ax.set_ylim(0.83, 1.003)
        ax.set_xticks(layer_ticks(terminal_layer))
        ax.set_yticks([0.85, 0.90, 0.95, 1.00])
        ax.set_xlabel("Decoder layer")
        ax.set_title(model_name, pad=3)
        ax.grid(axis="y", color="#D0D0D0", linewidth=0.45, alpha=0.65)
        ax.set_axisbelow(True)
        ax.text(
            0.02,
            0.97,
            chr(ord("A") + panel),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            fontweight="bold",
        )
        ax.text(
            0.98,
            0.08,
            f"selected L{selected_layer}/{terminal_layer}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.8,
            color="#333333",
        )

    axes[0].set_ylabel("Training CV AUROC")
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="#555555",
            markeredgecolor="white",
            markeredgewidth=0.7,
            markersize=5.4,
            label="Training-selected layer",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="#555555",
            markeredgewidth=1.1,
            markersize=5.2,
            label="Terminal layer",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.035),
        ncol=2,
        frameon=False,
        columnspacing=1.6,
        handletextpad=0.45,
    )
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.21, top=0.80)
    return fig


def save_pdf(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="pdf", facecolor="white", edgecolor="none")
    print(f"saved {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--latex-output", type=Path, default=DEFAULT_LATEX_OUTPUT)
    args = parser.parse_args()

    report = json.loads(args.input.read_text(encoding="utf-8"))
    missing = [model for model, _, _ in MODELS if model not in report]
    if missing:
        raise KeyError(f"Layer-selection report is missing models: {missing}")

    setup_style()
    fig = build_figure(report)
    save_pdf(fig, args.output)
    if args.latex_output != args.output:
        save_pdf(fig, args.latex_output)
    plt.close(fig)


if __name__ == "__main__":
    main()
