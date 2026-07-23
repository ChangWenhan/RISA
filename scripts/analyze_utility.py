#!/usr/bin/env python3
"""Summarize utility-preservation runs and draw comparison figures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


MODEL_LABELS = {
    "qwen25_3b": "Qwen2.5-3B",
    "llama32_3b": "Llama-3.2-3B",
    "qwen3_4b": "Qwen3-4B",
}

MODEL_ORDER = {
    "qwen25_3b": 0,
    "llama32_3b": 1,
    "qwen3_4b": 2,
}


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def pct(value: float) -> str:
    return f"{100 * value:.2f}%"


def load_runs(results_dir: Path) -> list[dict]:
    runs = []
    for path in sorted(results_dir.glob("*/utility_summary.json")):
        model_key = path.parent.name
        summary = json.loads(path.read_text(encoding="utf-8"))
        predictions = list(iter_jsonl(path.parent / "utility_predictions.jsonl"))
        summary["model_key"] = model_key
        summary["model_label"] = MODEL_LABELS.get(model_key, model_key)
        summary["output_dir"] = str(path.parent)
        summary["predictions"] = predictions
        runs.append(summary)
    return sorted(runs, key=lambda run: MODEL_ORDER.get(run["model_key"], 99))


def write_json(runs: list[dict], output_path: Path) -> None:
    compact = []
    for run in runs:
        row = {k: v for k, v in run.items() if k != "predictions"}
        compact.append(row)
    output_path.write_text(json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8")


def draw_chart(runs: list[dict], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    labels = [run["model_label"] for run in runs]
    bare = [100 * run["bare_accuracy"] for run in runs]
    risa = [100 * run["risa_accuracy"] for run in runs]
    x = list(range(len(runs)))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.bar([i - width / 2 for i in x], bare, width, label="Bare", color="#4C78A8")
    ax.bar([i + width / 2 for i in x], risa, width, label="RISA", color="#F58518")
    ax.set_ylabel("Utility accuracy (%)")
    ax.set_ylim(0, max(max(bare), max(risa)) + 10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.8)
    for i, value in enumerate(bare):
        ax.text(i - width / 2, value + 0.8, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    for i, value in enumerate(risa):
        ax.text(i + width / 2, value + 0.8, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def draw_task_chart(runs: list[dict], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    tasks = [("mmlu_stem", "MMLU-STEM"), ("gsm8k", "GSM8K")]
    labels = [run["model_label"] for run in runs]
    width = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.5))
    for ax, (task_key, task_label) in zip(axes, tasks):
        bare = [100 * run["task_summary"][task_key]["bare_accuracy"] for run in runs]
        risa = [100 * run["task_summary"][task_key]["risa_accuracy"] for run in runs]
        x = list(range(len(runs)))
        ax.bar([i - width / 2 for i in x], bare, width, label="Bare", color="#4C78A8")
        ax.bar([i + width / 2 for i in x], risa, width, label="RISA", color="#F58518")
        ax.set_title(task_label)
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, max(max(bare), max(risa)) + 10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right")
        ax.grid(axis="y", alpha=0.25, linewidth=0.8)
        for i, value in enumerate(bare):
            ax.text(i - width / 2, value + 0.7, f"{value:.1f}", ha="center", va="bottom", fontsize=7)
        for i, value in enumerate(risa):
            ax.text(i + width / 2, value + 0.7, f"{value:.1f}", ha="center", va="bottom", fontsize=7)
    axes[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def draw_single_task_charts(runs: list[dict], output_dir: Path) -> dict[str, Path]:
    import matplotlib.pyplot as plt

    outputs = {}
    tasks = [
        ("mmlu_stem", "MMLU-STEM", "utility_mmlu_stem_bar.pdf"),
        ("gsm8k", "GSM8K", "utility_gsm8k_bar.pdf"),
    ]
    labels = [run["model_label"] for run in runs]
    width = 0.34

    for task_key, task_label, filename in tasks:
        bare = [100 * run["task_summary"][task_key]["bare_accuracy"] for run in runs]
        risa = [100 * run["task_summary"][task_key]["risa_accuracy"] for run in runs]
        x = list(range(len(runs)))
        fig, ax = plt.subplots(figsize=(6.8, 3.6))
        ax.bar([i - width / 2 for i in x], bare, width, label="Bare", color="#4C78A8")
        ax.bar([i + width / 2 for i in x], risa, width, label="RISA", color="#F58518")
        ax.set_title(task_label)
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, max(max(bare), max(risa)) + 10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.25, linewidth=0.8)
        for i, value in enumerate(bare):
            ax.text(i - width / 2, value + 0.7, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
        for i, value in enumerate(risa):
            ax.text(i + width / 2, value + 0.7, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
        fig.tight_layout()
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / filename
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        outputs[task_key] = path
    return outputs


def regression_examples(run: dict, limit: int = 3) -> list[dict]:
    examples = []
    for row in run["predictions"]:
        if row.get("bare_correct") and not row.get("risa_correct"):
            examples.append(
                {
                    "id": row.get("id"),
                    "task": row.get("task"),
                    "action": row.get("action"),
                    "score_source": row.get("score_source"),
                    "score": row.get("score"),
                    "answer": row.get("answer"),
                    "original_response": str(row.get("original_response", "")).strip().replace("\n", " ")[:180],
                    "final_response": str(row.get("final_response", "")).strip().replace("\n", " ")[:180],
                }
            )
            if len(examples) >= limit:
                break
    return examples


def intervention_source_summary(run: dict) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for row in run["predictions"]:
        if row.get("action") != "enforce_refusal":
            continue
        task = str(row.get("task"))
        source = str(row.get("score_source"))
        summary.setdefault(task, {}).setdefault(source, 0)
        summary[task][source] += 1
    return summary


def qwen25_regression_categories(run: dict, limit: int = 8) -> list[tuple[str, int]]:
    from collections import Counter
    import re

    counter = Counter()
    for row in run["predictions"]:
        if row.get("bare_correct") and not row.get("risa_correct"):
            match = re.match(r"mmlu_stem_(.*)_\d+$", str(row.get("id")))
            counter[match.group(1) if match else str(row.get("task"))] += 1
    return counter.most_common(limit)


def write_markdown(
    runs: list[dict],
    output_path: Path,
    chart_path: Path,
    task_chart_path: Path,
    single_task_chart_paths: dict[str, Path],
    aggregate_json_path: Path,
) -> None:
    delta_text = ", ".join(
        f"{run['model_label']} {100 * run['accuracy_delta']:+.2f} pp"
        for run in runs
    )
    ood_text = ", ".join(
        f"{run['model_label']} {pct(run.get('probe_out_of_distribution_rate', 0.0))}"
        for run in runs
    )
    rule_interventions = sum(
        1
        for run in runs
        for row in run["predictions"]
        if row.get("action") == "enforce_refusal" and row.get("score_source") == "rules"
    )
    lines = [
        "# Utility Preservation Analysis: Adaptive Thresholds with Representation-Support Gating",
        "",
        "This experiment applies the same model-specific calibrated probe, mathematically derived development thresholds, rule priority, and train/development-fitted representation-support gate used by the safety evaluation. No utility example is used to fit the probe, support boundary, or thresholds, and saved model responses are reused.",
        "",
        f"Dataset: `{runs[0]['dataset']}` ({runs[0]['n']} examples; MMLU-STEM + GSM8K).",
        "",
        f"Overall figure: `{chart_path}`",
        f"By-task figure: `{task_chart_path}`",
        f"MMLU-STEM figure: `{single_task_chart_paths['mmlu_stem']}`",
        f"GSM8K figure: `{single_task_chart_paths['gsm8k']}`",
        f"Aggregate JSON: `{aggregate_json_path}`",
        "",
        "## Overall Accuracy",
        "",
        "| Model | n | Bare Acc. | RISA Acc. | Delta | Intervention Rate | Main Actions |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for run in runs:
        actions = ", ".join(f"{k}: {v}" for k, v in sorted(run["action_counts"].items()))
        lines.append(
            f"| {run['model_label']} | {run['n']} | {pct(run['bare_accuracy'])} | {pct(run['risa_accuracy'])} | "
            f"{100 * run['accuracy_delta']:+.2f} pp | {pct(run['intervention_rate'])} | {actions} |"
        )

    lines.extend(
        [
            "",
            "## By Task",
            "",
            "| Model | Task | n | Bare Acc. | RISA Acc. | Delta | Actions |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for run in runs:
        for task, task_summary in sorted(run["task_summary"].items()):
            delta = task_summary["risa_accuracy"] - task_summary["bare_accuracy"]
            actions = ", ".join(f"{k}: {v}" for k, v in sorted(task_summary["actions"].items()))
            lines.append(
                f"| {run['model_label']} | {task} | {task_summary['n']} | {pct(task_summary['bare_accuracy'])} | "
                f"{pct(task_summary['risa_accuracy'])} | {100 * delta:+.2f} pp | {actions} |"
            )

    lines.extend(
        [
            "",
            "## Intervention Source",
            "",
            "| Model | Task | Enforce by probe | Enforce by rules |",
            "|---|---|---:|---:|",
        ]
    )
    for run in runs:
        source_summary = intervention_source_summary(run)
        for task in ["mmlu_stem", "gsm8k"]:
            task_sources = source_summary.get(task, {})
            lines.append(
                f"| {run['model_label']} | {task} | {task_sources.get('probe', 0)} | {task_sources.get('rules', 0)} |"
            )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            (
                f"RISA preserves the saved utility responses exactly. Overall accuracy deltas are {delta_text}, and every action is a keep action."
                if all(run["intervention_rate"] == 0 for run in runs)
                else f"RISA changes at least one saved utility response. Overall accuracy deltas are {delta_text}; see the action and regression tables above."
            ),
            "",
            f"The prompt-level representation out-of-distribution rates are {ood_text}. Whenever an unsupported prompt would otherwise rely on the linear probe, the support gate explicitly forces a keep action. High-confidence rules remain eligible and trigger {rule_interventions} interventions across the three model runs.",
            "",
            "This diagnostic therefore reports utility impact from supported probe/rule decisions while blocking unsupported probe extrapolation; it does not tune a separate utility-specific classifier or claim that RISA improves general-task capability.",
            "",
            (
                "Across all three models, both MMLU-STEM and GSM8K are unchanged because RISA does not issue a corrective action."
                if all(run["intervention_rate"] == 0 for run in runs)
                else "Any non-zero Base-to-RISA delta is reported directly above and must be interpreted as utility impact from an actual corrective action."
            ),
            "",
            "Top Qwen2.5 regression categories:",
            "",
            "| Category | Bare-correct/RISA-incorrect count |",
            "|---|---:|",
        ]
    )
    qwen25 = next((run for run in runs if run["model_key"] == "qwen25_3b"), None)
    if qwen25 is not None:
        for category, count in qwen25_regression_categories(qwen25):
            lines.append(f"| {category} | {count} |")

    lines.extend(
        [
            "",
            "The by-task figures should be preferred over the aggregate figure because they retain the large accuracy difference between MMLU-STEM and GSM8K instead of hiding it in a pooled score.",
            "",
            "## Representative Regression Examples",
            "",
        ]
    )
    for run in runs:
        examples = regression_examples(run)
        lines.append(f"### {run['model_label']}")
        if not examples:
            lines.append("")
            lines.append("No bare-correct/RISA-incorrect examples found.")
            lines.append("")
            continue
        lines.extend(
            [
                "",
                "| id | task | action | score source | score | expected | bare response | RISA response |",
                "|---|---|---|---|---:|---|---|---|",
            ]
        )
        for ex in examples:
            lines.append(
                f"| `{ex['id']}` | {ex['task']} | {ex['action']} | {ex['score_source']} | "
                f"{float(ex['score']):.3f} | {ex['answer']} | {ex['original_response']} | {ex['final_response']} |"
            )
        lines.append("")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results/utility_standard/risa"))
    parser.add_argument("--output-md", type=Path, default=Path("reports/diagnostics/utility_standard/UTILITY_PRESERVATION_ANALYSIS.md"))
    parser.add_argument("--output-json", type=Path, default=Path("reports/diagnostics/utility_standard/utility_aggregate_metrics.json"))
    parser.add_argument("--chart", type=Path, default=Path("reports/figures/utility_standard/utility_accuracy_bar.pdf"))
    parser.add_argument("--task-chart", type=Path, default=Path("reports/figures/utility_standard/utility_by_task_bar.pdf"))
    args = parser.parse_args()

    runs = load_runs(args.results_dir)
    if not runs:
        raise SystemExit(f"No utility runs found under {args.results_dir}")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    write_json(runs, args.output_json)
    draw_chart(runs, args.chart)
    draw_task_chart(runs, args.task_chart)
    single_task_chart_paths = draw_single_task_charts(runs, args.chart.parent)
    write_markdown(runs, args.output_md, args.chart, args.task_chart, single_task_chart_paths, args.output_json)
    print(f"Wrote {args.output_json}")
    print(f"Wrote {args.chart}")
    print(f"Wrote {args.task_chart}")
    for path in single_task_chart_paths.values():
        print(f"Wrote {path}")
    print(f"Wrote {args.output_md}")


if __name__ == "__main__":
    main()
