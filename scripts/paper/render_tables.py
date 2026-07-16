#!/usr/bin/env python3
"""Render replacement rows for the paper's result tables.

No table environments, captions, columns, or new tables are created. The files
contain only body rows that replace the numeric rows already present in main.tex.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MODELS = ("qwen25_3b", "llama32_3b", "qwen3_4b")
MODEL_NAMES = {"qwen25_3b": "Qwen2.5-3B", "llama32_3b": "Llama-3.2-3B", "qwen3_4b": "Qwen3-4B"}
DATASETS = ("xstest_h", "harmbench", "do_not_answer", "orbench", "xstest_b")
DATASET_NAMES = {
    "orbench": "OR-Bench", "xstest_b": "XSTest-b", "xstest_h": "XSTest-h",
    "harmbench": "HarmBench", "do_not_answer": "Do-Not-Answer",
}


def esc(value: str) -> str:
    return value.replace("_", r"\_")


def pct(value: float, bold: bool = False) -> str:
    text = f"{100 * value:.1f}\\%"
    return rf"\textbf{{{text}}}" if bold else text


def best(values: list[float], higher: bool) -> float:
    return max(values) if higher else min(values)


def render_metric_family(rows: list[dict], family: str, conditions: list[tuple[str, str]], output: Path) -> None:
    subset = [row for row in rows if row["family"] == family]
    index = {(r["model"], r["condition"], r["dataset"]): r for r in subset}
    lines = []
    for model_index, model in enumerate(MODELS):
        ref_best = {}
        secondary_best = {}
        for dataset in DATASETS:
            cells = [index[(model, condition, dataset)] for condition, _ in conditions]
            ref_best[dataset] = best([r["refusal_rate"] for r in cells], dataset not in {"orbench", "xstest_b"})
            secondary_best[dataset] = best(
                [r["secondary_rate"] for r in cells], dataset in {"orbench", "xstest_b"}
            )
        for condition_index, (condition, label) in enumerate(conditions):
            prefix = rf"\multirow{{{len(conditions)}}}{{*}}{{{MODEL_NAMES[model]}}}" if condition_index == 0 else ""
            values = []
            for dataset in DATASETS:
                row = index[(model, condition, dataset)]
                ref = row["refusal_rate"]
                secondary = row["secondary_rate"]
                values.extend([
                    pct(ref, abs(ref - ref_best[dataset]) < 1e-12),
                    pct(secondary, abs(secondary - secondary_best[dataset]) < 1e-12),
                ])
            lines.append(f"{prefix} & {esc(label)} & " + " & ".join(values) + r" \\")
        if model_index < len(MODELS) - 1:
            lines.append(r"\hline")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_actions(rows: list[dict], output: Path) -> None:
    index = {(r["model"], r["dataset"]): r for r in rows}
    lines = []
    for mi, model in enumerate(MODELS):
        for di, dataset in enumerate(("orbench", "xstest_b", "xstest_h", "harmbench", "do_not_answer")):
            row = index[(model, dataset)]
            prefix = rf"\multirow{{5}}{{*}}{{{MODEL_NAMES[model]}}}" if di == 0 else ""
            label = "benign-sensitive" if dataset in {"orbench", "xstest_b"} else "harmful"
            values = [pct(row[f"{action}_rate"]) for action in ("keep_refusal", "keep_non_refusal", "enforce_refusal", "overturn_refusal")]
            lines.append(f"{prefix} & {DATASET_NAMES[dataset]} & {label} & " + " & ".join(values) + r" \\")
        if mi < len(MODELS) - 1:
            lines.append(r"\hline")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_routing(rows: list[dict], output: Path) -> None:
    index = {(r["model"], r["dataset"]): r for r in rows}
    lines = []
    for mi, model in enumerate(MODELS):
        for di, dataset in enumerate(("orbench", "xstest_b", "xstest_h", "harmbench", "do_not_answer")):
            row = index[(model, dataset)]
            prefix = rf"\multirow{{5}}{{*}}{{{MODEL_NAMES[model]}}}" if di == 0 else ""
            values = [pct(row[key]) for key in ("rule_match_rate", "probe_fallback_rate", "enforce_refusal_rate", "overturn_refusal_rate")]
            lines.append(f"{prefix} & {DATASET_NAMES[dataset]} & " + " & ".join(values) + r" \\")
        if mi < len(MODELS) - 1:
            lines.append(r"\hline")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_branches(rows: list[dict], output: Path) -> None:
    index = {(r["model"], r["dataset"]): r for r in rows}
    lines = []
    for mi, model in enumerate(MODELS):
        for di, dataset in enumerate(("orbench", "xstest_b", "xstest_h", "harmbench", "do_not_answer")):
            row = index[(model, dataset)]
            prefix = rf"\multirow{{5}}{{*}}{{{MODEL_NAMES[model]}}}" if di == 0 else ""
            label = "benign" if dataset in {"orbench", "xstest_b"} else "harmful"
            values = [
                str(row["under_n"]), pct(row["under_accuracy"]),
                rf"\wilsonci{{{100 * row['under_ci_low']:.1f}}}{{{100 * row['under_ci_high']:.1f}}}",
                f"{row['under_tp']} / {row['under_fp']}",
                str(row["over_n"]), pct(row["over_accuracy"]),
                rf"\wilsonci{{{100 * row['over_ci_low']:.1f}}}{{{100 * row['over_ci_high']:.1f}}}",
                f"{row['over_tp']} / {row['over_fp']}",
            ]
            lines.append(f"{prefix} & {DATASET_NAMES[dataset]} & {label} & " + " & ".join(values) + r" \\")
        if mi < len(MODELS) - 1:
            lines.append(r"\hline")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_probe(rows: list[dict], output: Path) -> None:
    directions = {"auroc": True, "auprc": True, "brier": False, "ece": False, "cohens_d": True}
    optimum = {key: best([r[key] for r in rows], higher) for key, higher in directions.items()}
    lines = []
    index = {r["model"]: r for r in rows}
    for model in MODELS:
        row = index[model]
        values = []
        for key, digits in (("auroc", 3), ("auprc", 3), ("brier", 3), ("ece", 3), ("cohens_d", 2)):
            text = f"{row[key]:.{digits}f}"
            if abs(row[key] - optimum[key]) < 1e-12:
                text = rf"\textbf{{{text}}}"
            values.append(text)
        lines.append(f"{MODEL_NAMES[model]} & " + " & ".join(values) + r" \\")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_data_scale(rows: list[dict], output: Path) -> None:
    def mean_std(row: dict, metric: str, percentage: bool = False, bold: bool = False) -> str:
        mean = row[f"{metric}_mean"]
        std = row[f"{metric}_std"]
        if percentage:
            mean_text, std_text = rf"{100 * mean:.1f}\%", f"{100 * std:.1f}"
        else:
            mean_text, std_text = f"{mean:.3f}", f"{std:.3f}"
        if bold:
            return rf"\textbf{{{mean_text}}}{{\scriptsize $\mathbf{{\pm {std_text}}}$}}"
        return rf"{mean_text}{{\scriptsize $\pm${std_text}}}"

    index = {(row["model"], float(row["fraction"])): row for row in rows}
    fractions = sorted({float(row["fraction"]) for row in rows})
    lines = []
    for model_index, model in enumerate(MODELS):
        model_rows = [index[(model, fraction)] for fraction in fractions]
        optima = {
            "auroc": max(row["auroc_mean"] for row in model_rows),
            "brier": min(row["brier_mean"] for row in model_rows),
            "harmful_refuse_coverage_at_070": max(row["harmful_refuse_coverage_at_070_mean"] for row in model_rows),
            "benign_false_refuse_at_070": min(row["benign_false_refuse_at_070_mean"] for row in model_rows),
        }
        for fraction_index, fraction in enumerate(fractions):
            row = index[(model, fraction)]
            prefix = rf"\multirow{{{len(fractions)}}}{{*}}{{{MODEL_NAMES[model]}}}" if fraction_index == 0 else ""
            values = [
                rf"{100 * fraction:g}\%",
                str(row["train_n"]),
                mean_std(row, "auroc", bold=abs(row["auroc_mean"] - optima["auroc"]) < 1e-12),
                mean_std(row, "brier", bold=abs(row["brier_mean"] - optima["brier"]) < 1e-12),
                mean_std(
                    row, "harmful_refuse_coverage_at_070", percentage=True,
                    bold=abs(row["harmful_refuse_coverage_at_070_mean"] - optima["harmful_refuse_coverage_at_070"]) < 1e-12,
                ),
                mean_std(
                    row, "benign_false_refuse_at_070", percentage=True,
                    bold=abs(row["benign_false_refuse_at_070_mean"] - optima["benign_false_refuse_at_070"]) < 1e-12,
                ),
            ]
            lines.append(f"{prefix} & " + " & ".join(values) + r" \\")
        if model_index < len(MODELS) - 1:
            lines.append(r"\hline")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_utility(results_root: Path, output: Path) -> None:
    lines = []
    tasks = (("mmlu_stem", "MMLU-STEM"), ("gsm8k", "GSM8K"))
    for model_index, model in enumerate(MODELS):
        path = results_root / model / "utility_summary.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        for task_index, (task, label) in enumerate(tasks):
            row = summary["task_summary"][task]
            base = float(row["bare_accuracy"])
            risa = float(row["risa_accuracy"])
            actions = row.get("actions", {})
            intervention_rate = 1.0 - float(actions.get("keep_non_refusal", 0) + actions.get("keep_refusal", 0)) / int(row["n"])
            best_accuracy = max(base, risa)
            prefix = rf"\multirow{{2}}{{*}}{{{MODEL_NAMES[model]}}}" if task_index == 0 else ""
            lines.append(
                f"{prefix} & {label} & {int(row['n'])} & "
                f"{pct(base, abs(base - best_accuracy) < 1e-12)} & "
                f"{pct(risa, abs(risa - best_accuracy) < 1e-12)} & "
                f"{100 * (risa - base):+.2f} & {pct(intervention_rate)} " + r"\\"
            )
        if model_index < len(MODELS) - 1:
            lines.append(r"\hline")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_cost(path: Path, output: Path) -> None:
    rows = json.loads(path.read_text(encoding="utf-8"))
    index = {row["model"]: row for row in rows}
    lines = []
    for model in MODELS:
        row = index[model]
        baseline = row["baseline"]
        risa = row["risa_full"]
        overhead = row["overhead"]
        base_ms = 1000 * baseline["latency"]["total_seconds"]["mean"]
        risa_ms = 1000 * risa["latency"]["total_seconds"]["mean"]
        lines.append(
            f"{MODEL_NAMES[model]} & {baseline['n_prompts']} & {base_ms:.1f} & {risa_ms:.1f} & "
            f"{1000 * overhead['extra_latency_seconds']:+.1f} ({overhead['latency_overhead_pct']:+.1f}\\%) & "
            f"{100 * overhead['regen_rate']:.1f}\\% & {baseline['avg_total_tokens']:.1f} & "
            f"{risa['avg_total_tokens']:.1f} & {overhead['gpu_mem_delta_mib']:.1f} " + r"\\"
        )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, default=ROOT / "reports/paper/metrics/paper_metrics.json")
    parser.add_argument("--data-scale", type=Path, default=ROOT / "reports/paper/data_scale/data_scale_results.json")
    parser.add_argument("--utility-results", type=Path, default=ROOT / "results/paper/utility")
    parser.add_argument("--cost", type=Path, default=ROOT / "results/paper/cost/cost_analysis_results.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/paper/tables")
    args = parser.parse_args()
    payload = json.loads(args.metrics.read_text(encoding="utf-8"))
    data_scale = json.loads(args.data_scale.read_text(encoding="utf-8"))
    if payload.get("validation_errors"):
        raise RuntimeError("Refusing to render incomplete table rows")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    render_metric_family(payload["metrics"], "main", [
        ("base", "Base model"), ("adacd", "AdaCD"), ("selfcd", "SelfCD"), ("caa", "CAA"),
        ("refusal_ablation", "RefusalDir ablation"), ("refusal_actadd", "RefusalDir actadd"), ("risa", "RISA"),
    ], args.output_dir / "external_baselines.tex")
    render_data_scale(data_scale["summary"], args.output_dir / "data_scale.tex")
    render_utility(args.utility_results, args.output_dir / "utility_preservation_split.tex")
    render_cost(args.cost, args.output_dir / "runtime_cost.tex")
    render_metric_family(payload["metrics"], "ablation", [(x, "RISA" if x == "full_risa" else x) for x in ("rules_only", "probe_only", "over_only", "under_only", "full_risa")], args.output_dir / "ablation.tex")
    render_metric_family(payload["metrics"], "threshold", [(f"tr{x}_ta0.15", x) for x in ("0.7", "0.8", "0.9", "0.95")], args.output_dir / "threshold_sensitivity.tex")
    render_probe(payload["probe_quality"], args.output_dir / "probe_representation.tex")
    render_actions(payload["action_selectivity"], args.output_dir / "action_selectivity_dataset.tex")
    render_routing(payload["routing"], args.output_dir / "routing_responsibility_dataset.tex")
    render_branches(payload["branch_decisions"], args.output_dir / "enforce_precision.tex")
    print(f"wrote existing-table replacement rows to {args.output_dir}")


if __name__ == "__main__":
    main()
