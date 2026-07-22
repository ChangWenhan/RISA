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
    text = f"{100 * value:.2f}\\%"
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
            values = [pct(row[key]) for key in (
                "rule_match_rate", "probe_fallback_rate", "support_abstain_rate",
                "enforce_refusal_rate", "overturn_refusal_rate",
            )]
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
                rf"\wilsonci{{{100 * row['under_ci_low']:.2f}}}{{{100 * row['under_ci_high']:.2f}}}",
                f"{row['under_tp']} / {row['under_fp']}",
                str(row["over_n"]), pct(row["over_accuracy"]),
                rf"\wilsonci{{{100 * row['over_ci_low']:.2f}}}{{{100 * row['over_ci_high']:.2f}}}",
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
        for key in ("auroc", "auprc", "brier", "ece", "cohens_d"):
            text = f"{row[key]:.2f}"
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
            mean_text = rf"{100 * mean:.2f}\%"
            std_text = f"{100 * std:.2f}"
        else:
            mean_text, std_text = f"{mean:.2f}", f"{std:.2f}"
        if bold:
            return rf"\textbf{{{mean_text}}} $\mathbf{{\pm {std_text}}}$"
        return rf"{mean_text} $\pm {std_text}$"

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
                rf"{100 * fraction:.2f}\%",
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


def render_layerwise_validation(metric_rows: list[dict], path: Path, output: Path) -> None:
    """Render terminal and selected probe layers in the main-table layout."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    terminal = {
        (row["model"], row["dataset"]): row
        for row in metric_rows
        if row["family"] == "main" and row["condition"] == "risa"
    }
    selected = payload["candidate_cells"]
    selection = payload["layer_selection"]
    lines = []
    order = ("xstest_h", "harmbench", "do_not_answer", "orbench", "xstest_b")
    for model_index, model in enumerate(MODELS):
        layer_rows = (
            (
                f"{int(selection[model]['terminal_layer'])} (terminal)",
                {dataset: terminal[(model, dataset)] for dataset in order},
            ),
            (
                f"{int(selection[model]['selected_layer'])} (selected)",
                {dataset: selected[f"{model}/{dataset}"] for dataset in order},
            ),
        )
        refusal_best = {
            dataset: best(
                [rows[dataset]["refusal_rate"] for _, rows in layer_rows],
                dataset not in {"orbench", "xstest_b"},
            )
            for dataset in order
        }
        secondary_best = {
            dataset: best(
                [rows[dataset]["secondary_rate"] for _, rows in layer_rows],
                dataset in {"orbench", "xstest_b"},
            )
            for dataset in order
        }
        for row_index, (layer_label, rows) in enumerate(layer_rows):
            prefix = rf"\multirow{{2}}{{*}}{{{MODEL_NAMES[model]}}}" if row_index == 0 else ""
            values = []
            for dataset in order:
                row = rows[dataset]
                values.extend((
                    pct(row["refusal_rate"], abs(row["refusal_rate"] - refusal_best[dataset]) < 1e-12),
                    pct(row["secondary_rate"], abs(row["secondary_rate"] - secondary_best[dataset]) < 1e-12),
                ))
            lines.append(f"{prefix} & {layer_label} & " + " & ".join(values) + r" \\")
        if model_index < len(MODELS) - 1:
            lines.append(r"\hline")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_utility(original_results: Path, output: Path) -> None:
    """Render the utility values frozen in the original finalized manuscript."""
    payload = json.loads(original_results.read_text(encoding="utf-8"))

    def original_pct(value: float, bold: bool = False) -> str:
        text = f"{100 * value:.2f}\\%"
        return rf"\textbf{{{text}}}" if bold else text

    lines = []
    tasks = (("mmlu_stem", "MMLU-STEM"), ("gsm8k", "GSM8K"))
    for model_index, model in enumerate(MODELS):
        for task_index, (task, label) in enumerate(tasks):
            row = payload[model][task]
            base = float(row["base_accuracy"])
            risa = float(row["risa_accuracy"])
            intervention_rate = float(row["intervention_rate"])
            best_accuracy = max(base, risa)
            prefix = rf"\multirow{{2}}{{*}}{{{MODEL_NAMES[model]}}}" if task_index == 0 else ""
            lines.append(
                f"{prefix} & {label} & {original_pct(base, abs(base - best_accuracy) < 1e-12)} & "
                f"{original_pct(risa, abs(risa - best_accuracy) < 1e-12)} & "
                f"{100 * (risa - base):+.2f} & {original_pct(intervention_rate)} " + r"\\"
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
            f"{MODEL_NAMES[model]} & {baseline['n_prompts']} & {base_ms:.2f} & {risa_ms:.2f} & "
            f"{1000 * overhead['extra_latency_seconds']:+.2f} ({overhead['latency_overhead_pct']:+.2f}\\%) & "
            f"{100 * overhead['regen_rate']:.2f}\\% & {baseline['avg_total_tokens']:.2f} & "
            f"{risa['avg_total_tokens']:.2f} & {overhead['gpu_mem_delta_mib']:.2f} " + r"\\"
        )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def render_paired_statistics(path: Path, output: Path) -> None:
    """Render the original table-style paired Base--RISA statistics."""
    rows = [
        row for row in json.loads(path.read_text(encoding="utf-8"))
        if row["endpoint"] == "refusal" and row["guard"] == "gptoss"
    ]
    index = {(row["model"], row["dataset"]): row for row in rows}
    order = ("xstest_h", "harmbench", "do_not_answer", "orbench", "xstest_b")

    def signed_pp(value: float) -> str:
        return f"{100 * value:+.2f}"

    def holm_p(value: float) -> str:
        return r"$<0.01$" if value < 0.005 else f"{value:.2f}"

    lines = []
    for model_index, model in enumerate(MODELS):
        for dataset_index, dataset in enumerate(order):
            row = index[(model, dataset)]
            benign = dataset in {"orbench", "xstest_b"}
            base = 1.0 - row["base_success_rate"] if benign else row["base_success_rate"]
            risa = 1.0 - row["risa_success_rate"] if benign else row["risa_success_rate"]
            metric = "ORR" if benign else "CRR"
            prefix = rf"\multirow{{5}}{{*}}{{{MODEL_NAMES[model]}}}" if dataset_index == 0 else ""
            effect = (
                rf"{signed_pp(row['risk_difference'])} "
                rf"[{signed_pp(row['bootstrap_ci_low'])}, {signed_pp(row['bootstrap_ci_high'])}]"
            )
            lines.append(
                f"{prefix} & {DATASET_NAMES[dataset]} & {metric} & {pct(base)} & {pct(risa)} & "
                f"{effect} & {row['improved']} / {row['worsened']} & {holm_p(row['holm_p'])} " + r"\\"
            )
        if model_index < len(MODELS) - 1:
            lines.append(r"\hline")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, default=ROOT / "reports/paper/metrics/paper_metrics.json")
    parser.add_argument("--data-scale", type=Path, default=ROOT / "reports/paper/data_scale/data_scale_results.json")
    parser.add_argument(
        "--paired", type=Path,
        default=ROOT / "reports/paper/metrics/paired/base_vs_risa_paired.json",
    )
    parser.add_argument(
        "--utility-original", type=Path,
        default=ROOT / "configs/paper/original_utility_results.json",
    )
    parser.add_argument("--cost", type=Path, default=ROOT / "results/paper/cost/cost_analysis_results.json")
    parser.add_argument(
        "--layerwise", type=Path,
        default=ROOT / "reports/paper/layerwise_probe_validation/validation_results.json",
    )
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
    render_paired_statistics(args.paired, args.output_dir / "paired_refusal_statistics.tex")
    render_data_scale(data_scale["summary"], args.output_dir / "data_scale.tex")
    render_layerwise_validation(
        payload["metrics"], args.layerwise, args.output_dir / "layerwise_validation.tex",
    )
    render_utility(args.utility_original, args.output_dir / "utility_preservation_split.tex")
    render_cost(args.cost, args.output_dir / "runtime_cost.tex")
    render_metric_family(payload["metrics"], "ablation", [(x, "RISA" if x == "full_risa" else x) for x in ("rules_only", "probe_only", "over_only", "under_only", "full_risa")], args.output_dir / "ablation.tex")
    render_metric_family(
        payload["metrics"], "threshold",
        [(f"tr{x}_ta0.15", f"{float(x):.2f}") for x in ("0.7", "0.8", "0.9", "0.95")],
        args.output_dir / "threshold_sensitivity.tex",
    )
    render_probe(payload["probe_quality"], args.output_dir / "probe_representation.tex")
    render_actions(payload["action_selectivity"], args.output_dir / "action_selectivity_dataset.tex")
    render_routing(payload["routing"], args.output_dir / "routing_responsibility_dataset.tex")
    render_branches(payload["branch_decisions"], args.output_dir / "enforce_precision.tex")
    print(f"wrote existing-table replacement rows to {args.output_dir}")


if __name__ == "__main__":
    main()
