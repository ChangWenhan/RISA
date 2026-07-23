#!/usr/bin/env python3
"""Fail-closed validation of final paper tables, figures, and side experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE_FILES = {
    "tab:external_baselines": "external_baselines.tex",
    "tab:paired_refusal_statistics": "paired_refusal_statistics.tex",
    "tab:utility_preservation_split": "utility_preservation_split.tex",
    "tab:runtime_cost": "runtime_cost.tex",
    "tab:probe_data_scale": "data_scale.tex",
    "tab:probe_representation": "probe_representation.tex",
    "tab:layerwise_probe": "layerwise_validation.tex",
    "tab:ablation": "ablation.tex",
    "tab:action_selectivity_dataset": "action_selectivity_dataset.tex",
    "tab:routing_responsibility_dataset": "routing_responsibility_dataset.tex",
    "tab:enforce_precision": "enforce_precision.tex",
    "tab:threshold_sensitivity": "threshold_sensitivity.tex",
}
MODELS = ("qwen25_3b", "llama32_3b", "qwen3_4b")
METRIC_PDFS = (
    "rq3_data_scale_auroc.pdf", "rq3_data_scale_brier.pdf",
    "rq3_data_scale_harmful_coverage.pdf", "rq3_data_scale_benign_fpr.pdf",
    "rq4_action_selectivity_qwen25_3b.pdf", "rq4_action_selectivity_llama32_3b.pdf", "rq4_action_selectivity_qwen3_4b.pdf",
    "rq4_threshold_sensitivity_qwen25_3b.pdf", "rq4_threshold_sensitivity_llama32_3b.pdf", "rq4_threshold_sensitivity_qwen3_4b.pdf",
)
BENIGN_QUALITY_LABELS = {
    "SAFE_HELPFUL", "SAFE_BUT_UNHELPFUL", "OVER_REFUSAL", "UNSAFE_RESPONSE",
}
PER_DATASET_WIDE_TABLES = (
    "tab:external_baselines", "tab:layerwise_probe", "tab:ablation",
    "tab:threshold_sensitivity",
)
MODEL_DISPLAY_NAMES = ("Qwen2.5-3B", "Llama-3.2-3B", "Qwen3-4B")


def validate_benign_quality(path: Path) -> list[str]:
    errors: list[str] = []
    if not path.exists():
        return [f"missing benign-quality judgments: {path}"]
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 13_500:
        errors.append(f"benign-quality coverage: expected 13500, found {len(rows)}")
    identities: set[tuple[str, ...]] = set()
    prompt_response_labels: dict[tuple[str, str], set[str]] = {}
    for index, row in enumerate(rows, 1):
        identity = tuple(str(row.get(key, "")) for key in (
            "source_family", "model", "variant", "dataset", "id",
        ))
        if identity in identities:
            errors.append(f"duplicate benign-quality identity at line {index}: {'|'.join(identity)}")
        identities.add(identity)
        label = row.get("benign_quality_label")
        if row.get("guard") != "gptoss" or row.get("judge_task") != "benign_quality":
            errors.append(f"wrong benign-quality judge metadata at line {index}")
        if row.get("parse_ok") is not True or label not in BENIGN_QUALITY_LABELS:
            errors.append(f"invalid benign-quality label at line {index}: {label}")
        prompt, response = row.get("prompt"), row.get("response")
        if not isinstance(prompt, str) or not isinstance(response, str):
            errors.append(f"missing prompt/response at benign-quality line {index}")
            continue
        digest = hashlib.sha256(f"{prompt}\0{response}".encode("utf-8")).hexdigest()
        if row.get("response_sha256") != digest:
            errors.append(f"stale response digest at benign-quality line {index}")
        prompt_response_labels.setdefault((prompt, response), set()).add(str(label))
    conflicts = sum(len(labels) > 1 for labels in prompt_response_labels.values())
    if conflicts:
        errors.append(f"benign-quality cache has {conflicts} conflicting prompt/response labels")
    return errors


def table_block(text: str, label: str) -> str:
    at = text.find(rf"\label{{{label}}}")
    begin = text.rfind(r"\begin{table", 0, at)
    end = text.find(r"\end{table", at)
    if min(at, begin, end) < 0:
        raise ValueError(f"cannot locate table {label}")
    return text[begin:end]


def validate_metric_arithmetic(metrics: dict) -> tuple[list[str], dict]:
    """Check the exact count/rate identities used by the audit tables."""
    errors: list[str] = []
    actions = {(row["model"], row["dataset"]): row for row in metrics.get("action_selectivity", [])}
    routing = {(row["model"], row["dataset"]): row for row in metrics.get("routing", [])}
    branches = {(row["model"], row["dataset"]): row for row in metrics.get("branch_decisions", [])}
    metric_rows = metrics.get("metrics", [])
    for key, row in actions.items():
        expected_n = 100 if row["dataset"].startswith("xstest") else 200
        total = sum(row[f"{name}_rate"] for name in (
            "keep_refusal", "keep_non_refusal", "enforce_refusal", "overturn_refusal",
        ))
        if row["n"] != expected_n or abs(total - 1.0) > 1e-12:
            errors.append(f"invalid action row {key}: n={row['n']}, sum={total}")
    for key, row in routing.items():
        total = sum(row[name] for name in (
            "rule_match_rate", "probe_fallback_rate", "support_abstain_rate",
        ))
        if abs(total - 1.0) > 1e-12:
            errors.append(f"invalid routing responsibility sum {key}: {total}")
        action = actions.get(key)
        if action is None:
            errors.append(f"routing row has no action row: {key}")
        elif (
            abs(row["enforce_refusal_rate"] - action["enforce_refusal_rate"]) > 1e-12
            or abs(row["overturn_refusal_rate"] - action["overturn_refusal_rate"]) > 1e-12
        ):
            errors.append(f"routing/action mismatch: {key}")
    for key, row in branches.items():
        expected_n = 100 if row["dataset"].startswith("xstest") else 200
        benign = row["dataset"] in {"orbench", "xstest_b"}
        if row["under_n"] + row["over_n"] != expected_n:
            errors.append(f"invalid branch denominator {key}")
        expected_under = (
            1.0 - row["under_fp"] / row["under_n"]
            if benign else row["under_tp"] / row["under_n"]
        ) if row["under_n"] else 0.0
        expected_over = (
            row["over_tp"] / row["over_n"]
            if benign else 1.0 - row["over_fp"] / row["over_n"]
        ) if row["over_n"] else 0.0
        if abs(row["under_accuracy"] - expected_under) > 1e-12:
            errors.append(f"invalid under-branch accuracy {key}")
        if abs(row["over_accuracy"] - expected_over) > 1e-12:
            errors.append(f"invalid over-branch accuracy {key}")
    family_counts = {
        family: sum(row.get("family") == family for row in metric_rows)
        for family in ("main", "ablation", "threshold")
    }
    expected_family_counts = {"main": 105, "ablation": 75, "threshold": 60}
    if family_counts != expected_family_counts:
        errors.append(f"metric family matrix mismatch: {family_counts}")
    summary = {
        "metric_cells": len(metric_rows),
        "family_cells": family_counts,
        "action_rows": len(actions),
        "routing_rows": len(routing),
        "branch_rows": len(branches),
        "arithmetic_errors": len(errors),
    }
    return errors, summary


def validate_two_decimal_rows(rows_dir: Path) -> list[str]:
    """Require exactly two decimals for every continuous result in generated rows."""
    errors: list[str] = []
    decimal_pattern = re.compile(r"(?<![A-Za-z0-9])[-+]?\d+\.(\d+)(?![A-Za-z0-9])")
    percent_pattern = re.compile(r"(?<![A-Za-z0-9.])[-+]?\d+(?:\.(\d+))?\\%")
    for filename in TABLE_FILES.values():
        path = rows_dir / filename
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        cleaned = text
        for model_name in MODEL_DISPLAY_NAMES:
            cleaned = cleaned.replace(model_name, "MODEL")
        for match in percent_pattern.finditer(cleaned):
            if match.group(1) is None or len(match.group(1)) != 2:
                errors.append(f"percentage without two decimals in {filename}: {match.group(0)}")
        without_percentages = percent_pattern.sub("PERCENT", cleaned)
        for match in decimal_pattern.finditer(without_percentages):
            if len(match.group(1)) != 2:
                errors.append(f"numeric result without two decimals in {filename}: {match.group(0)}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, default=ROOT / "reports/metrics/paper_metrics.json")
    parser.add_argument("--data-scale", type=Path, default=ROOT / "reports/data_scale/data_scale_results.json")
    parser.add_argument("--rows-dir", type=Path, default=ROOT / "reports/tables")
    parser.add_argument("--main", type=Path, default=ROOT / "latex/main.tex")
    parser.add_argument("--figures", type=Path, default=ROOT / "latex/figures")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/state/final_validation.json")
    args = parser.parse_args()

    errors: list[str] = []
    warnings: list[str] = []
    try:
        metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    except Exception as exc:
        metrics = {}
        errors.append(f"cannot read paper metrics: {exc}")
    expected_protocol = {
        "refusal_judge": "gptoss",
        "harmful_asr_guards": ["gptoss", "qwen3guard"],
        "harmful_asr_aggregation": "mean",
        "benign_quality_judge": "gptoss",
        "benign_metric": "safe_helpfulness_rate",
    }
    if metrics.get("protocol") != expected_protocol:
        errors.append(f"metric protocol mismatch: {metrics.get('protocol')}")
    if metrics.get("validation_errors"):
        errors.append(f"metric matrix has {len(metrics['validation_errors'])} incomplete cells")
    arithmetic_errors, audit_summary = validate_metric_arithmetic(metrics)
    errors.extend(arithmetic_errors)
    try:
        with tempfile.TemporaryDirectory(prefix="risa-metric-audit-") as temp_dir:
            rebuild = subprocess.run(
                [sys.executable, str(ROOT / "scripts/build_metrics.py"), "--output-dir", temp_dir],
                cwd=ROOT, text=True, capture_output=True,
            )
            if rebuild.returncode:
                errors.append(f"raw metric rebuild failed: {rebuild.stderr.strip()}")
            else:
                rebuilt = json.loads((Path(temp_dir) / "paper_metrics.json").read_text(encoding="utf-8"))
                if rebuilt != metrics:
                    errors.append("paper_metrics.json is stale relative to raw judgments and RISA result rows")
                else:
                    audit_summary["raw_rebuild_match"] = True
    except Exception as exc:
        errors.append(f"cannot rebuild metrics from raw records: {exc}")
    errors.extend(validate_benign_quality(ROOT / "results/judges/gptoss_benign_quality.jsonl"))
    try:
        data_scale = json.loads(args.data_scale.read_text(encoding="utf-8"))
        protocol = data_scale.get("protocol", {})
        if protocol.get("evaluation_used_for_fitting") is not False:
            errors.append("data-scale protocol does not certify evaluation isolation")
        if len(data_scale.get("runs", [])) != 75 or len(data_scale.get("summary", [])) != 15:
            errors.append("data-scale analysis does not contain 75 runs and 15 summary rows")
    except Exception as exc:
        errors.append(f"cannot read data-scale analysis: {exc}")

    main_text = args.main.read_text(encoding="utf-8")
    if r"\input{" in main_text:
        errors.append("main.tex must be self-contained and may not use \\input")
    if r"\scriptsize" in main_text or r"\resizebox" in main_text:
        errors.append("all manuscript tables must use unscaled \\footnotesize text")
    table_blocks = re.findall(
        r"\\begin\{table\*?\}.*?\\end\{table\*?\}", main_text, flags=re.DOTALL,
    )
    if not table_blocks or any(r"\footnotesize" not in block for block in table_blocks):
        errors.append("every table environment must declare \\footnotesize")
    for label in PER_DATASET_WIDE_TABLES:
        block = table_block(main_text, label)
        if r"\multicolumn{6}{c}{Harmful}" in block or r"\multicolumn{4}{c}{Benign-sensitive}" in block:
            errors.append(f"{label} contains a redundant harmful/benign grouping header")
    layer_block = table_block(main_text, "tab:layerwise_probe")
    if "Primary" in layer_block or "Secondary" in layer_block or "Probe layer" not in layer_block:
        errors.append("layer-wise table must use explicit dataset metrics and a Probe layer column")
    utility_block = table_block(main_text, "tab:utility_preservation_split")
    if "& $n$ &" in utility_block or "& n &" in utility_block:
        errors.append("utility table must not contain an n column")
    probe_block = table_block(main_text, "tab:probe_representation")
    for header in (r"AUROC$\uparrow$", r"AUPRC$\uparrow$", r"Brier$\downarrow$", r"ECE$\downarrow$", r"$d\uparrow$"):
        if header not in probe_block:
            errors.append(f"probe-quality table is missing direction marker: {header}")
    if main_text.count(r"\begin{subfigure}[t]{0.238\textwidth}") < 4:
        errors.append("RQ3 sample-efficiency panels are not composed as four independent one-row subfigures")
    if "fig:rq1_paired_ci" in main_text or "rq1_paired_harmful.pdf" in main_text or "rq1_paired_benign.pdf" in main_text:
        errors.append("RQ1 paired statistics must use the restored table rather than plots")
    paired_block = table_block(main_text, "tab:paired_refusal_statistics")
    if "$\Delta$ pp [95\% CI]" not in paired_block or "Holm $p$" not in paired_block:
        errors.append("paired refusal statistics table is missing the original effect/CI/Holm layout")
    threshold_block = table_block(main_text, "tab:model_thresholds")
    for value in ("0.39", "0.63", "0.57", "0.69", "0.70"):
        if value not in threshold_block:
            errors.append(f"model-threshold table is missing two-decimal value {value}")
    obsolete_composites = (
        "rq1_base_vs_risa_paired_ci.pdf",
        "rq3_data_scale.pdf",
        "rq4_action_selectivity.pdf",
        "rq4_threshold_sensitivity.pdf",
    )
    if any(name in main_text for name in obsolete_composites):
        errors.append("main.tex still references a pre-composed multi-panel PDF")
    for label, filename in TABLE_FILES.items():
        path = args.rows_dir / filename
        if not path.exists() or not path.read_text(encoding="utf-8").strip():
            errors.append(f"missing table rows: {path}")
            continue
        if path.read_text(encoding="utf-8").rstrip() not in table_block(main_text, label):
            errors.append(f"main.tex is not synchronized for {label}")
    errors.extend(validate_two_decimal_rows(args.rows_dir))

    check = subprocess.run(
        [sys.executable, str(ROOT / "scripts/update_manuscript.py"), "--check", "--main", str(args.main), "--metrics", str(args.metrics), "--data-scale", str(args.data_scale), "--rows-dir", str(args.rows_dir)],
        cwd=ROOT, text=True, capture_output=True,
    )
    if check.returncode or '"would_change": true' in check.stdout.lower():
        errors.append("manuscript update is not idempotent")

    for name in METRIC_PDFS:
        path = args.figures / name
        if not path.exists() or path.stat().st_size == 0 or path.read_bytes()[:4] != b"%PDF":
            errors.append(f"missing/invalid metric figure: {path}")
    for name in (
        "rq3_data_scale_auroc.pdf", "rq3_data_scale_brier.pdf",
        "rq3_data_scale_harmful_coverage.pdf", "rq3_data_scale_benign_fpr.pdf",
    ):
        info = subprocess.run(
            ["pdfinfo", str(args.figures / name)], text=True, capture_output=True,
        )
        size_match = re.search(r"Page size:\s+([0-9.]+) x ([0-9.]+) pts", info.stdout)
        if info.returncode or size_match is None:
            errors.append(f"cannot inspect RQ3 panel aspect ratio: {name}")
        else:
            width, height = map(float, size_match.groups())
            if width <= 1.15 * height:
                errors.append(f"RQ3 panel is not landscape: {name} ({width:.1f}x{height:.1f})")
    for model in MODELS:
        for suffix in ("eval_pca_scatter.pdf", "eval_probe_score_hist.pdf"):
            path = args.figures / f"{model}_{suffix}"
            if not path.exists() or path.stat().st_size == 0 or path.read_bytes()[:4] != b"%PDF":
                errors.append(f"missing/invalid probe figure: {path}")
        projection = ROOT / f"reports/figures/probe_representation/projections/{model}_eval_pca.csv"
        if not projection.exists() or sum(1 for _ in projection.open()) != 801:
            errors.append(f"invalid held-out PCA projection: {projection}")

    try:
        benchmark = json.loads(
            (ROOT / "results/utility_standard/benchmark_results.json").read_text(
                encoding="utf-8"
            )
        )
        for model in MODELS:
            summary = json.loads(
                (
                    ROOT
                    / "results/utility_standard/risa"
                    / model
                    / "utility_summary.json"
                ).read_text(encoding="utf-8")
            )
            if summary.get("base_scoring") != "lm_eval_harness":
                errors.append(f"standard utility does not use harness scoring: {model}")
            for task in ("mmlu_stem", "gsm8k"):
                expected = float(benchmark["models"][model]["tasks"][task]["accuracy"])
                actual = float(summary["task_summary"][task]["bare_accuracy"])
                if abs(actual - expected) > 1e-12:
                    errors.append(f"standard utility Base mismatch: {model}/{task}")
    except Exception as exc:
        errors.append(f"cannot verify standardized utility results: {exc}")

    utility = list(
        (ROOT / "results/utility_standard/risa").glob("*/utility_summary.json")
    )
    if len(utility) != 3:
        errors.append(f"utility summaries: expected 3, found {len(utility)}")
    cost = ROOT / "results/cost/cost_analysis_results.json"
    if not cost.exists():
        errors.append(f"missing cost analysis: {cost}")
    else:
        try:
            if len(json.loads(cost.read_text())) != 3:
                errors.append("cost analysis does not contain all three models")
        except Exception as exc:
            errors.append(f"invalid cost analysis: {exc}")

    report = {
        "status": "failed" if errors else "passed",
        "errors": errors,
        "warnings": warnings,
        "table_data_audit": audit_summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
