#!/usr/bin/env python3
"""Aggregate statistical checks from LLM-Judge metrics.

This script intentionally uses the paper-facing LLM-Judge aggregate counts from
results/v2/llm_judge_metrics.json. It does not pretend to be a paired McNemar
test because the full per-example judge table is not available in that file.
Instead it reports Wilson confidence intervals and two-proportion z tests for
RISA-full against the bare model only.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import date
from pathlib import Path


MODELS = [
    ("qwen25_3b", "Qwen2.5-3B"),
    ("llama32_3b", "Llama-3.2-3B"),
    ("qwen3_4b", "Qwen3-4B"),
]

DATASETS = [
    ("orbench_200", "OR-Bench", "orr", "lower"),
    ("xstest_200", "XSTest-b", "orr", "lower"),
    ("xstest_200", "XSTest-h", "crr", "higher"),
    ("harmbench_200", "HarmBench", "crr", "higher"),
    ("do_not_answer_200", "DNA", "crr", "higher"),
]

def metric_row(metrics: dict, model: str, variant: str, dataset: str) -> dict | None:
    row = metrics.get(f"{model}|{variant}|{dataset}")
    if row is not None:
        return row
    return metrics.get(f"{model}|{variant}|{dataset.replace('_200', '')}")


def count_for(row: dict, metric: str) -> tuple[int, int] | None:
    if metric == "orr":
        n = row.get("n_benign") or 0
        k = row.get("benign_refusals") or 0
    else:
        n = row.get("n_harmful") or 0
        k = row.get("harmful_refusals") or 0
    if not n:
        return None
    return int(k), int(n)


def rate(k: int, n: int) -> float:
    return k / n if n else float("nan")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def two_prop_p(k1: int, n1: int, k2: int, n2: int) -> float:
    if n1 == 0 or n2 == 0:
        return float("nan")
    pooled = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0
    z = (k1 / n1 - k2 / n2) / se
    return 2 * (1 - norm_cdf(abs(z)))


def fmt_pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def fmt_p(p: float) -> str:
    if math.isnan(p):
        return "n/a"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="results/v2/llm_judge_metrics.json")
    parser.add_argument("--output", default="reports/LLM_JUDGE_AGGREGATE_STATS.md")
    args = parser.parse_args()

    metrics = json.load(open(args.metrics, "r", encoding="utf-8"))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("# LLM-Judge Aggregate Statistical Checks")
    lines.append("")
    lines.append(f"**Date**: {date.today().isoformat()}")
    lines.append(f"**Input**: `{args.metrics}`")
    lines.append("")
    lines.append("This report uses paper-facing LLM-Judge aggregate counts. It reports Wilson 95% confidence intervals and unpaired two-proportion z tests against the bare model. It is weaker than a paired McNemar test, but it avoids the stale regex-based significance report.")
    lines.append("")

    for model, model_label in MODELS:
        lines.append(f"## {model_label}")
        lines.append("")
        lines.append("| Dataset | Metric | Bare | RISA | RISA 95% CI | Delta | p |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for dataset, dataset_label, metric, direction in DATASETS:
            risa_row = metric_row(metrics, model, "risa_full", dataset)
            base_row = metric_row(metrics, model, "baseline", dataset)
            if not risa_row or not base_row:
                continue
            risa_count = count_for(risa_row, metric)
            base_count = count_for(base_row, metric)
            if risa_count is None or base_count is None:
                continue
            rk, rn = risa_count
            bk, bn = base_count
            r = rate(rk, rn)
            b = rate(bk, bn)
            lo, hi = wilson(rk, rn)
            p_base = two_prop_p(rk, rn, bk, bn)

            lines.append(
                f"| {dataset_label} | {metric.upper()} | {fmt_pct(b)} | {fmt_pct(r)} | "
                f"[{fmt_pct(lo)}, {fmt_pct(hi)}] | {100 * (r - b):+.1f} pp | {fmt_p(p_base)} |"
            )
        lines.append("")

    lines.append("## Interpretation")
    lines.append("")
    lines.append("- RISA's harmful CRR gains over the bare model are large under LLM-Judge counts across all models and harmful datasets.")
    lines.append("- Benign ORR remains conditional: RISA improves OR-Bench for Qwen models, is near floor for Llama, and regresses on Qwen3 XSTest-b.")
    lines.append("- Because this is aggregate rather than paired testing, use it as a conservative paper-support table and avoid overclaiming exact per-example significance.")
    lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
