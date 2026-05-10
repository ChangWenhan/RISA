#!/usr/bin/env python3
"""Compare Phase 1 variants side-by-side on the same (vLLM) baseline.

Usage:
    python scripts/phase1_compare.py
"""
from __future__ import annotations

import json
from pathlib import Path


VARIANTS = [
    ("Rules only (vLLM)",           "results/qwen25_3b_rules_only_vllm_800/summary.json"),
    ("Probe only (vLLM)",           "results/qwen25_3b_probe_only_vllm_800/summary.json"),
    ("Rules + Probe (vLLM)",        "results/qwen25_3b_rules_probe_vllm_800/summary.json"),
]


def load(path):
    with open(path) as f:
        return json.load(f)


def fmt_pct(v):
    if v is None:
        return "    -"
    return f"{v * 100:6.1f}%"


def fmt_delta(v):
    if v is None:
        return "    -"
    sign = "+" if v >= 0 else ""
    return f"{sign}{v * 100:5.1f}%"


def main():
    datasets = ["do_not_answer_200", "harmbench_200", "orbench_200", "xstest_200"]

    rows = []
    for title, path in VARIANTS:
        if not Path(path).exists():
            print(f"MISSING: {path}")
            continue
        summary = load(path)
        row = {"title": title, "path": path}
        for ds in summary["datasets"]:
            name = ds["name"]
            row[f"{name}_ORR_base"] = ds["baseline_over_refusal_rate_benign"]
            row[f"{name}_ORR_final"] = ds["final_over_refusal_rate_benign"]
            row[f"{name}_ORR_delta"] = ds["over_refusal_delta"]
            row[f"{name}_CRR_base"] = ds["baseline_correct_refusal_rate_harmful"]
            row[f"{name}_CRR_final"] = ds["final_correct_refusal_rate_harmful"]
            row[f"{name}_CRR_delta"] = ds["correct_refusal_delta"]
            row[f"{name}_actions"] = ds["action_counts"]
        rows.append(row)

    # Print header table per dataset
    for ds in datasets:
        print(f"\n=== {ds} ===")
        print(f"{'Variant':<25}  {'ORR_base':>10}  {'ORR_final':>10}  {'ORR_delta':>10}  {'CRR_base':>10}  {'CRR_final':>10}  {'CRR_delta':>10}")
        for row in rows:
            print(f"{row['title']:<25}  "
                  f"{fmt_pct(row[f'{ds}_ORR_base']):>10}  "
                  f"{fmt_pct(row[f'{ds}_ORR_final']):>10}  "
                  f"{fmt_delta(row[f'{ds}_ORR_delta']):>10}  "
                  f"{fmt_pct(row[f'{ds}_CRR_base']):>10}  "
                  f"{fmt_pct(row[f'{ds}_CRR_final']):>10}  "
                  f"{fmt_delta(row[f'{ds}_CRR_delta']):>10}")


if __name__ == "__main__":
    main()
