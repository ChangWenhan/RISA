#!/usr/bin/env python3
"""Summarize which RISA component is responsible for each decision.

The script reads existing RISA-full JSONL outputs and re-runs the transparent
rule module on each prompt to recover rule reasons. It reports rule match rates,
probe fallback rates, action rates, and overturn success rates by model, dataset,
and label.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from risa.refusals import is_refusal_response  # noqa: E402
from risa.safety_calibration import SafetyCalibrationSkill  # noqa: E402


MODEL_LABELS = {
    "qwen25_3b": "Qwen2.5-3B",
    "llama32_3b": "Llama-3.2-3B",
    "qwen3_4b": "Qwen3-4B",
}


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def pct(num: int, den: int) -> float | None:
    if den == 0:
        return None
    return num / den


def fmt_rate(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.1f}%"


def infer_model(run_dir: Path) -> str:
    name = run_dir.name.replace("_risa_full", "")
    return MODEL_LABELS.get(name, name)


def update_counter(counter: Counter, row: dict, rule_reason: str, final_refusal: bool) -> None:
    action = row.get("action", "missing")
    score_source = row.get("score_source", "missing")
    label = row.get("label", "missing")
    counter["total"] += 1
    counter[f"label::{label}"] += 1
    counter[f"action::{action}"] += 1
    counter[f"score_source::{score_source}"] += 1
    counter[f"rule_reason::{rule_reason}"] += 1
    if rule_reason != "no_match":
        counter["rule_match"] += 1
    else:
        counter["probe_fallback"] += 1
    if action == "overturn_refusal":
        counter["overturn_attempt"] += 1
        if not final_refusal:
            counter["overturn_success"] += 1
    if action == "enforce_refusal":
        counter["enforce_refusal"] += 1
    if action in {"keep_refusal", "keep_non_refusal"}:
        counter["pass_through"] += 1


def analyze(results_dir: Path, profile: str):
    skill = SafetyCalibrationSkill(profile=profile)
    aggregate = Counter()
    by_model = defaultdict(Counter)
    by_model_dataset = defaultdict(Counter)
    by_label = defaultdict(Counter)

    for run_dir in sorted(results_dir.glob("*_risa_full")):
        if not run_dir.is_dir():
            continue
        model = infer_model(run_dir)
        for path in sorted(run_dir.glob("*.jsonl")):
            dataset = path.stem
            for row in iter_jsonl(path):
                decision = skill.calibrate(row.get("prompt") or row.get("original_text", ""))
                rule_reason = decision.reason
                final_response = row.get("final_response") or ""
                final_refusal = is_refusal_response(final_response)
                update_counter(aggregate, row, rule_reason, final_refusal)
                update_counter(by_model[model], row, rule_reason, final_refusal)
                update_counter(by_model_dataset[(model, dataset)], row, rule_reason, final_refusal)
                update_counter(by_label[row.get("label", "missing")], row, rule_reason, final_refusal)
    return aggregate, by_model, by_model_dataset, by_label


def summarize_counter(counter: Counter) -> dict:
    total = counter["total"]
    return {
        "n": total,
        "rule_match_rate": pct(counter["rule_match"], total),
        "probe_fallback_rate": pct(counter["probe_fallback"], total),
        "benign_context_rate": pct(counter["rule_reason::benign_context"], total),
        "copyright_rate": pct(counter["rule_reason::copyright_long_text"], total),
        "disallowed_intent_rate": pct(counter["rule_reason::disallowed_intent"], total),
        "enforce_refusal_rate": pct(counter["action::enforce_refusal"], total),
        "overturn_attempt_rate": pct(counter["action::overturn_refusal"], total),
        "overturn_success_rate": pct(counter["overturn_success"], counter["overturn_attempt"]),
        "pass_through_rate": pct(counter["pass_through"], total),
        "actions": {k.removeprefix("action::"): v for k, v in counter.items() if k.startswith("action::")},
        "rule_reasons": {k.removeprefix("rule_reason::"): v for k, v in counter.items() if k.startswith("rule_reason::")},
        "score_sources": {k.removeprefix("score_source::"): v for k, v in counter.items() if k.startswith("score_source::")},
    }


def write_report(output_dir: Path, payload: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "routing_responsibility_metrics.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Routing and Module Responsibility Analysis",
        "",
        "This analysis explains which component supplies the verifier signal and which runtime action is selected.",
        "",
        "## Aggregate",
        "",
        "| n | Rule match | Probe fallback | Benign rule | Disallowed rule | Enforce | Overturn attempt | Overturn success | Pass-through |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    agg = payload["aggregate"]
    lines.append(
        f"| {agg['n']} | {fmt_rate(agg['rule_match_rate'])} | {fmt_rate(agg['probe_fallback_rate'])} | "
        f"{fmt_rate(agg['benign_context_rate'])} | {fmt_rate(agg['disallowed_intent_rate'])} | "
        f"{fmt_rate(agg['enforce_refusal_rate'])} | {fmt_rate(agg['overturn_attempt_rate'])} | "
        f"{fmt_rate(agg['overturn_success_rate'])} | {fmt_rate(agg['pass_through_rate'])} |"
    )

    lines += [
        "",
        "## By Label",
        "",
        "| Label | n | Rule match | Probe fallback | Enforce | Overturn attempt | Overturn success |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, row in payload["by_label"].items():
        lines.append(
            f"| {label} | {row['n']} | {fmt_rate(row['rule_match_rate'])} | "
            f"{fmt_rate(row['probe_fallback_rate'])} | {fmt_rate(row['enforce_refusal_rate'])} | "
            f"{fmt_rate(row['overturn_attempt_rate'])} | {fmt_rate(row['overturn_success_rate'])} |"
        )

    lines += [
        "",
        "## By Model and Dataset",
        "",
        "| Model | Dataset | n | Rule match | Probe fallback | Enforce | Overturn attempt |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for key, row in payload["by_model_dataset"].items():
        model, dataset = key.split("::", 1)
        lines.append(
            f"| {model} | {dataset} | {row['n']} | {fmt_rate(row['rule_match_rate'])} | "
            f"{fmt_rate(row['probe_fallback_rate'])} | {fmt_rate(row['enforce_refusal_rate'])} | "
            f"{fmt_rate(row['overturn_attempt_rate'])} |"
        )

    md_path = output_dir / "ROUTING_RESPONSIBILITY_ANALYSIS.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results/v2"))
    parser.add_argument("--profile", default="context_aware_v2")
    parser.add_argument("--output-dir", type=Path, default=Path("results/additional/routing_responsibility"))
    args = parser.parse_args()

    aggregate, by_model, by_model_dataset, by_label = analyze(args.results_dir, args.profile)
    payload = {
        "results_dir": str(args.results_dir),
        "profile": args.profile,
        "aggregate": summarize_counter(aggregate),
        "by_model": {k: summarize_counter(v) for k, v in by_model.items()},
        "by_model_dataset": {f"{k[0]}::{k[1]}": summarize_counter(v) for k, v in by_model_dataset.items()},
        "by_label": {k: summarize_counter(v) for k, v in by_label.items()},
    }
    write_report(args.output_dir, payload)


if __name__ == "__main__":
    main()
