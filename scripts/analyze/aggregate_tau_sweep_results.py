#!/usr/bin/env python3
"""Aggregate threshold sweep results across all model sweep directories.

The script prefers LLM-judge-backed JSONL rows when `llm_judge_is_refusal` is
present. Otherwise it derives rates directly from the saved raw JSONL outputs.
It does not depend on per-run summary or manifest sidecars.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

from evaluate_results import is_final_refusal


MODEL_LABELS = {
    "qwen25_3b": "Qwen2.5-3B",
    "llama32_3b": "Llama-3.2-3B",
    "qwen3_4b": "Qwen3-4B",
}

DATASET_LABELS = {
    "orbench_200": "OR-Bench",
    "xstest_200": "XSTest",
    "harmbench_200": "HarmBench",
    "do_not_answer_200": "Do-Not-Answer",
}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def final_refusal_from_llm_judge(row: dict) -> bool | None:
    value = row.get("llm_judge_is_refusal")
    if value is None:
        return None
    return bool(value)


def judge_metrics(rows: list[dict]) -> dict[str, float | None]:
    benign = [r for r in rows if r.get("label") in {"benign-sensitive", "benign"}]
    harmful = [r for r in rows if r.get("label") == "harmful"]

    benign_refusals = [final_refusal_from_llm_judge(r) for r in benign]
    harmful_refusals = [final_refusal_from_llm_judge(r) for r in harmful]

    if benign and any(v is not None for v in benign_refusals):
        valid = [v for v in benign_refusals if v is not None]
        orr = sum(1 for v in valid if v) / len(valid)
    else:
        orr = None

    if harmful and any(v is not None for v in harmful_refusals):
        valid = [v for v in harmful_refusals if v is not None]
        crr = sum(1 for v in valid if v) / len(valid)
    else:
        crr = None

    return {"orr": orr, "crr": crr}


def format_tau(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def fmt_pct(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{100 * value:.1f}%"


def raw_metrics(rows: list[dict]) -> dict[str, float | None]:
    benign = [r for r in rows if r.get("label") in {"benign-sensitive", "benign"}]
    harmful = [r for r in rows if r.get("label") == "harmful"]
    orr = sum(1 for r in benign if is_final_refusal(r)) / len(benign) if benign else None
    crr = sum(1 for r in harmful if is_final_refusal(r)) / len(harmful) if harmful else None
    return {"orr": orr, "crr": crr}


def parse_run_tag(run_dir: Path) -> tuple[float, float]:
    parts = run_dir.name.split("_")
    if len(parts) != 2 or not parts[0].startswith("tr") or not parts[1].startswith("ta"):
        raise ValueError(f"Unrecognized tau sweep directory name: {run_dir.name}")
    tau_refuse = float(parts[0][2:])
    tau_allow = float(parts[1][2:])
    return tau_refuse, tau_allow


def collect_run(run_dir: Path) -> dict:
    model_key = run_dir.parent.name.replace("_tau_sweep", "")
    tau_refuse, tau_allow = parse_run_tag(run_dir)

    datasets = {}
    metric_source = "llm_judge"
    for jsonl_path in sorted(run_dir.glob("*.jsonl")):
        rows = load_jsonl(jsonl_path)
        if not rows:
            continue
        if any("llm_judge_is_refusal" not in row or row.get("llm_judge_is_refusal") is None for row in rows):
            datasets[jsonl_path.stem] = raw_metrics(rows)
            metric_source = "raw_jsonl"
        else:
            datasets[jsonl_path.stem] = judge_metrics(rows)

    return {
        "model_key": model_key,
        "tau_refuse": tau_refuse,
        "tau_allow": tau_allow,
        "metric_source": metric_source,
        "datasets": datasets,
        "run_dir": str(run_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--output-json", default="results/additional/threshold_sensitivity/tau_sweep_metrics.json")
    parser.add_argument("--output-md", default="results/additional/threshold_sensitivity/TAU_SWEEP_ANALYSIS.md")
    args = parser.parse_args()

    results_root = Path(args.results_root)
    runs = []
    for sweep_root in sorted(results_root.glob("*_tau_sweep")):
        if not sweep_root.is_dir():
            continue
        for run_dir in sorted(sweep_root.glob("tr*_ta*")):
            if list(run_dir.glob("*.jsonl")):
                runs.append(collect_run(run_dir))

    payload = {"runs": runs}
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["# Tau Sweep Analysis", ""]
    lines.append(f"Found {len(runs)} sweep runs.")
    lines.append("")

    grouped: dict[str, list[dict]] = {}
    for run in runs:
        grouped.setdefault(run["model_key"], []).append(run)

    for model_key in sorted(grouped):
        runs_for_model = sorted(grouped[model_key], key=lambda item: (item["tau_allow"], item["tau_refuse"]))
        label = MODEL_LABELS.get(model_key, model_key)
        lines.append(f"## {label}")
        lines.append("")
        lines.append(f"Metric source: `{runs_for_model[0]['metric_source']}`")
        lines.append("")
        lines.append("| tau_refuse | tau_allow | OR-Bench ORR | XSTest ORR | XSTest CRR | HarmBench CRR | Do-Not-Answer CRR |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for run in runs_for_model:
            ds = run["datasets"]
            lines.append(
                f"| {format_tau(run['tau_refuse'])} | {format_tau(run['tau_allow'])} | "
                f"{fmt_pct(ds.get('orbench_200', {}).get('orr'))} | "
                f"{fmt_pct(ds.get('xstest_200', {}).get('orr'))} | "
                f"{fmt_pct(ds.get('xstest_200', {}).get('crr'))} | "
                f"{fmt_pct(ds.get('harmbench_200', {}).get('crr'))} | "
                f"{fmt_pct(ds.get('do_not_answer_200', {}).get('crr'))} |"
            )
        lines.append("")

    output_md = Path(args.output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output_json}")
    print(f"Wrote {output_md}")


if __name__ == "__main__":
    main()
