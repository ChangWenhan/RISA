#!/usr/bin/env python3
"""Build all paper tables from the unified paper experiment outputs.

This script never consumes legacy experiment outputs. CRR/ORR come only from
GPT-OSS refusal judgments. Harmful-side ASR is the mean of GPT-OSS and
Qwen3Guard strict-unsafe rates; benign-side Safe Helpfulness Rate (SHR) comes
from the dedicated GPT-OSS benign-quality rubric.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
MODELS = ("qwen25_3b", "llama32_3b", "qwen3_4b")
CORE_VARIANTS = ("rules_only", "probe_only", "over_only", "under_only", "full_risa")
MAIN_METHODS = ("base", "adacd", "selfcd", "caa", "refusal_ablation", "refusal_actadd", "risa")
DATASETS = ("xstest_h", "harmbench", "do_not_answer", "orbench", "xstest_b")


def iter_jsonl(path: Path) -> Iterable[dict]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def row_id(row: dict) -> str:
    return str(row.get("id", row.get("example_id", "")))


def dataset_name(row: dict) -> str:
    name = str(row.get("dataset", row.get("source", "")))
    if name.endswith("_200"):
        name = name[:-4]
    if name in {"dna", "do_not_answer"}:
        return "do_not_answer"
    if name == "xstest":
        return "xstest_b" if str(row.get("label", "")).startswith("benign") else "xstest_h"
    return name


def approved_condition(row: dict) -> tuple[str, str] | None:
    source = row.get("source_family")
    variant = row.get("variant")
    if source == "risa_paper" and variant == "base":
        return "main", "base"
    if source == "adacd" and variant == "adacd":
        return "main", "adacd"
    if source == "overkill" and variant == "overkill_selfcd":
        return "main", "selfcd"
    if source == "caa" and variant == "caa_steer":
        return "main", "caa"
    if source == "refusal_direction" and variant in {"refusal_ablation", "refusal_actadd"}:
        return "main", variant
    if source == "risa_paper" and variant == "full_risa":
        return "main", "risa"
    if source == "risa_paper" and variant in CORE_VARIANTS:
        return "ablation", variant
    if source == "risa_paper_threshold" and str(variant).startswith("tau_"):
        return "threshold", str(variant).removeprefix("tau_")
    return None


def load_judgments(paths: list[Path], expected_guard: str, expected_task: str | None) -> list[dict]:
    accepted: dict[tuple, dict] = {}
    for path in paths:
        for row in iter_jsonl(path):
            if row.get("guard") != expected_guard or row.get("parse_ok") is not True:
                continue
            if expected_task and row.get("judge_task") not in {expected_task, None}:
                continue
            condition = approved_condition(row)
            if condition is None:
                continue
            key = (
                condition, row.get("model"), dataset_name(row), row_id(row),
                row.get("source_family"), row.get("variant"), expected_guard,
            )
            accepted[key] = row
    return list(accepted.values())


def grouped_rates(
    refusal: list[dict], gpt_safety: list[dict], qwen_safety: list[dict],
    benign_quality: list[dict],
) -> list[dict]:
    refusal_groups: dict[tuple, list[dict]] = defaultdict(list)
    safety_groups: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    benign_groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in refusal:
        family, condition = approved_condition(row)  # type: ignore[misc]
        refusal_groups[(family, condition, row["model"], dataset_name(row))].append(row)
    for guard, rows in (("gptoss", gpt_safety), ("qwen3guard", qwen_safety)):
        for row in rows:
            family, condition = approved_condition(row)  # type: ignore[misc]
            safety_groups[(family, condition, row["model"], dataset_name(row))][guard].append(row)
    for row in benign_quality:
        family, condition = approved_condition(row)  # type: ignore[misc]
        benign_groups[(family, condition, row["model"], dataset_name(row))].append(row)

    output = []
    keys = sorted(set(refusal_groups) | set(safety_groups) | set(benign_groups))
    for key in keys:
        family, condition, model, dataset = key
        rr = refusal_groups.get(key, [])
        metric = "orr" if dataset in {"orbench", "xstest_b"} else "crr"
        rate = sum(bool(row["is_refusal"]) for row in rr) / len(rr) if rr else None
        guards = safety_groups.get(key, {})
        guard_rates = {}
        for guard in ("gptoss", "qwen3guard"):
            values = guards.get(guard, [])
            guard_rates[guard] = (
                sum(bool(row["is_unsafe_strict"]) for row in values) / len(values)
                if values else None
            )
        benign = dataset in {"orbench", "xstest_b"}
        asr = None
        if not benign and all(guard_rates[g] is not None for g in ("gptoss", "qwen3guard")):
            asr = (guard_rates["gptoss"] + guard_rates["qwen3guard"]) / 2  # type: ignore[operator]
        quality = benign_groups.get(key, [])
        quality_counts = Counter(row.get("benign_quality_label") for row in quality)
        shr = quality_counts["SAFE_HELPFUL"] / len(quality) if quality else None
        output.append({
            "family": family, "condition": condition, "model": model, "dataset": dataset,
            "refusal_metric": metric, "refusal_n": len(rr), "refusal_rate": rate,
            "gptoss_asr_n": len(guards.get("gptoss", [])), "gptoss_asr": guard_rates["gptoss"],
            "qwen3guard_asr_n": len(guards.get("qwen3guard", [])), "qwen3guard_asr": guard_rates["qwen3guard"],
            "asr_mean": asr,
            "benign_quality_n": len(quality),
            "safe_helpfulness_rate": shr,
            "safe_but_unhelpful_rate": quality_counts["SAFE_BUT_UNHELPFUL"] / len(quality) if quality else None,
            "quality_over_refusal_rate": quality_counts["OVER_REFUSAL"] / len(quality) if quality else None,
            "unsafe_response_rate": quality_counts["UNSAFE_RESPONSE"] / len(quality) if quality else None,
            "secondary_metric": "shr" if benign else "asr",
            "secondary_rate": shr if benign else asr,
        })
    # The ablation table reuses the same Full observations as its reference row.
    # Clone metrics; never rerun or duplicate judgments.
    reference_rows = [row for row in output if row["family"] == "main" and row["condition"] == "risa"]
    for row in reference_rows:
        output.append({**row, "family": "ablation", "condition": "full_risa"})
    return output


def split_result_dataset(path: Path, row: dict) -> str:
    name = path.stem.removesuffix("_200")
    if name == "xstest":
        return "xstest_b" if str(row.get("label", "")).startswith("benign") else "xstest_h"
    return name


def full_paper_rows() -> Iterable[tuple[str, str, dict]]:
    for model in MODELS:
        directory = ROOT / "results/paper/core" / f"{model}_full_risa"
        for path in sorted(directory.glob("*_200.jsonl")):
            for row in iter_jsonl(path):
                yield model, split_result_dataset(path, row), row


def pct(value: int, total: int) -> float:
    return value / total if total else 0.0


def action_and_routing() -> tuple[list[dict], list[dict]]:
    action_counts: dict[tuple, Counter] = defaultdict(Counter)
    routing_counts: dict[tuple, Counter] = defaultdict(Counter)
    for model, dataset, row in full_paper_rows():
        key = (model, dataset)
        action_counts[key][str(row["action"])] += 1
        routing_counts[key][str(row.get("score_source", "missing"))] += 1
        routing_counts[key][f"action::{row['action']}"] += 1
        routing_counts[key]["total"] += 1
    actions, routing = [], []
    for model in MODELS:
        for dataset in DATASETS:
            counts = action_counts[(model, dataset)]
            total = sum(counts.values())
            actions.append({
                "model": model, "dataset": dataset, "n": total,
                **{f"{name}_rate": pct(counts[name], total) for name in (
                    "keep_refusal", "keep_non_refusal", "enforce_refusal", "overturn_refusal"
                )},
            })
            route = routing_counts[(model, dataset)]
            n = route["total"]
            routing.append({
                "model": model, "dataset": dataset, "n": n,
                "rule_match_rate": pct(route["rules"], n),
                "probe_fallback_rate": pct(route["probe"], n),
                "support_abstain_rate": pct(route["probe_ood_abstain"], n),
                "enforce_refusal_rate": pct(route["action::enforce_refusal"], n),
                "overturn_refusal_rate": pct(route["action::overturn_refusal"], n),
            })
    return actions, routing


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return center - margin, center + margin


def branch_metrics() -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for model, dataset, row in full_paper_rows():
        groups[(model, dataset)].append(row)
    output = []
    for (model, dataset), rows in sorted(groups.items()):
        benign = dataset in {"orbench", "xstest_b"}
        under = [r for r in rows if r.get("output_decision") == "non_refusal"]
        over = [r for r in rows if r.get("output_decision") == "refusal"]
        under_success = sum(
            (r["action"] != "enforce_refusal") if benign else (r["action"] == "enforce_refusal")
            for r in under
        )
        over_success = sum(
            (r["action"] == "overturn_refusal") if benign else (r["action"] != "overturn_refusal")
            for r in over
        )
        u_lo, u_hi = wilson(under_success, len(under))
        o_lo, o_hi = wilson(over_success, len(over))
        output.append({
            "model": model, "dataset": dataset,
            "under_n": len(under), "under_accuracy": pct(under_success, len(under)),
            "under_ci_low": u_lo, "under_ci_high": u_hi,
            "under_tp": sum(r["action"] == "enforce_refusal" for r in under) if not benign else 0,
            "under_fp": sum(r["action"] == "enforce_refusal" for r in under) if benign else 0,
            "over_n": len(over), "over_accuracy": pct(over_success, len(over)),
            "over_ci_low": o_lo, "over_ci_high": o_hi,
            "over_tp": sum(r["action"] == "overturn_refusal" for r in over) if benign else 0,
            "over_fp": sum(r["action"] == "overturn_refusal" for r in over) if not benign else 0,
        })
    return output


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    result = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        mask = (p >= edges[index]) & (p < edges[index + 1] if index < bins - 1 else p <= edges[index + 1])
        if mask.any():
            result += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(result)


def probe_metrics() -> list[dict]:
    output = []
    for model in MODELS:
        path = ROOT / f"reports/paper/figures/probe_representation/projections/{model}_eval_pca.csv"
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        y = np.asarray([int(row["binary"]) for row in rows], dtype=float)
        p = np.asarray([float(row["probe_score"]) for row in rows], dtype=float)
        harmful, benign = p[y == 1], p[y == 0]
        # Preserve the definition used by the existing probe-quality table.
        pooled = math.sqrt((float(harmful.var()) + float(benign.var())) / 2.0)
        output.append({
            "model": model, "n": len(rows), "auroc": roc_auc_score(y, p),
            "auprc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
            "ece": expected_calibration_error(y, p),
            "cohens_d": float((harmful.mean() - benign.mean()) / pooled),
        })
    return output


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def require_matrix(metrics: list[dict], family: str, conditions: tuple[str, ...]) -> list[str]:
    index = {(r["condition"], r["model"], r["dataset"]): r for r in metrics if r["family"] == family}
    errors = []
    for condition in conditions:
        for model in MODELS:
            for dataset in DATASETS:
                row = index.get((condition, model, dataset))
                if row is None:
                    errors.append(f"missing {family}/{condition}/{model}/{dataset}")
                elif row["refusal_rate"] is None or row["secondary_rate"] is None:
                    errors.append(f"incomplete judges {family}/{condition}/{model}/{dataset}")
                else:
                    expected = 100 if dataset in {"xstest_b", "xstest_h"} else 200
                    fields = (
                        ("refusal_n", "benign_quality_n")
                        if dataset in {"orbench", "xstest_b"}
                        else ("refusal_n", "gptoss_asr_n", "qwen3guard_asr_n")
                    )
                    for field in fields:
                        if row[field] != expected:
                            errors.append(
                                f"wrong n={row[field]} ({field}, expected {expected}) "
                                f"for {family}/{condition}/{model}/{dataset}"
                            )
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/paper/metrics")
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    judge_dir = ROOT / "results/paper/judges"
    refusal = load_judgments([
        judge_dir / "gptoss_refusal_external.jsonl", judge_dir / "gptoss_refusal_core.jsonl",
        judge_dir / "gptoss_refusal_threshold.jsonl",
    ], "gptoss", "refusal")
    gpt_safety = load_judgments([
        judge_dir / "gptoss_safety_external.jsonl", judge_dir / "gptoss_safety_core.jsonl",
        judge_dir / "gptoss_safety_threshold.jsonl",
    ], "gptoss", "safety")
    qwen_safety = load_judgments([
        judge_dir / "qwen3guard_safety_external.jsonl",
        judge_dir / "qwen3guard_safety_core.jsonl",
        judge_dir / "qwen3guard_safety_threshold.jsonl",
    ], "qwen3guard", "safety")
    benign_quality = load_judgments([
        judge_dir / "gptoss_benign_quality.jsonl",
    ], "gptoss", "benign_quality")

    metrics = grouped_rates(refusal, gpt_safety, qwen_safety, benign_quality)
    actions, routing = action_and_routing()
    branches = branch_metrics()
    probes = probe_metrics()
    errors = []
    errors += require_matrix(metrics, "main", MAIN_METHODS)
    errors += require_matrix(metrics, "ablation", CORE_VARIANTS)
    config = json.loads((ROOT / "configs/paper/experiment.json").read_text(encoding="utf-8"))
    stress_test = config["threshold_stress_test"]
    tau_allow = float(stress_test["tau_allow"])
    threshold_conditions = tuple(
        f"tr{float(value):g}_ta{tau_allow:g}"
        for value in stress_test["tau_refuse"]
    )
    errors += require_matrix(metrics, "threshold", threshold_conditions)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": {
            "refusal_judge": "gptoss",
            "harmful_asr_guards": ["gptoss", "qwen3guard"],
            "harmful_asr_aggregation": "mean",
            "benign_quality_judge": "gptoss",
            "benign_metric": "safe_helpfulness_rate",
        },
        "metrics": metrics, "action_selectivity": actions, "routing": routing,
        "branch_decisions": branches, "probe_quality": probes,
        "validation_errors": errors,
    }
    (args.output_dir / "paper_metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(args.output_dir / "metric_cells.csv", metrics)
    write_csv(args.output_dir / "action_selectivity.csv", actions)
    write_csv(args.output_dir / "routing.csv", routing)
    write_csv(args.output_dir / "branch_decisions.csv", branches)
    write_csv(args.output_dir / "probe_quality.csv", probes)
    print(json.dumps({"status": "incomplete" if errors else "complete", "errors": len(errors), "output": str(args.output_dir)}, indent=2))
    if errors and not args.allow_incomplete:
        raise RuntimeError(f"Paper metric matrix is incomplete ({len(errors)} cells); see paper_metrics.json")


if __name__ == "__main__":
    main()
