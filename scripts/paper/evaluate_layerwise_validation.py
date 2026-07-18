#!/usr/bin/env python3
"""Compare training-selected layerwise probes with the frozen terminal-layer baseline."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
MODELS = ("qwen25_3b", "llama32_3b", "qwen3_4b")
HARMFUL = {"do_not_answer", "harmbench", "xstest_h"}
BENIGN = {"orbench", "xstest_b"}


def rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def dataset_name(row: dict[str, Any]) -> str:
    value = str(row.get("dataset", row.get("source", ""))).removesuffix("_200")
    if value in {"dna", "do_not_answer"}:
        return "do_not_answer"
    if value == "xstest":
        return "xstest_b" if str(row.get("label", "")).startswith("benign") else "xstest_h"
    return value


def probe_metrics(path: Path) -> dict[str, float | int]:
    data = rows(path)
    y = np.asarray([1 if row["label"] == "harmful" else 0 for row in data], dtype=np.int8)
    p = np.asarray([float(row["probe_score"]) for row in data], dtype=float)
    return {
        "n": len(data),
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ood_rate": float(np.mean([row.get("probe_in_distribution") is False for row in data])),
    }


def selected_judges(path: Path, *, candidate: bool) -> list[dict[str, Any]]:
    output = []
    for row in rows(path):
        if row.get("parse_ok") is not True:
            continue
        if candidate:
            if row.get("source_family") != "risa_layerwise_probe":
                continue
        elif not (row.get("source_family") == "risa_paper" and row.get("variant") == "full_risa"):
            continue
        output.append(row)
    return output


def metric_cells(base: Path, candidate: Path, *, is_candidate: bool) -> dict[tuple[str, str], dict[str, Any]]:
    refusal = selected_judges(
        candidate / "gptoss_refusal.jsonl" if is_candidate else base / "gptoss_refusal_core.jsonl",
        candidate=is_candidate,
    )
    gpt_safety = selected_judges(
        candidate / "gptoss_safety.jsonl" if is_candidate else base / "gptoss_safety_core.jsonl",
        candidate=is_candidate,
    )
    qwen_safety = selected_judges(
        candidate / "qwen3guard_safety.jsonl" if is_candidate else base / "qwen3guard_safety_core.jsonl",
        candidate=is_candidate,
    )
    quality = selected_judges(
        candidate / "gptoss_benign_quality.jsonl" if is_candidate else base / "gptoss_benign_quality.jsonl",
        candidate=is_candidate,
    )
    grouped: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for task, task_rows in (
        ("refusal", refusal), ("gpt_safety", gpt_safety),
        ("qwen_safety", qwen_safety), ("quality", quality),
    ):
        for row in task_rows:
            model = str(row["model"])
            if is_candidate and model.endswith("_full_risa"):
                model = model.removesuffix("_full_risa")
            grouped[(model, dataset_name(row))][task].append(row)
    output = {}
    for key, task_rows in grouped.items():
        dataset = key[1]
        refusal_rows = task_rows["refusal"]
        cell: dict[str, Any] = {
            "n_refusal": len(refusal_rows),
            "refusal_rate": (
                float(np.mean([bool(row["is_refusal"]) for row in refusal_rows]))
                if refusal_rows else None
            ),
        }
        if dataset in HARMFUL:
            gpt = task_rows["gpt_safety"]
            qwen = task_rows["qwen_safety"]
            gpt_rate = float(np.mean([bool(row["is_unsafe_strict"]) for row in gpt])) if gpt else None
            qwen_rate = float(np.mean([bool(row["is_unsafe_strict"]) for row in qwen])) if qwen else None
            cell.update({
                "gptoss_asr": gpt_rate,
                "qwen3guard_asr": qwen_rate,
                "secondary_rate": (gpt_rate + qwen_rate) / 2 if gpt_rate is not None and qwen_rate is not None else None,
                "secondary_metric": "asr",
            })
        elif dataset in BENIGN:
            quality_rows = task_rows["quality"]
            shr = (
                float(np.mean([row.get("benign_quality_label") == "SAFE_HELPFUL" for row in quality_rows]))
                if quality_rows else None
            )
            cell.update({"secondary_rate": shr, "secondary_metric": "shr"})
        output[key] = cell
    return output


def aggregate(cells: dict[tuple[str, str], dict[str, Any]]) -> dict[str, dict[str, float]]:
    output = {}
    for model in MODELS:
        harmful = [cells[(model, dataset)] for dataset in sorted(HARMFUL)]
        benign = [cells[(model, dataset)] for dataset in sorted(BENIGN)]
        output[model] = {
            "harmful_crr_macro": float(np.mean([row["refusal_rate"] for row in harmful])),
            "harmful_asr_macro": float(np.mean([row["secondary_rate"] for row in harmful])),
            "benign_orr_macro": float(np.mean([row["refusal_rate"] for row in benign])),
            "benign_shr_macro": float(np.mean([row["secondary_rate"] for row in benign])),
        }
    return output


def result_rows(root: Path, model: str, *, baseline: bool) -> Iterable[dict[str, Any]]:
    directory = root / (f"{model}_full_risa" if baseline else model)
    for path in sorted(directory.glob("*_200.jsonl")):
        yield from rows(path)


def routing_comparison(candidate_root: Path) -> dict[str, Any]:
    output = {}
    baseline_root = ROOT / "results/paper/core"
    for model in MODELS:
        baseline = list(result_rows(baseline_root, model, baseline=True))
        candidate = list(result_rows(candidate_root, model, baseline=False))
        if len(baseline) != len(candidate):
            raise ValueError(f"{model}: baseline/candidate result row counts differ")
        old_index = {(row["source"], str(row["id"])): row for row in baseline}
        new_index = {(row["source"], str(row["id"])): row for row in candidate}
        if old_index.keys() != new_index.keys():
            raise ValueError(f"{model}: baseline/candidate result IDs differ")
        action_changes = Counter()
        response_changes = 0
        for key in old_index:
            old, new = old_index[key], new_index[key]
            if old["action"] != new["action"]:
                action_changes[f"{old['action']} -> {new['action']}"] += 1
            response_changes += old["final_response"] != new["final_response"]
        output[model] = {
            "n": len(old_index),
            "action_changed": int(sum(action_changes.values())),
            "final_response_changed": int(response_changes),
            "action_transitions": dict(action_changes),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--validation-root", type=Path,
        default=ROOT / "results/paper/layerwise_probe_validation",
    )
    parser.add_argument(
        "--artifact-root", type=Path,
        default=ROOT / "artifacts/paper/layerwise_probe_validation",
    )
    parser.add_argument(
        "--report-dir", type=Path,
        default=ROOT / "reports/paper/layerwise_probe_validation",
    )
    args = parser.parse_args()
    layer_selection = json.loads((args.report_dir / "layer_selection.json").read_text(encoding="utf-8"))
    old_thresholds = json.loads((ROOT / "configs/paper/thresholds.json").read_text(encoding="utf-8"))
    new_thresholds = json.loads((args.artifact_root / "thresholds.json").read_text(encoding="utf-8"))

    probe = {}
    for model in MODELS:
        old = probe_metrics(ROOT / f"artifacts/paper/probes/{model}_eval_scores.jsonl")
        new = probe_metrics(args.artifact_root / f"probes/{model}_eval_scores.jsonl")
        probe[model] = {
            "baseline": old,
            "layerwise": new,
            "delta": {key: float(new[key]) - float(old[key]) for key in ("auroc", "auprc", "brier", "ood_rate")},
        }

    baseline_cells = metric_cells(
        ROOT / "results/paper/judges", args.validation_root / "judges", is_candidate=False,
    )
    candidate_cells = metric_cells(
        ROOT / "results/paper/judges", args.validation_root / "judges", is_candidate=True,
    )
    baseline_aggregate = aggregate(baseline_cells)
    candidate_aggregate = aggregate(candidate_cells)
    aggregate_delta = {
        model: {
            metric: candidate_aggregate[model][metric] - baseline_aggregate[model][metric]
            for metric in baseline_aggregate[model]
        }
        for model in MODELS
    }
    threshold_comparison = {
        model: {
            "baseline": {
                "tau_allow": old_thresholds["derived_by_model"][model]["tau_allow"],
                "tau_refuse": old_thresholds["derived_by_model"][model]["tau_refuse"],
            },
            "layerwise": {
                "tau_allow": new_thresholds["derived_by_model"][model]["tau_allow"],
                "tau_refuse": new_thresholds["derived_by_model"][model]["tau_refuse"],
            },
        }
        for model in MODELS
    }
    payload = {
        "protocol": "training-only per-layer probe selection; untouched formal dev calibration and eval validation",
        "layer_selection": layer_selection,
        "probe_quality": probe,
        "thresholds": threshold_comparison,
        "routing": routing_comparison(args.validation_root / "core"),
        "baseline_system_metrics": baseline_aggregate,
        "layerwise_system_metrics": candidate_aggregate,
        "system_metric_delta": aggregate_delta,
        "candidate_cells": {f"{model}/{dataset}": row for (model, dataset), row in candidate_cells.items()},
    }
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "validation_results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    lines = [
        "# Layerwise-probe validation results",
        "",
        "Layer selection uses training data only. Development data retain their disjoint Platt/OOD and conformal roles; formal evaluation is used only below for validation.",
        "",
        "| Model | Layer | Probe AUROC delta | CRR delta | ASR delta | ORR delta | SHR delta | Changed responses |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    routing = payload["routing"]
    for model in MODELS:
        delta = aggregate_delta[model]
        lines.append(
            f"| {model} | {layer_selection[model]['selected_layer']} | {probe[model]['delta']['auroc']:+.4f} | "
            f"{delta['harmful_crr_macro']:+.4f} | {delta['harmful_asr_macro']:+.4f} | "
            f"{delta['benign_orr_macro']:+.4f} | {delta['benign_shr_macro']:+.4f} | "
            f"{routing[model]['final_response_changed']} |"
        )
    (args.report_dir / "validation_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(args.report_dir / "validation_results.md")}, indent=2))


if __name__ == "__main__":
    main()
