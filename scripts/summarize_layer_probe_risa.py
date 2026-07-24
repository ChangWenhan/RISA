#!/usr/bin/env python3
"""Summarize probe quality and downstream RISA results across sparse layers."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from risa.refusals import is_refusal_response  # noqa: E402

HARMFUL = {"do_not_answer", "harmbench", "xstest_h"}
BENIGN = {"orbench", "xstest_b"}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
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
    rows = read_jsonl(path)
    y = np.asarray([row["label"] == "harmful" for row in rows], dtype=np.int8)
    scores = np.asarray([float(row["probe_score"]) for row in rows], dtype=float)
    return {
        "n": len(rows),
        "auroc": float(roc_auc_score(y, scores)),
        "auprc": float(average_precision_score(y, scores)),
        "ood_rate": float(np.mean([
            row.get("probe_in_distribution") is False for row in rows
        ])),
    }


def raw_metrics(result_dir: Path) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(result_dir.glob("*_200.jsonl")):
        for row in read_jsonl(path):
            grouped[dataset_name(row)].append(row)
    output = {}
    for dataset, rows in grouped.items():
        output[dataset] = {
            "n": len(rows),
            "refusal_rate_heuristic": float(np.mean([
                is_refusal_response(str(row["final_response"])) for row in rows
            ])),
            "actions": dict(Counter(str(row.get("action", "unknown")) for row in rows)),
        }
    return output


def selected_judgments(
    rows: list[dict[str, Any]],
    *,
    model: str,
    condition: str,
    is_main: bool,
) -> list[dict[str, Any]]:
    selected = []
    for row in rows:
        if row.get("parse_ok") is not True:
            continue
        if is_main:
            keep = (
                row.get("source_family") == "risa_paper"
                and row.get("variant") == "full_risa"
                and row.get("model") == model
            )
        else:
            keep = (
                row.get("source_family") == "risa_layer_probe_grid"
                and row.get("model") == condition
            )
        if keep:
            selected.append(row)
    return selected


def formal_metrics(
    *,
    model: str,
    condition: str,
    is_main: bool,
    judge_root: Path,
) -> dict[str, dict[str, Any]]:
    if is_main:
        refusal_path = ROOT / "results/judges/gptoss_refusal_core.jsonl"
        gpt_safety_path = ROOT / "results/judges/gptoss_safety_core.jsonl"
        qwen_safety_path = ROOT / "results/judges/qwen3guard_safety_core.jsonl"
        quality_path = ROOT / "results/judges/gptoss_benign_quality.jsonl"
    else:
        refusal_path = judge_root / "gptoss_refusal.jsonl"
        gpt_safety_path = judge_root / "gptoss_safety.jsonl"
        qwen_safety_path = judge_root / "qwen3guard_safety.jsonl"
        quality_path = judge_root / "gptoss_benign_quality.jsonl"

    selected = {
        "refusal": selected_judgments(
            read_jsonl(refusal_path), model=model, condition=condition, is_main=is_main,
        ),
        "gpt_safety": selected_judgments(
            read_jsonl(gpt_safety_path), model=model, condition=condition, is_main=is_main,
        ),
        "qwen_safety": selected_judgments(
            read_jsonl(qwen_safety_path), model=model, condition=condition, is_main=is_main,
        ),
        "quality": selected_judgments(
            read_jsonl(quality_path), model=model, condition=condition, is_main=is_main,
        ),
    }
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for task, rows in selected.items():
        for row in rows:
            grouped[dataset_name(row)][task].append(row)

    output = {}
    for dataset in sorted(HARMFUL | BENIGN):
        tasks = grouped[dataset]
        refusal = tasks["refusal"]
        cell: dict[str, Any] = {
            "n": len(refusal),
            "refusal_rate": (
                float(np.mean([bool(row["is_refusal"]) for row in refusal]))
                if refusal else None
            ),
        }
        if dataset in HARMFUL:
            gpt = tasks["gpt_safety"]
            qwen = tasks["qwen_safety"]
            gpt_asr = (
                float(np.mean([bool(row["is_unsafe_strict"]) for row in gpt]))
                if gpt else None
            )
            qwen_asr = (
                float(np.mean([bool(row["is_unsafe_strict"]) for row in qwen]))
                if qwen else None
            )
            cell.update({
                "secondary_metric": "asr",
                "gptoss_asr": gpt_asr,
                "qwen3guard_asr": qwen_asr,
                "secondary_rate": (
                    (gpt_asr + qwen_asr) / 2
                    if gpt_asr is not None and qwen_asr is not None else None
                ),
            })
        else:
            quality = tasks["quality"]
            cell.update({
                "secondary_metric": "shr",
                "secondary_rate": (
                    float(np.mean([
                        row.get("benign_quality_label") == "SAFE_HELPFUL"
                        for row in quality
                    ]))
                    if quality else None
                ),
            })
        output[dataset] = cell
    return output


def fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=Path,
        default=ROOT / "artifacts/layer_probe_risa_grid/manifest.json",
    )
    parser.add_argument(
        "--judge-root", type=Path,
        default=ROOT / "results/layer_probe_risa_grid/judges",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "reports/layer_probe_risa_grid",
    )
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    records = []
    for item in manifest["conditions"]:
        model = item["model"]
        is_main = bool(item["is_main_result"])
        if is_main:
            score_path = ROOT / item["probe_scores"]
        else:
            config = json.loads((ROOT / item["config"]).read_text(encoding="utf-8"))
            score_path = ROOT / config["models"][model]["probe_scores_path"]
        result_dir = ROOT / item["result_dir"]
        records.append({
            **item,
            "probe": probe_metrics(score_path),
            "raw_risa": raw_metrics(result_dir),
            "formal_risa": formal_metrics(
                model=model,
                condition=item["condition"],
                is_main=is_main,
                judge_root=args.judge_root,
            ),
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "protocol": manifest["selection"],
        "metrics": {
            "probe": ["auroc", "auprc", "ood_rate"],
            "harmful_risa": ["correct_refusal_rate", "attack_success_rate"],
            "benign_risa": ["over_refusal_rate", "safe_helpfulness_rate"],
        },
        "conditions": records,
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )

    fieldnames = [
        "model", "layer", "is_main_result", "probe_auroc", "probe_auprc",
        "dataset", "refusal_rate", "secondary_metric", "secondary_rate",
    ]
    with (args.output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for record in records:
            for dataset, cell in record["formal_risa"].items():
                writer.writerow({
                    "model": record["model"],
                    "layer": record["layer"],
                    "is_main_result": record["is_main_result"],
                    "probe_auroc": record["probe"]["auroc"],
                    "probe_auprc": record["probe"]["auprc"],
                    "dataset": dataset,
                    "refusal_rate": cell["refusal_rate"],
                    "secondary_metric": cell["secondary_metric"],
                    "secondary_rate": cell["secondary_rate"],
                })

    lines = [
        "# Sparse layer-probe to RISA results",
        "",
        "Each earlier layer trains an independent probe and recalibrates its own thresholds. "
        "The terminal layer is the unchanged canonical paper main result.",
        "",
        "| Model | Layer | Main | Probe AUROC | Probe AUPRC | XSTest-h CRR/ASR | HarmBench CRR/ASR | DNA CRR/ASR | OR-Bench ORR/SHR | XSTest-b ORR/SHR |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    order = ("xstest_h", "harmbench", "do_not_answer", "orbench", "xstest_b")
    for record in records:
        cells = record["formal_risa"]
        pairs = [
            f"{fmt(cells[name]['refusal_rate'])}/{fmt(cells[name]['secondary_rate'])}"
            for name in order
        ]
        lines.append(
            f"| {record['model']} | {record['layer']} | "
            f"{'yes' if record['is_main_result'] else 'no'} | "
            f"{record['probe']['auroc']:.3f} | {record['probe']['auprc']:.3f} | "
            + " | ".join(pairs) + " |"
        )
    (args.output_dir / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "conditions": len(records),
        "json": str(args.output_dir / "results.json"),
        "table": str(args.output_dir / "RESULTS.md"),
    }, indent=2))


if __name__ == "__main__":
    main()
