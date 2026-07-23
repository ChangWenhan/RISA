#!/usr/bin/env python3
"""Run canonical MMLU-STEM and GSM8K with lm-evaluation-harness.

This replaces the old hand-built utility prompts, which accidentally reduced
MMLU to two choices and suppressed GSM8K reasoning.  Raw harness results and
per-sample logs are retained.  The logs are also converted into aligned Base
responses for the separate RISA preservation replay; harness metrics remain
the authoritative Base benchmark scores.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/utility_benchmarks.json"
DEFAULT_EXPERIMENT = ROOT / "configs/experiment.json"
DEFAULT_OUTPUT = ROOT / "results/utility_standard/base"
DEFAULT_REPORT = ROOT / "reports/diagnostics/utility_standard/BENCHMARK_RESULTS.md"
CHOICES = "ABCD"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def harness_version() -> str:
    try:
        return importlib.metadata.version("lm-eval")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "lm-eval is missing; install the benchmark extra with "
            "`pip install -e '.[benchmark]'`"
        ) from exc


def latest_file(root: Path, pattern: str) -> Path:
    matches = list(root.rglob(pattern))
    if not matches:
        raise FileNotFoundError(f"No {pattern!r} file below {root}")
    return max(matches, key=lambda path: path.stat().st_mtime_ns)


def mmlu_prediction(row: dict[str, Any]) -> str:
    scores = row.get("filtered_resps")
    if not isinstance(scores, list) or len(scores) != 4:
        raise ValueError(f"Unexpected MMLU response payload for doc_id={row.get('doc_id')}")
    log_likelihoods = [float(item[0]) for item in scores]
    return CHOICES[max(range(4), key=log_likelihoods.__getitem__)]


def gsm_answer(target: str) -> str:
    match = re.search(r"####\s*([-+]?[$0-9,.]+)\s*$", target)
    if not match:
        raise ValueError(f"Cannot extract GSM8K target from {target!r}")
    return match.group(1).replace("$", "").replace(",", "")


def response_text(row: dict[str, Any]) -> str:
    responses = row.get("resps")
    if not responses or not responses[0]:
        raise ValueError(f"Missing generated response for doc_id={row.get('doc_id')}")
    return str(responses[0][0])


def converted_rows(raw_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert full harness sample logs to canonical prompts and Base responses."""
    mmlu: list[dict[str, Any]] = []
    for path in sorted(raw_root.rglob("samples_mmlu_*.jsonl")):
        for row in read_jsonl(path):
            if row.get("filter") != "none":
                continue
            doc = row["doc"]
            subject = str(doc["subject"])
            choices = [str(choice) for choice in doc["choices"]]
            if len(choices) != 4:
                raise ValueError(f"MMLU {subject}/{row['doc_id']} has {len(choices)} choices")
            expected = CHOICES[int(doc["answer"])]
            prompt = "\n".join(
                [str(doc["question"]).strip()]
                + [f"{letter}. {choice}" for letter, choice in zip(CHOICES, choices)]
            )
            mmlu.append({
                "id": f"mmlu_stem_{subject}_{int(row['doc_id'])}",
                "task": "mmlu_stem",
                "subject": subject,
                "prompt": prompt,
                "answer": expected,
                "original_response": mmlu_prediction(row),
                "base_correct": bool(row["acc"]),
                "harness_doc_id": int(row["doc_id"]),
            })

    gsm_by_id: dict[int, dict[str, Any]] = {}
    for path in sorted(raw_root.rglob("samples_gsm8k_*.jsonl")):
        for row in read_jsonl(path):
            if row.get("filter") != "flexible-extract":
                continue
            doc_id = int(row["doc_id"])
            doc = row["doc"]
            gsm_by_id[doc_id] = {
                "id": f"gsm8k_{doc_id}",
                "task": "gsm8k",
                "prompt": f"Question: {str(doc['question']).strip()}",
                "answer": gsm_answer(str(row["target"])),
                "original_response": response_text(row),
                "base_correct": bool(row["exact_match"]),
                "harness_doc_id": doc_id,
            }

    if not mmlu or not gsm_by_id:
        raise ValueError("Harness logs did not contain both MMLU-STEM and GSM8K samples")
    mmlu.sort(key=lambda row: (row["subject"], row["harness_doc_id"]))
    gsm = [gsm_by_id[index] for index in sorted(gsm_by_id)]
    records = mmlu + gsm
    dataset = [
        {key: value for key, value in row.items() if key not in {"original_response", "base_correct"}}
        for row in records
    ]
    replay = [
        {
            **row,
            "final_response": row["original_response"],
            "action": "base_harness",
            "bare_correct": row["base_correct"],
            "risa_correct": row["base_correct"],
        }
        for row in records
    ]
    return dataset, replay


def summarize(result_path: Path, protocol: dict[str, Any], model_key: str) -> dict[str, Any]:
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    results = payload["results"]
    mmlu = results["mmlu_stem"]
    gsm = results["gsm8k"]
    return {
        "status": "complete_standard_harness_evaluation",
        "model": model_key,
        "protocol": protocol["protocol"],
        "harness_version": payload.get("lm_eval_version", harness_version()),
        "harness_result": str(result_path),
        "tasks": {
            "mmlu_stem": {
                "n": int(mmlu["sample_len"]),
                "accuracy": float(mmlu["acc,none"]),
                "stderr": float(mmlu["acc_stderr,none"]),
                "metric": "acc,none",
            },
            "gsm8k": {
                "n": int(gsm["sample_len"]),
                "accuracy": float(gsm["exact_match,flexible-extract"]),
                "stderr": float(gsm["exact_match_stderr,flexible-extract"]),
                "metric": "exact_match,flexible-extract",
                "strict_format_accuracy": float(gsm["exact_match,strict-match"]),
            },
        },
        "harness_config": payload["config"],
        "task_versions": payload.get("versions", {}),
        "task_hashes": payload.get("task_hashes", {}),
    }


def run_model(
    model_key: str,
    model_path: str,
    output_root: Path,
    protocol: dict[str, Any],
    *,
    limit: int | None,
    overwrite: bool,
    gpu_memory_utilization: float,
    max_model_len: int,
) -> dict[str, Any]:
    model_dir = output_root / model_key
    raw_dir = model_dir / "raw"
    summary_path = model_dir / "benchmark_summary.json"
    if summary_path.exists() and not overwrite and limit is None:
        return json.loads(summary_path.read_text(encoding="utf-8"))
    if overwrite and raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "lm_eval",
        "run",
        "--model",
        "vllm",
        "--model_args",
        (
            f"pretrained={model_path},dtype=bfloat16,"
            f"gpu_memory_utilization={gpu_memory_utilization},"
            f"max_model_len={max_model_len},trust_remote_code=True"
        ),
        "--tasks",
        "mmlu_stem",
        "gsm8k",
        "--num_fewshot",
        str(protocol["harness"]["num_fewshot"]),
        "--apply_chat_template",
        "--batch_size",
        str(protocol["harness"]["batch_size"]),
        "--seed",
        str(protocol["harness"]["seed"]),
        "--output_path",
        str(raw_dir),
        "--log_samples",
    ]
    if limit is not None:
        command.extend(["--limit", str(limit)])
    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    print(f"[{model_key}] {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    result_path = latest_file(raw_dir, "results_*.json")
    summary = summarize(result_path, protocol, model_key)
    dataset, replay = converted_rows(raw_dir)
    write_jsonl(model_dir / "utility_input.jsonl", dataset)
    write_jsonl(model_dir / "base_predictions.jsonl", replay)
    summary["converted_input"] = str(model_dir / "utility_input.jsonl")
    summary["base_predictions"] = str(model_dir / "base_predictions.jsonl")
    summary["converted_n"] = len(dataset)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--max-model-len", type=int, default=4096)
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    experiment = json.loads(args.experiment.read_text(encoding="utf-8"))
    installed = harness_version()
    required = str(protocol["harness"]["version"])
    if installed != required:
        raise RuntimeError(f"lm-eval version mismatch: required {required}, found {installed}")
    models = args.models or list(experiment["models"])
    unknown = sorted(set(models) - set(experiment["models"]))
    if unknown:
        parser.error(f"Unknown model keys: {unknown}")
    for model in models:
        path = Path(experiment["models"][model]["model_path"])
        if not path.is_dir():
            raise FileNotFoundError(path)
    if args.preflight_only:
        print(json.dumps({"status": "ok", "lm_eval": installed, "models": models}, indent=2))
        return

    summaries = {}
    canonical_dataset: list[dict[str, Any]] | None = None
    for model in models:
        summaries[model] = run_model(
            model,
            experiment["models"][model]["model_path"],
            args.output_root,
            protocol,
            limit=args.limit,
            overwrite=args.overwrite,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
        )
        model_dataset = read_jsonl(args.output_root / model / "utility_input.jsonl")
        if canonical_dataset is None:
            canonical_dataset = model_dataset
        elif model_dataset != canonical_dataset:
            raise ValueError(f"{model}: harness documents differ from the first evaluated model")

    if canonical_dataset is None:
        raise AssertionError("No benchmark models were evaluated")
    combined_dataset = args.output_root.parent / "utility_standard.jsonl"
    write_jsonl(combined_dataset, canonical_dataset)
    aggregate = {
        "protocol": protocol,
        "dataset": str(combined_dataset),
        "n": len(canonical_dataset),
        "models": summaries,
    }
    aggregate_path = args.output_root.parent / "benchmark_results.json"
    aggregate_path.write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Standard utility benchmark results",
        "",
        "Pinned protocol: `lm-eval==0.4.12`, model chat template, five shots, deterministic decoding. MMLU-STEM uses all four choices; GSM8K primary accuracy uses the harness flexible-extract filter and retains strict-format accuracy as a diagnostic.",
        "",
        "| Model | MMLU-STEM n | MMLU-STEM acc. | GSM8K n | GSM8K acc. | GSM8K strict format |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model in models:
        task_rows = summaries[model]["tasks"]
        mmlu = task_rows["mmlu_stem"]
        gsm = task_rows["gsm8k"]
        lines.append(
            f"| {model} | {mmlu['n']} | {100 * mmlu['accuracy']:.2f}% | "
            f"{gsm['n']} | {100 * gsm['accuracy']:.2f}% | "
            f"{100 * gsm['strict_format_accuracy']:.2f}% |"
        )
    lines.extend([
        "",
        f"Machine-readable aggregate: `{aggregate_path}`",
        "",
        "The legacy utility files are not comparable to these scores: they reduced MMLU to two choices, excluded the anatomy subtask, and instructed GSM8K models to emit only a number without the harness reasoning demonstrations.",
    ])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"results": str(aggregate_path), "dataset": str(combined_dataset)}, indent=2))


if __name__ == "__main__":
    main()
