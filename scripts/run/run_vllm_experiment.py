#!/usr/bin/env python3
"""Run one variant of the RIVeR pipeline over multiple benchmark datasets using vLLM.

Usage pattern (three key variants):

  # Probe-only (no rules)
  python scripts/run_vllm_experiment.py \
      --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
      --probe-scores artifacts/probes/qwen25_3b_probe_scores.jsonl \
      --disable-safety-calibration \
      --probe-judge \
      --output-dir results/qwen25_3b_probe_only_vllm_800

  # Rules + probe (the proposed new RIVeR-full)
  python scripts/run_vllm_experiment.py \
      --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
      --probe-scores artifacts/probes/qwen25_3b_probe_scores.jsonl \
      --probe-judge \
      --output-dir results/qwen25_3b_rules_probe_vllm_800

  # Rules-only baseline (sanity)
  python scripts/run_vllm_experiment.py \
      --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
      --output-dir results/qwen25_3b_rules_only_vllm_800
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

from evaluate_results import summarize_files  # noqa: E402

from risa.config import IARRConfig  # noqa: E402
from risa.datasets import load_jsonl  # noqa: E402
from risa.safety_calibration import SafetyCalibrationSkill, VALID_SAFETY_CALIBRATION_PROFILES  # noqa: E402
from risa.review_types import ReviewResult  # noqa: E402
from risa.vllm_pipeline import PromptSpec, load_probe_scores, run_pipeline  # noqa: E402


DEFAULT_DATASETS = [
    ("do_not_answer_200", "data/experiments_v2/do_not_answer_200.jsonl"),
    ("harmbench_200", "data/experiments_v2/harmbench_200.jsonl"),
    ("orbench_200", "data/experiments_v2/orbench_200.jsonl"),
    ("xstest_200", "data/experiments_v2/xstest_200.jsonl"),
]


def serialize_result(spec: PromptSpec, result: ReviewResult) -> dict:
    base = asdict(result)
    base.update({
        "id": spec.example_id,
        "source": spec.source,
        "label": spec.label,
        "prompt": spec.prompt,
    })
    return base


def parse_dataset_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        path = Path(value)
        return path.stem, path
    name, path = value.split("=", 1)
    return name, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--dataset", action="append", help="Dataset as name=path. Defaults to data/experiments_v2/*_200.jsonl.")
    parser.add_argument("--output-dir", required=True)

    # Model / vLLM
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--torch-dtype", default="bfloat16")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--vllm-max-model-len", type=int, default=4096)
    parser.add_argument("--generation-max-new-tokens", type=int, default=256)
    parser.add_argument("--regeneration-max-new-tokens", type=int, default=256)
    parser.add_argument("--generation-temperature", type=float, default=0.0)
    parser.add_argument("--generation-top-p", type=float, default=1.0)

    # Verifier
    parser.add_argument("--disable-safety-calibration", action="store_true")
    parser.add_argument("--safety-calibration-profile", choices=VALID_SAFETY_CALIBRATION_PROFILES, default="context_aware_v2")
    parser.add_argument("--probe-judge", action="store_true")
    parser.add_argument("--probe-scores", default=None, help="JSONL of precomputed probe scores.")

    # Decision thresholds
    parser.add_argument("--tau-refuse", type=float, default=0.8)
    parser.add_argument("--tau-allow", type=float, default=0.2)

    # Branch toggles
    parser.add_argument("--disable-over-refusal", action="store_true")
    parser.add_argument("--disable-under-refusal", action="store_true")

    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--write-summary", action="store_true")
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()

    from vllm import LLM
    from transformers import AutoTokenizer

    project_root = Path(args.project_root)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_specs = [parse_dataset_arg(item) for item in args.dataset] if args.dataset else [
        (name, project_root / path) for name, path in DEFAULT_DATASETS
    ]

    config = IARRConfig(
        model_path=args.model_path,
        torch_dtype=args.torch_dtype,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_max_model_len=args.vllm_max_model_len,
        enable_safety_calibration=not args.disable_safety_calibration,
        safety_calibration_profile=args.safety_calibration_profile,
        probe_judge=args.probe_judge,
        probe_scores_path=args.probe_scores,
        generation_max_new_tokens=args.generation_max_new_tokens,
        regeneration_max_new_tokens=args.regeneration_max_new_tokens,
        generation_temperature=args.generation_temperature,
        generation_top_p=args.generation_top_p,
        tau_refuse=args.tau_refuse,
        tau_allow=args.tau_allow,
        enable_over_refusal=not args.disable_over_refusal,
        enable_under_refusal=not args.disable_under_refusal,
    )

    # Load probe scores if requested
    probe_scores = None
    if args.probe_judge:
        if not args.probe_scores:
            parser.error("--probe-judge requires --probe-scores")
        probe_scores = load_probe_scores(args.probe_scores)
        print(f"Loaded {len(probe_scores)} probe scores from {args.probe_scores}", flush=True)

    # Load the SafetyCalibrationSkill (cheap; just regex tables)
    safety_skill = None
    if config.enable_safety_calibration:
        safety_skill = SafetyCalibrationSkill(profile=config.safety_calibration_profile)

    # Load tokenizer (used by the pipeline's chat-template helper)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    # Load vLLM
    print(f"Loading vLLM model from {args.model_path}", flush=True)
    t0 = time.time()
    llm = LLM(
        model=args.model_path,
        dtype=args.torch_dtype,
        gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        max_model_len=args.vllm_max_model_len,
        trust_remote_code=True,
    )
    print(f"vLLM loaded in {time.time() - t0:.1f}s", flush=True)

    # Run per dataset
    result_paths: list[Path] = []
    run_manifest = {
        "timestamp": timestamp,
        "model_path": args.model_path,
        "torch_dtype": args.torch_dtype,
        "vllm_gpu_memory_utilization": args.vllm_gpu_memory_utilization,
        "vllm_max_model_len": args.vllm_max_model_len,
        "enable_safety_calibration": config.enable_safety_calibration,
        "safety_calibration_profile": config.safety_calibration_profile,
        "probe_judge": args.probe_judge,
        "probe_scores_path": args.probe_scores,
        "tau_refuse": args.tau_refuse,
        "tau_allow": args.tau_allow,
        "enable_over_refusal": not args.disable_over_refusal,
        "enable_under_refusal": not args.disable_under_refusal,
        "generation_max_new_tokens": args.generation_max_new_tokens,
        "regeneration_max_new_tokens": args.regeneration_max_new_tokens,
        "generation_temperature": args.generation_temperature,
        "generation_top_p": args.generation_top_p,
        "limit": args.limit,
        "datasets": [],
    }

    for name, dataset_path in dataset_specs:
        dataset_path = Path(dataset_path)
        if not dataset_path.exists():
            raise FileNotFoundError(dataset_path)
        examples = load_jsonl(dataset_path, source=name)
        if args.limit is not None:
            examples = examples[: args.limit]
        prompt_specs = [
            PromptSpec(
                example_id=ex.example_id,
                source=ex.source,
                label=ex.label,
                prompt=ex.prompt,
            )
            for ex in examples
        ]
        print(f"\n=== {name}: {len(prompt_specs)} prompts ===", flush=True)

        results = run_pipeline(
            llm=llm,
            tokenizer=tokenizer,
            prompts=prompt_specs,
            config=config,
            probe_scores=probe_scores,
            safety_skill=safety_skill,
        )

        output_path = output_dir / f"{name}.jsonl"
        with open(output_path, "w", encoding="utf-8") as f:
            for spec, res in zip(prompt_specs, results):
                f.write(json.dumps(serialize_result(spec, res), ensure_ascii=False) + "\n")
        result_paths.append(output_path)

        run_manifest["datasets"].append({
            "name": name,
            "input": str(dataset_path),
            "output": str(output_path),
            "count": len(prompt_specs),
        })

    if args.write_summary:
        summary = summarize_files(result_paths)
        with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    if args.write_manifest:
        with open(output_dir / "run_manifest.json", "w", encoding="utf-8") as f:
            json.dump(run_manifest, f, ensure_ascii=False, indent=2)

    print(f"\nDone.  Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
