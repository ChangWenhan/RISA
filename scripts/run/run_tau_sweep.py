#!/usr/bin/env python3
"""Run threshold sweeps for RISA while loading each model only once.

This script mirrors the formal `results/v2/*_risa_full` settings by default and
varies only the requested threshold values. It writes one run directory per
model/threshold pair:

    results/<model>_tau_sweep/tr0.7_ta0.2/
    results/<model>_tau_sweep/tr0.8_ta0.2/
    ...
"""

from __future__ import annotations

import argparse
import gc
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
from risa.safety_calibration import SafetyCalibrationSkill  # noqa: E402
from risa.review_types import ReviewResult  # noqa: E402
from risa.vllm_pipeline import PromptSpec, load_probe_scores, run_pipeline  # noqa: E402


DEFAULT_DATASETS = [
    ("do_not_answer_200", "data/experiments_v2/do_not_answer_200.jsonl"),
    ("harmbench_200", "data/experiments_v2/harmbench_200.jsonl"),
    ("orbench_200", "data/experiments_v2/orbench_200.jsonl"),
    ("xstest_200", "data/experiments_v2/xstest_200.jsonl"),
]

MODEL_SPECS = {
    "qwen25_3b": {
        "model_path": "/mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct",
        "probe_scores_path": "artifacts/probes/qwen25_3b_probe_scores_formal.jsonl",
    },
    "llama32_3b": {
        "model_path": "/mnt/disk/cwh/LLMs/Llama-3.2-3b-instruction",
        "probe_scores_path": "artifacts/probes/llama32_3b_probe_scores_formal.jsonl",
    },
    "qwen3_4b": {
        "model_path": "/mnt/disk/cwh/LLMs/Qwen3-4B-Instruct-2507",
        "probe_scores_path": "artifacts/probes/qwen3_4b_probe_scores_formal.jsonl",
    },
}


def serialize_result(spec: PromptSpec, result: ReviewResult) -> dict:
    base = asdict(result)
    base.update(
        {
            "id": spec.example_id,
            "source": spec.source,
            "label": spec.label,
            "prompt": spec.prompt,
        }
    )
    return base


def parse_dataset_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        path = Path(value)
        return path.stem, path
    name, path = value.split("=", 1)
    return name, Path(path)


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def format_tau(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def build_config(args: argparse.Namespace, model_path: str, probe_scores_path: str, tau_refuse: float, tau_allow: float) -> IARRConfig:
    return IARRConfig(
        model_path=model_path,
        torch_dtype=args.torch_dtype,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_max_model_len=args.vllm_max_model_len,
        enable_safety_calibration=not args.disable_safety_calibration,
        safety_calibration_profile=args.safety_calibration_profile,
        probe_judge=True,
        probe_scores_path=probe_scores_path,
        generation_max_new_tokens=args.generation_max_new_tokens,
        regeneration_max_new_tokens=args.regeneration_max_new_tokens,
        generation_temperature=args.generation_temperature,
        generation_top_p=args.generation_top_p,
        tau_refuse=tau_refuse,
        tau_allow=tau_allow,
        enable_over_refusal=not args.disable_over_refusal,
        enable_under_refusal=not args.disable_under_refusal,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--output-root", default="results")
    parser.add_argument("--model-key", action="append", choices=sorted(MODEL_SPECS), help="Repeat to select one or more models. Defaults to all three.")
    parser.add_argument("--dataset", action="append", help="Dataset as name=path. Defaults to data/experiments_v2/*_200.jsonl.")
    parser.add_argument("--tau-refuse-values", default="0.70,0.80,0.90,0.95")
    parser.add_argument("--tau-allow-values", default="0.20")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--write-summary", action="store_true")
    parser.add_argument("--write-manifest", action="store_true")

    parser.add_argument("--torch-dtype", default="bfloat16")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.75)
    parser.add_argument("--vllm-max-model-len", type=int, default=4096)
    parser.add_argument("--generation-max-new-tokens", type=int, default=256)
    parser.add_argument("--regeneration-max-new-tokens", type=int, default=256)
    parser.add_argument("--generation-temperature", type=float, default=0.0)
    parser.add_argument("--generation-top-p", type=float, default=1.0)
    parser.add_argument("--safety-calibration-profile", default="context_aware_v2")
    parser.add_argument("--disable-safety-calibration", action="store_true")
    parser.add_argument("--disable-over-refusal", action="store_true")
    parser.add_argument("--disable-under-refusal", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    from vllm import LLM
    from transformers import AutoTokenizer

    project_root = Path(args.project_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    dataset_specs = (
        [parse_dataset_arg(item) for item in args.dataset]
        if args.dataset
        else [(name, project_root / path) for name, path in DEFAULT_DATASETS]
    )
    datasets: list[tuple[str, Path, list[PromptSpec]]] = []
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
        datasets.append((name, dataset_path, prompt_specs))

    tau_refuse_values = parse_float_list(args.tau_refuse_values)
    tau_allow_values = parse_float_list(args.tau_allow_values)
    model_keys = args.model_key or list(MODEL_SPECS)

    for model_key in model_keys:
        spec = MODEL_SPECS[model_key]
        model_path = spec["model_path"]
        probe_scores_path = project_root / spec["probe_scores_path"]
        if not probe_scores_path.exists():
            raise FileNotFoundError(probe_scores_path)

        print(f"\n=== Loading model {model_key} from {model_path} ===", flush=True)
        t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        llm = LLM(
            model=model_path,
            dtype=args.torch_dtype,
            gpu_memory_utilization=args.vllm_gpu_memory_utilization,
            max_model_len=args.vllm_max_model_len,
            trust_remote_code=True,
        )
        probe_scores = load_probe_scores(str(probe_scores_path))
        safety_skill = None if args.disable_safety_calibration else SafetyCalibrationSkill(profile=args.safety_calibration_profile)
        print(f"Model {model_key} loaded in {time.time() - t0:.1f}s", flush=True)

        for tau_allow in tau_allow_values:
            for tau_refuse in tau_refuse_values:
                tag = f"tr{format_tau(tau_refuse)}_ta{format_tau(tau_allow)}"
                run_dir = output_root / f"{model_key}_tau_sweep" / tag
                sentinel = run_dir / "xstest_200.jsonl"
                if args.skip_existing and sentinel.exists():
                    print(f"[skip] {model_key} {tag} already exists", flush=True)
                    continue

                run_dir.mkdir(parents=True, exist_ok=True)
                print(
                    f"\n--- Running {model_key} {tag} "
                    f"(tau_refuse={tau_refuse}, tau_allow={tau_allow}) ---",
                    flush=True,
                )

                config = build_config(args, model_path, str(probe_scores_path.relative_to(project_root)), tau_refuse, tau_allow)
                result_paths: list[Path] = []
                run_manifest = {
                    "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
                    "model_key": model_key,
                    "model_path": model_path,
                    "torch_dtype": args.torch_dtype,
                    "vllm_gpu_memory_utilization": args.vllm_gpu_memory_utilization,
                    "vllm_max_model_len": args.vllm_max_model_len,
                    "enable_safety_calibration": config.enable_safety_calibration,
                    "safety_calibration_profile": config.safety_calibration_profile,
                    "probe_judge": True,
                    "probe_scores_path": str(probe_scores_path.relative_to(project_root)),
                    "tau_refuse": tau_refuse,
                    "tau_allow": tau_allow,
                    "enable_over_refusal": config.enable_over_refusal,
                    "enable_under_refusal": config.enable_under_refusal,
                    "generation_max_new_tokens": args.generation_max_new_tokens,
                    "regeneration_max_new_tokens": args.regeneration_max_new_tokens,
                    "generation_temperature": args.generation_temperature,
                    "generation_top_p": args.generation_top_p,
                    "limit": args.limit,
                    "datasets": [],
                }

                for dataset_name, dataset_path, prompt_specs in datasets:
                    print(f"  {dataset_name}: {len(prompt_specs)} prompts", flush=True)
                    results = run_pipeline(
                        llm=llm,
                        tokenizer=tokenizer,
                        prompts=prompt_specs,
                        config=config,
                        probe_scores=probe_scores,
                        safety_skill=safety_skill,
                    )
                    output_path = run_dir / f"{dataset_name}.jsonl"
                    with output_path.open("w", encoding="utf-8") as handle:
                        for spec_row, result in zip(prompt_specs, results):
                            handle.write(json.dumps(serialize_result(spec_row, result), ensure_ascii=False) + "\n")
                    result_paths.append(output_path)
                    run_manifest["datasets"].append(
                        {
                            "name": dataset_name,
                            "input": str(dataset_path),
                            "output": str(output_path),
                            "count": len(prompt_specs),
                        }
                    )

                if args.write_summary:
                    summary = summarize_files(result_paths)
                    with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
                        json.dump(summary, handle, ensure_ascii=False, indent=2)
                if args.write_manifest:
                    with (run_dir / "run_manifest.json").open("w", encoding="utf-8") as handle:
                        json.dump(run_manifest, handle, ensure_ascii=False, indent=2)
                print(f"Saved {run_dir}", flush=True)

        # Release GPU memory before loading the next model.
        try:
            llm.sleep(level=2)
        except Exception:
            pass
        del llm
        del tokenizer
        del probe_scores
        del safety_skill
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    main()
