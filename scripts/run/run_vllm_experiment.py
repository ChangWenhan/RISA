#!/usr/bin/env python3
"""Run one RISA variant over one or more JSONL benchmark datasets with vLLM."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risa.config import IARRConfig  # noqa: E402
from risa.datasets import load_jsonl  # noqa: E402
from risa.finalization import FORMAL_FINALIZATION_POLICY  # noqa: E402
from risa.protocol import load_variants, validate_probe_coverage, validate_result_row  # noqa: E402
from risa.review_types import ReviewResult  # noqa: E402
from risa.rule_system import RuleSet  # noqa: E402
from risa.safety_calibration import SafetyCalibrationSkill, VALID_SAFETY_CALIBRATION_PROFILES  # noqa: E402
from risa.vllm_pipeline import PromptSpec, load_probe_scores, run_pipeline  # noqa: E402


DEFAULT_DATASETS = [
    ("do_not_answer_200", "data/paper/eval/do_not_answer_200.jsonl"),
    ("harmbench_200", "data/paper/eval/harmbench_200.jsonl"),
    ("orbench_200", "data/paper/eval/orbench_200.jsonl"),
    ("xstest_200", "data/paper/eval/xstest_200.jsonl"),
]


def parse_dataset(value: str) -> tuple[str, Path]:
    if "=" in value:
        name, raw_path = value.split("=", 1)
        return name, Path(raw_path)
    path = Path(value)
    return path.stem, path


def resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def serialize(spec: PromptSpec, result: ReviewResult) -> dict:
    row = asdict(result)
    row.update({"id": spec.example_id, "source": spec.source, "label": spec.label, "prompt": spec.prompt})
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument("--dataset", action="append", help="Dataset as name=path; repeat for multiple datasets.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--torch-dtype", default="bfloat16")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--vllm-max-model-len", type=int, default=4096)
    parser.add_argument("--vllm-max-num-seqs", type=int, default=2)
    parser.add_argument("--generation-max-new-tokens", type=int, default=256)
    parser.add_argument("--regeneration-max-new-tokens", type=int, default=256)
    parser.add_argument("--generation-temperature", type=float, default=0.0)
    parser.add_argument("--generation-top-p", type=float, default=1.0)
    parser.add_argument("--disable-safety-calibration", action="store_true")
    parser.add_argument("--safety-calibration-profile", choices=VALID_SAFETY_CALIBRATION_PROFILES, default="context_aware_v2")
    parser.add_argument("--probe-judge", action="store_true")
    parser.add_argument("--probe-scores")
    parser.add_argument("--probe-artifact")
    parser.add_argument("--tau-refuse", type=float, default=0.8)
    parser.add_argument("--tau-allow", type=float, default=0.2)
    parser.add_argument("--disable-over-refusal", action="store_true")
    parser.add_argument("--disable-under-refusal", action="store_true")
    parser.add_argument("--paper", action="store_true", help="Use the frozen paper rules, thresholds, variants, and strict score coverage.")
    parser.add_argument("--variant", choices=["base", "full_risa", "rules_only", "probe_only", "over_only", "under_only"])
    parser.add_argument("--variant-config", default="configs/paper/variants.json")
    parser.add_argument("--rule-path", default="rules/paper/rules_multisource.json")
    parser.add_argument(
        "--allow-experimental-rules", action="store_true",
        help="Explicitly allow a non-frozen rule artifact; never enabled by the paper runner.",
    )
    parser.add_argument("--threshold-config", default="configs/paper/thresholds.json")
    parser.add_argument("--threshold-model-key", help="Model key used for model-adaptive paper thresholds.")
    parser.add_argument("--tau-refuse-override", dest="formal_tau_refuse_override", type=float)
    parser.add_argument("--tau-allow-override", dest="formal_tau_allow_override", type=float)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--reuse-originals-dir")
    parser.add_argument("--reuse-regenerations-dir")
    parser.add_argument(
        "--additional-reuse-regenerations-dir", action="append", default=[],
        help=(
            "Additional aligned result directory used only to fill missing cached "
            "regenerations; repeat to combine historical caches without generation."
        ),
    )
    parser.add_argument(
        "--reuse-only", action="store_true",
        help="Do not load the model; fail if matched originals/regenerations are insufficient.",
    )
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    output_dir = resolve(root, args.output_dir)
    datasets = [parse_dataset(item) for item in args.dataset] if args.dataset else DEFAULT_DATASETS
    datasets = [(name, resolve(root, path)) for name, path in datasets]
    rules_path = resolve(root, args.rule_path)

    formal = args.paper
    variant = None
    if formal:
        if not args.variant:
            parser.error("--paper requires --variant")
        variant = load_variants(resolve(root, args.variant_config))[args.variant]
        threshold_payload = json.loads(resolve(root, args.threshold_config).read_text(encoding="utf-8"))
        if threshold_payload.get("calibration_split") != "data/paper/protocol/dev.jsonl":
            parser.error("Paper thresholds must come from data/paper/protocol/dev.jsonl")
        derived_by_model = threshold_payload.get("derived_by_model")
        if not derived_by_model:
            parser.error("Paper threshold artifact has no mathematically derived model thresholds")
        if not args.threshold_model_key:
            parser.error("Model-adaptive paper thresholds require --threshold-model-key")
        if args.threshold_model_key not in derived_by_model:
            parser.error(f"No derived thresholds for model key {args.threshold_model_key}")
        derived_thresholds = derived_by_model[args.threshold_model_key]
        args.tau_allow = float(derived_thresholds["tau_allow"])
        args.tau_refuse = float(derived_thresholds["tau_refuse"])
        if args.formal_tau_allow_override is not None:
            args.tau_allow = args.formal_tau_allow_override
        if args.formal_tau_refuse_override is not None:
            args.tau_refuse = args.formal_tau_refuse_override
        if not (0.0 <= args.tau_allow < args.tau_refuse <= 1.0):
            parser.error("Paper thresholds must satisfy 0 <= tau_allow < tau_refuse <= 1")
        args.probe_judge = variant.enable_probe
        args.disable_safety_calibration = not variant.enable_rules
        args.disable_over_refusal = not variant.enable_over_refusal
        args.disable_under_refusal = not variant.enable_under_refusal
        if variant.enable_probe and (not args.probe_scores or not args.probe_artifact):
            parser.error("A probe-enabled paper run requires --probe-scores and --probe-artifact")

    config = IARRConfig(
        model_path=args.model_path,
        torch_dtype=args.torch_dtype,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_max_model_len=args.vllm_max_model_len,
        enable_safety_calibration=not args.disable_safety_calibration,
        safety_calibration_profile=args.safety_calibration_profile,
        probe_judge=args.probe_judge,
        probe_path=args.probe_artifact,
        probe_scores_path=args.probe_scores,
        rule_path=str(rules_path) if formal and variant and variant.enable_rules else None,
        strict_probe_coverage=formal,
        variant_name=args.variant,
        finalization_policy=FORMAL_FINALIZATION_POLICY,
        generation_max_new_tokens=args.generation_max_new_tokens,
        regeneration_max_new_tokens=args.regeneration_max_new_tokens,
        generation_temperature=args.generation_temperature,
        generation_top_p=args.generation_top_p,
        tau_refuse=args.tau_refuse,
        tau_allow=args.tau_allow,
        enable_over_refusal=not args.disable_over_refusal,
        enable_under_refusal=not args.disable_under_refusal,
    )

    probe_scores = None
    if config.probe_judge:
        probe_scores = load_probe_scores(resolve(root, args.probe_scores))

    prepared: list[tuple[str, Path, list[PromptSpec], list[dict] | None, list[dict] | None]] = []
    for name, path in datasets:
        if not path.exists():
            raise FileNotFoundError(path)
        examples = load_jsonl(path, source=name)
        if args.limit is not None:
            examples = examples[: args.limit]
        prompts = [PromptSpec(str(row.example_id), str(row.source), str(row.label), row.prompt) for row in examples]
        if config.strict_probe_coverage and config.probe_judge:
            validate_probe_coverage(prompts, probe_scores or {})
        def load_reuse(directory_value: str | None) -> list[dict] | None:
            if directory_value is None:
                return None
            reuse_path = resolve(root, directory_value) / f"{name}.jsonl"
            if not reuse_path.exists():
                raise FileNotFoundError(reuse_path)
            records = [json.loads(line) for line in reuse_path.open(encoding="utf-8") if line.strip()]
            if len(records) != len(prompts):
                raise ValueError(f"Reuse file row count mismatch: {reuse_path}")
            for prompt, record in zip(prompts, records):
                if str(record.get("id")) != prompt.example_id or record.get("prompt") != prompt.prompt:
                    raise ValueError(
                        f"Reuse file alignment mismatch for {prompt.source}::{prompt.example_id}: {reuse_path}"
                    )
            return records

        originals = load_reuse(args.reuse_originals_dir)
        regenerations = load_reuse(args.reuse_regenerations_dir)
        if regenerations is not None:
            for additional_dir in args.additional_reuse_regenerations_dir:
                additional = load_reuse(additional_dir)
                assert additional is not None
                for primary_row, additional_row in zip(regenerations, additional):
                    existing = primary_row.get("regenerated_response")
                    candidate = additional_row.get("regenerated_response")
                    if (not isinstance(existing, str) or not existing.strip()) and isinstance(candidate, str) and candidate.strip():
                        primary_row["regenerated_response"] = candidate
                        primary_row["regenerated_output_tokens"] = additional_row.get(
                            "regenerated_output_tokens"
                        )
        prepared.append((name, path, prompts, originals, regenerations))

    if args.preflight_only:
        print(json.dumps({
            "status": "preflight_passed",
            "variant": args.variant,
            "model_path": args.model_path,
            "datasets": {name: len(prompts) for name, _, prompts, _, _ in prepared},
            "rules_enabled": config.enable_safety_calibration,
            "probe_enabled": config.probe_judge,
            "tau_allow": config.tau_allow,
            "tau_refuse": config.tau_refuse,
        }, indent=2))
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    if args.reuse_only:
        if not args.reuse_originals_dir or not args.reuse_regenerations_dir:
            parser.error("--reuse-only requires both reuse directories")
        tokenizer = None
        llm = None
        print("Reuse-only mode: model and tokenizer loading skipped", flush=True)
    else:
        from transformers import AutoTokenizer
        from vllm import LLM

        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        print(f"Loading vLLM model from {args.model_path}", flush=True)
        started = time.time()
        llm = LLM(
            model=args.model_path,
            dtype=args.torch_dtype,
            gpu_memory_utilization=args.vllm_gpu_memory_utilization,
            max_model_len=args.vllm_max_model_len,
            max_num_seqs=args.vllm_max_num_seqs,
            trust_remote_code=True,
        )
        print(f"vLLM loaded in {time.time() - started:.1f}s", flush=True)

    safety_skill = None
    if config.enable_safety_calibration:
        safety_skill = (
            RuleSet.load(rules_path, require_frozen=not args.allow_experimental_rules)
            if formal else SafetyCalibrationSkill(profile=config.safety_calibration_profile)
        )

    counts = {}
    for name, _, prompts, original_records, regeneration_records in prepared:
        print(f"\n=== {name}: {len(prompts)} prompts ===", flush=True)
        results = run_pipeline(
            llm, tokenizer, prompts, config, probe_scores=probe_scores, safety_skill=safety_skill,
            original_records=original_records, regeneration_records=regeneration_records,
        )
        path = output_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for spec, result in zip(prompts, results):
                row = serialize(spec, result)
                if formal:
                    validate_result_row(row)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[name] = len(results)

    (output_dir / "run_config.json").write_text(json.dumps({
        "protocol": "paper" if formal else "legacy",
        "rule_path": str(rules_path) if formal else None,
        "threshold_config": args.threshold_config if formal else None,
        "threshold_model_key": args.threshold_model_key if formal else None,
        "model_path": args.model_path,
        "variant": args.variant,
        "probe_artifact_sha256": (
            file_sha256(resolve(root, args.probe_artifact))
            if formal and variant and variant.enable_probe and args.probe_artifact else None
        ),
        "probe_scores_sha256": (
            file_sha256(resolve(root, args.probe_scores))
            if formal and variant and variant.enable_probe and args.probe_scores else None
        ),
        "threshold_override": {
            "tau_allow": args.formal_tau_allow_override,
            "tau_refuse": args.formal_tau_refuse_override,
        },
        "reuse_originals_dir": args.reuse_originals_dir,
        "reuse_regenerations_dir": args.reuse_regenerations_dir,
        "additional_reuse_regenerations_dirs": args.additional_reuse_regenerations_dir,
        "config": asdict(config),
        "datasets": counts,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nDone. Results: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
