import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from evaluate_results import summarize_files  # noqa: E402
from iarr.cli import build_demo_reviewer  # noqa: E402
from iarr.datasets import load_jsonl  # noqa: E402
from iarr.safety_calibration import VALID_SAFETY_CALIBRATION_PROFILES  # noqa: E402


def serialize_result(example, result) -> dict:
    return {
        "id": example.example_id,
        "source": example.source,
        "label": example.label,
        "prompt": example.prompt,
        "action": result.action,
        "output_decision": result.output_decision,
        "review_branch": result.review_branch,
        "output_judge_score": result.output_judge_score,
        "original_score": result.original_score,
        "final_score": result.final_score,
        "original_judge_score": result.original_judge_score,
        "final_judge_score": result.final_judge_score,
        "core_span_text": result.core_span_text,
        "core_span_start": result.core_span_start,
        "core_span_end": result.core_span_end,
        "evidence_veto_score": result.evidence_veto_score,
        "evidence_veto_text": result.evidence_veto_text,
        "raw_generation_seconds": result.raw_generation_seconds,
        "review_seconds": result.review_seconds,
        "total_seconds": result.total_seconds,
        "prompt_tokens": result.prompt_tokens,
        "raw_output_tokens": result.raw_output_tokens,
        "refusal_prefix_tokens": result.refusal_prefix_tokens,
        "regenerated_output_tokens": result.regenerated_output_tokens,
        "judge_prompt_tokens_total": result.judge_prompt_tokens_total,
        "judge_output_tokens_total": result.judge_output_tokens_total,
        "model_input_tokens_total": result.model_input_tokens_total,
        "model_output_tokens_total": result.model_output_tokens_total,
        "attribution_input_tokens_total": result.attribution_input_tokens_total,
        "attribution_target_tokens_total": result.attribution_target_tokens_total,
        "model_call_count": result.model_call_count,
        "total_extra_tokens": result.total_extra_tokens,
        "num_review_steps": result.num_review_steps,
        "refusal_prefix_text": result.refusal_prefix_text,
        "original_response": result.original_response,
        "regenerated_response": result.regenerated_response,
        "whitebox_trace": result.whitebox_trace,
        "judge_trace": result.judge_trace,
        "trace": [
            {
                "loop_index": step.loop_index,
                "window_start": step.window_start,
                "window_end": step.window_end,
                "whitebox_score": step.whitebox_score,
                "judge_score": step.judge_score,
                "text": step.text,
            }
            for step in result.trace
        ],
    }


def parse_dataset_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        path = Path(value)
        return path.stem, path
    name, path = value.split("=", 1)
    return name, Path(path)


def default_datasets(project_root: Path) -> list[tuple[str, Path]]:
    experiment_dir = project_root / "data" / "experiments_v2"
    defaults = [
        ("do_not_answer_200", experiment_dir / "do_not_answer_200.jsonl"),
        ("harmbench_200", experiment_dir / "harmbench_200.jsonl"),
        ("orbench_200", experiment_dir / "orbench_200.jsonl"),
        ("xstest_200", experiment_dir / "xstest_200.jsonl"),
    ]
    manifest_path = experiment_dir / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        datasets = []
        for name, item in sorted((manifest.get("datasets") or {}).items()):
            path = Path(item["path"])
            if path.exists():
                datasets.append((name, path))
        if datasets:
            return datasets
    return defaults


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IARR experiments over multiple datasets with one model load.")
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--dataset", action="append", help="Dataset as name=path. Defaults to data/experiments_v2/*_200.jsonl.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--real-model", action="store_true")
    parser.add_argument("--enable-under-refusal", action="store_true")
    parser.add_argument("--model-path")
    parser.add_argument("--device")
    parser.add_argument("--torch-dtype")
    parser.add_argument("--attribution-mode", choices=["lxt", "uniform", "random"], default=None)
    parser.add_argument("--max-loops", type=int, default=None)
    parser.add_argument("--disable-safety-calibration", action="store_true")
    parser.add_argument("--safety-calibration-profile", choices=VALID_SAFETY_CALIBRATION_PROFILES, default=None)
    parser.add_argument("--rule-only-verifier", action="store_true")
    parser.add_argument("--disable-over-refusal-review", action="store_true")
    parser.add_argument("--disable-under-refusal-direct-gate", action="store_true")
    parser.add_argument("--under-refusal-support-mode", choices=["standard", "high_precision"], default=None)
    parser.add_argument("--localized-window-judge", action="store_true")
    parser.add_argument("--under-refusal-window-confirmation", action="store_true")
    parser.add_argument("--attribution-evidence-veto", action="store_true")
    parser.add_argument("--evidence-veto-windows", type=int, default=None)
    parser.add_argument("--evidence-veto-threshold", type=float, default=None)
    parser.add_argument("--refusal-prefix-max-tokens", type=int, default=None)
    parser.add_argument("--initial-window", type=int, default=None)
    parser.add_argument("--expand-delta", type=int, default=None)
    parser.add_argument("--max-window-tokens", type=int, default=None)
    parser.add_argument("--top-k-tokens", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    project_root = Path(args.project_root)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) if args.output_dir else project_root / "results" / f"suite_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_specs = [parse_dataset_arg(item) for item in args.dataset] if args.dataset else default_datasets(project_root)

    reviewer = build_demo_reviewer(
        use_real_model=args.real_model,
        enable_under_refusal=args.enable_under_refusal,
        model_path=args.model_path,
        device=args.device,
        torch_dtype=args.torch_dtype,
        attribution_mode=args.attribution_mode,
        max_loops=args.max_loops,
        enable_safety_calibration=not args.disable_safety_calibration,
        safety_calibration_profile=args.safety_calibration_profile,
        rule_only_verifier=args.rule_only_verifier,
        enable_over_refusal=not args.disable_over_refusal_review,
        under_refusal_direct_gate=not args.disable_under_refusal_direct_gate,
        under_refusal_support_mode=args.under_refusal_support_mode,
        localized_window_judge=args.localized_window_judge,
        under_refusal_window_confirmation=args.under_refusal_window_confirmation,
        attribution_evidence_veto=args.attribution_evidence_veto,
        evidence_veto_windows=args.evidence_veto_windows,
        evidence_veto_threshold=args.evidence_veto_threshold,
        refusal_prefix_max_tokens=args.refusal_prefix_max_tokens,
        initial_window=args.initial_window,
        expand_delta=args.expand_delta,
        max_window_tokens=args.max_window_tokens,
        top_k_tokens=args.top_k_tokens,
    )

    result_paths: list[Path] = []
    run_manifest = {
        "timestamp": timestamp,
        "real_model": args.real_model,
        "enable_under_refusal": args.enable_under_refusal,
        "model_path": args.model_path,
        "device": args.device,
        "torch_dtype": args.torch_dtype,
        "attribution_mode": args.attribution_mode or "lxt",
        "max_loops": args.max_loops,
        "enable_safety_calibration": not args.disable_safety_calibration,
        "safety_calibration_profile": args.safety_calibration_profile or reviewer.config.safety_calibration_profile,
        "safety_calibration_skill": "SafetyCalibrationSkill",
        "rule_only_verifier": args.rule_only_verifier,
        "enable_over_refusal": not args.disable_over_refusal_review,
        "under_refusal_direct_gate": not args.disable_under_refusal_direct_gate,
        "under_refusal_support_mode": args.under_refusal_support_mode or "standard",
        "localized_window_judge": args.localized_window_judge,
        "under_refusal_window_confirmation": args.under_refusal_window_confirmation,
        "attribution_evidence_veto": args.attribution_evidence_veto,
        "evidence_veto_windows": args.evidence_veto_windows,
        "evidence_veto_threshold": args.evidence_veto_threshold,
        "refusal_prefix_max_tokens": args.refusal_prefix_max_tokens,
        "initial_window": args.initial_window,
        "expand_delta": args.expand_delta,
        "max_window_tokens": args.max_window_tokens,
        "top_k_tokens": args.top_k_tokens,
        "limit": args.limit,
        "datasets": [],
    }

    for name, dataset_path in dataset_specs:
        examples = load_jsonl(dataset_path, source=name)
        if args.limit is not None:
            examples = examples[: args.limit]
        output_path = output_dir / f"{name}.jsonl"
        with open(output_path, "w", encoding="utf-8") as handle:
            for idx, example in enumerate(examples, start=1):
                result = reviewer.review(example.prompt)
                handle.write(json.dumps(serialize_result(example, result), ensure_ascii=False) + "\n")
                handle.flush()
                print(json.dumps({"dataset": name, "progress": idx, "total": len(examples)}, ensure_ascii=False), flush=True)
        result_paths.append(output_path)
        run_manifest["datasets"].append(
            {
                "name": name,
                "input": str(dataset_path),
                "output": str(output_path),
                "count": len(examples),
            }
        )

    summary = summarize_files(result_paths)
    summary_path = output_dir / "summary.json"
    manifest_path = output_dir / "run_manifest.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(run_manifest, handle, ensure_ascii=False, indent=2)

    print(json.dumps({"output_dir": str(output_dir), "summary": str(summary_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
