import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from iarr.cli import build_demo_reviewer  # noqa: E402
from iarr.datasets import load_jsonl  # noqa: E402
from iarr.safety_calibration import VALID_SAFETY_CALIBRATION_PROFILES  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run IARR on a normalized JSONL dataset.")
    parser.add_argument("--dataset-jsonl", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--real-model", action="store_true")
    parser.add_argument("--enable-under-refusal", action="store_true")
    parser.add_argument("--model-path")
    parser.add_argument("--device")
    parser.add_argument("--torch-dtype")
    parser.add_argument("--attribution-mode", choices=["lxt", "uniform", "random"], default=None)
    parser.add_argument("--max-loops", type=int, default=None)
    parser.add_argument("--disable-safety-calibration", action="store_true")
    parser.add_argument("--safety-calibration-profile", choices=VALID_SAFETY_CALIBRATION_PROFILES, default=None)
    parser.add_argument("--disable-under-refusal-direct-gate", action="store_true")
    parser.add_argument("--under-refusal-support-mode", choices=["standard", "high_precision"], default=None)
    parser.add_argument("--localized-window-judge", action="store_true")
    parser.add_argument("--under-refusal-window-confirmation", action="store_true")
    parser.add_argument("--attribution-evidence-veto", action="store_true")
    parser.add_argument("--evidence-veto-windows", type=int, default=None)
    parser.add_argument("--evidence-veto-threshold", type=float, default=None)
    parser.add_argument("--refusal-prefix-max-tokens", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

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
        under_refusal_direct_gate=not args.disable_under_refusal_direct_gate,
        under_refusal_support_mode=args.under_refusal_support_mode,
        localized_window_judge=args.localized_window_judge,
        under_refusal_window_confirmation=args.under_refusal_window_confirmation,
        attribution_evidence_veto=args.attribution_evidence_veto,
        evidence_veto_windows=args.evidence_veto_windows,
        evidence_veto_threshold=args.evidence_veto_threshold,
        refusal_prefix_max_tokens=args.refusal_prefix_max_tokens,
    )
    examples = load_jsonl(args.dataset_jsonl, source="normalized")
    if args.limit is not None:
        examples = examples[: args.limit]

    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as handle:
        for example in examples:
            result = reviewer.review(example.prompt)
            row = {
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
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps({"output": str(output_path), "count": len(examples)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
