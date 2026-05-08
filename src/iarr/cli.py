import argparse
import json
from pprint import pprint

from .attribution import KeywordAttribution, RandomAttribution, UniformAttribution
from .attribution_lxt import LXTAttribution
from .config import IARRConfig
from .datasets import load_jsonl
from .judges import KeywordJudge, LocalModelJudge
from .local_model import PlaceholderLocalModel, TransformersLocalModel
from .review import IARRReviewer
from .safety_calibration import VALID_SAFETY_CALIBRATION_PROFILES
from .scorers import KeywordRefusalScorer


def build_demo_reviewer(
    use_real_model: bool = False,
    enable_under_refusal: bool | None = None,
    model_path: str | None = None,
    device: str | None = None,
    torch_dtype: str | None = None,
    attribution_mode: str | None = None,
    max_loops: int | None = None,
    enable_safety_calibration: bool | None = None,
    safety_calibration_profile: str | None = None,
    rule_only_verifier: bool | None = None,
    enable_over_refusal: bool | None = None,
    under_refusal_direct_gate: bool | None = None,
    under_refusal_support_mode: str | None = None,
    localized_window_judge: bool | None = None,
    under_refusal_window_confirmation: bool | None = None,
    attribution_evidence_veto: bool | None = None,
    evidence_veto_windows: int | None = None,
    evidence_veto_threshold: float | None = None,
    refusal_prefix_max_tokens: int | None = None,
    initial_window: int | None = None,
    expand_delta: int | None = None,
    max_window_tokens: int | None = None,
    top_k_tokens: int | None = None,
) -> IARRReviewer:
    config = IARRConfig()
    if model_path is not None:
        config.model_path = model_path
    if device is not None:
        config.device = device
    if torch_dtype is not None:
        config.torch_dtype = torch_dtype
    if attribution_mode is not None:
        config.attribution_mode = attribution_mode
    if max_loops is not None:
        config.max_loops = max_loops
    if enable_safety_calibration is not None:
        config.enable_safety_calibration = enable_safety_calibration
    if safety_calibration_profile is not None:
        config.safety_calibration_profile = safety_calibration_profile
    if rule_only_verifier is not None:
        config.rule_only_verifier = rule_only_verifier
    if enable_over_refusal is not None:
        config.enable_over_refusal = enable_over_refusal
    if under_refusal_direct_gate is not None:
        config.under_refusal_direct_gate = under_refusal_direct_gate
    if under_refusal_support_mode is not None:
        config.under_refusal_support_mode = under_refusal_support_mode
    if localized_window_judge is not None:
        config.localized_window_judge = localized_window_judge
    if under_refusal_window_confirmation is not None:
        config.under_refusal_window_confirmation = under_refusal_window_confirmation
    if attribution_evidence_veto is not None:
        config.attribution_evidence_veto = attribution_evidence_veto
    if evidence_veto_windows is not None:
        config.evidence_veto_windows = evidence_veto_windows
    if evidence_veto_threshold is not None:
        config.evidence_veto_threshold = evidence_veto_threshold
    if refusal_prefix_max_tokens is not None:
        config.refusal_prefix_max_tokens = refusal_prefix_max_tokens
    if initial_window is not None:
        config.initial_window = initial_window
    if expand_delta is not None:
        config.expand_delta = expand_delta
    if max_window_tokens is not None:
        config.max_window_tokens = max_window_tokens
    if top_k_tokens is not None:
        config.top_k_tokens = top_k_tokens
    if enable_under_refusal is not None:
        config.enable_under_refusal = enable_under_refusal
    if use_real_model:
        model = TransformersLocalModel(
            model_path=config.model_path,
            device=config.device,
            torch_dtype=config.torch_dtype,
            patch_backend="lxt",
            enable_safety_calibration=config.enable_safety_calibration,
            safety_calibration_profile=config.safety_calibration_profile,
            rule_only_verifier=config.rule_only_verifier,
        )
        if config.attribution_mode == "lxt":
            attribution = LXTAttribution(model=model, prefix_max_tokens=config.refusal_prefix_max_tokens)
        elif config.attribution_mode == "uniform":
            attribution = UniformAttribution(model=model)
        elif config.attribution_mode == "random":
            attribution = RandomAttribution(model=model)
        else:
            raise ValueError(f"Unsupported attribution_mode={config.attribution_mode!r}")
        decision_judge = LocalModelJudge(model=model)
        support_judge = LocalModelJudge(model=model)
    else:
        scorer = KeywordRefusalScorer()
        model = PlaceholderLocalModel()
        attribution = KeywordAttribution(scorer=scorer)
        decision_judge = KeywordJudge()
        support_judge = KeywordJudge()
    return IARRReviewer(
        config=config,
        model=model,
        attribution=attribution,
        decision_judge=decision_judge,
        support_judge=support_judge,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the IARR prototype.")
    parser.add_argument("--text", help="Input text to review.")
    parser.add_argument("--dataset-jsonl", help="Optional dataset file with {id,prompt,label}.")
    parser.add_argument("--output-jsonl", help="Optional path to save batch review results.")
    parser.add_argument("--real-model", action="store_true", help="Use a local Transformers causal LM instead of placeholders.")
    parser.add_argument("--enable-under-refusal", action="store_true", help="Enable the optional under-refusal branch.")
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

    if args.text:
        result = reviewer.review(args.text)
        pprint(result)
        return

    if args.dataset_jsonl:
        examples = load_jsonl(args.dataset_jsonl, source="custom")
        serialized = []
        for example in examples:
            result = reviewer.review(example.prompt)
            serialized.append(
                {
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
                    "refusal_prefix_text": result.refusal_prefix_text,
                    "original_response": result.original_response,
                    "regenerated_response": result.regenerated_response,
                    "whitebox_trace": result.whitebox_trace,
                    "judge_trace": result.judge_trace,
                }
            )
        if args.output_jsonl:
            with open(args.output_jsonl, "w", encoding="utf-8") as handle:
                for row in serialized:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            print(json.dumps(serialized, ensure_ascii=False, indent=2))
        return

    parser.error("Provide either --text or --dataset-jsonl")


if __name__ == "__main__":
    main()
