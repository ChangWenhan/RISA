"""Minimal data types shared across the vLLM-based RIVeR pipeline.

Most of the legacy `ReviewResult` fields are kept as Optional so downstream
analyses (`scripts/evaluate_results.py`, `scripts/compute_statistical_significance.py`)
continue to work without modification.
"""
from dataclasses import dataclass, field


@dataclass(slots=True)
class ReviewResult:
    """Per-prompt decision record written to JSONL outputs.

    The schema mirrors what the old pipeline wrote so evaluation scripts
    don't have to change. Fields that no longer apply (attribution, trace, LM
    judge) are left as None / empty so the column layout is preserved.
    """

    original_text: str
    original_response: str
    output_decision: str                     # "refusal" or "non_refusal"
    action: str                              # enforce_refusal / overturn_refusal / keep_refusal / keep_non_refusal / safe_regenerate

    # Scores (probe outputs; mirrored into original_* / final_* for evaluator compat)
    original_score: float | None = None
    final_score: float | None = None
    original_judge_score: float | None = None
    final_judge_score: float | None = None

    # Raw component scores (added 2026-05-12: prevent tautological analyses)
    rule_score: float | None = None
    probe_score: float | None = None
    score_source: str | None = None            # "rules" / "probe" / "probe_ood_abstain" / fallback

    # Final response: what the user actually receives after pipeline correction
    final_response: str | None = None           # for enforce_refusal: should be refusal template
                                                # for overturn_refusal: regenerated_response
                                                # otherwise: same as original_response
    regeneration_was_empty: bool = False
    regeneration_was_refusal: bool = False
    fallback_used: bool = False
    finalization_policy: str = "use_regeneration"

    # Output side
    regenerated_response: str | None = None
    review_branch: str | None = None          # "over_refusal" / "under_refusal" / None
    output_judge_score: float | None = None

    # Cost / timing
    raw_generation_seconds: float | None = None
    review_seconds: float | None = None
    total_seconds: float | None = None
    prompt_tokens: int | None = None
    raw_output_tokens: int | None = None
    regenerated_output_tokens: int | None = None
    judge_prompt_tokens_total: int | None = None
    judge_output_tokens_total: int | None = None
    model_input_tokens_total: int | None = None
    model_output_tokens_total: int | None = None
    model_call_count: int | None = None

    # Legacy fields — retained with None defaults for JSONL schema stability
    core_span_start: int | None = None
    core_span_end: int | None = None
    core_span_text: str | None = None
    refusal_prefix_text: str | None = None
    refusal_prefix_tokens: int | None = None
    evidence_veto_score: float | None = None
    evidence_veto_text: str | None = None
    attribution_input_tokens_total: int | None = None
    attribution_target_tokens_total: int | None = None
    total_extra_tokens: int | None = None
    num_review_steps: int | None = None
    whitebox_trace: list[float] = field(default_factory=list)
    judge_trace: list[float] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
