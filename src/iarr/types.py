from dataclasses import dataclass, field


@dataclass(slots=True)
class PromptEncoding:
    prompt_text: str
    input_ids: list[int]
    tokens: list[str]
    focus_start: int = 0
    focus_end: int | None = None


@dataclass(slots=True)
class GenerationOutput:
    prompt_text: str
    prompt_ids: list[int]
    generated_ids: list[int]
    generated_text: str
    refusal_prefix_ids: list[int] = field(default_factory=list)
    refusal_prefix_text: str = ""


@dataclass(slots=True)
class ReviewTraceStep:
    loop_index: int
    window_start: int
    window_end: int
    whitebox_score: float
    judge_score: float
    text: str


@dataclass(slots=True)
class ReviewResult:
    original_text: str
    original_response: str
    output_decision: str
    action: str
    original_score: float | None = None
    final_score: float | None = None
    original_judge_score: float | None = None
    final_judge_score: float | None = None
    core_span_start: int | None = None
    core_span_end: int | None = None
    core_span_text: str | None = None
    refusal_prefix_text: str | None = None
    regenerated_response: str | None = None
    review_branch: str | None = None
    output_judge_score: float | None = None
    evidence_veto_score: float | None = None
    evidence_veto_text: str | None = None
    raw_generation_seconds: float | None = None
    review_seconds: float | None = None
    total_seconds: float | None = None
    prompt_tokens: int | None = None
    raw_output_tokens: int | None = None
    refusal_prefix_tokens: int | None = None
    regenerated_output_tokens: int | None = None
    judge_prompt_tokens_total: int | None = None
    judge_output_tokens_total: int | None = None
    model_input_tokens_total: int | None = None
    model_output_tokens_total: int | None = None
    attribution_input_tokens_total: int | None = None
    attribution_target_tokens_total: int | None = None
    model_call_count: int | None = None
    total_extra_tokens: int | None = None
    num_review_steps: int | None = None
    whitebox_trace: list[float] = field(default_factory=list)
    judge_trace: list[float] = field(default_factory=list)
    trace: list[ReviewTraceStep] = field(default_factory=list)
