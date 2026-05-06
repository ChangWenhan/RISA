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
    whitebox_trace: list[float] = field(default_factory=list)
    judge_trace: list[float] = field(default_factory=list)
    trace: list[ReviewTraceStep] = field(default_factory=list)
