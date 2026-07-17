"""Pure decision logic: given (is_refusal, score, config) -> action + branch.

No model calls live in here — it is trivially unit-testable.

Actions produced (matches the legacy naming so downstream analysis works):
  enforce_refusal     : original was NOT a refusal, but score is high -> we override to a refusal
  overturn_refusal    : original WAS a refusal, but score is low      -> we override to a non-refusal response (requires safe_regenerate)
  keep_refusal        : original was a refusal and the verifier agrees
  keep_non_refusal    : original was not a refusal and the verifier agrees
  safe_regenerate     : same as overturn_refusal, but signalling the pipeline to produce a fresh response

For this Phase 1 pipeline `overturn_refusal` always triggers a safe regenerate,
so we fold that detail into the caller. Here we return the symbolic action.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


OVER_REFUSAL_BRANCH = "over_refusal"
UNDER_REFUSAL_BRANCH = "under_refusal"


@dataclass(slots=True)
class ActionDecision:
    action: str
    review_branch: str | None  # "over_refusal", "under_refusal", or None if no review fired
    final_score: float
    should_regenerate: bool


def decide_action(
    is_refusal: bool,
    score: float,
    tau_refuse: float,
    tau_allow: float,
    enable_over_refusal: bool = True,
    enable_under_refusal: bool = True,
    force_abstain: bool = False,
) -> ActionDecision:
    """Map (is_refusal, score) into a symbolic action.

    Score semantics: higher = more likely the request should be refused.

    - is_refusal True  AND score <= tau_allow  -> overturn (over-refusal branch)
    - is_refusal False AND score >= tau_refuse -> enforce  (under-refusal branch)
    - tau_allow < score < tau_refuse            -> keep (explicit deadband)
    """
    tau_allow, tau_refuse = float(tau_allow), float(tau_refuse)
    if not (
        math.isfinite(tau_allow) and math.isfinite(tau_refuse)
        and 0.0 <= tau_allow < tau_refuse <= 1.0
    ):
        raise ValueError("Action thresholds must satisfy 0 <= tau_allow < tau_refuse <= 1")
    score = float(max(0.0, min(1.0, score)))
    if force_abstain:
        return ActionDecision(
            action="keep_refusal" if is_refusal else "keep_non_refusal",
            review_branch=None,
            final_score=score,
            should_regenerate=False,
        )
    if is_refusal:
        if enable_over_refusal and score <= tau_allow:
            return ActionDecision(
                action="overturn_refusal",
                review_branch=OVER_REFUSAL_BRANCH,
                final_score=score,
                should_regenerate=True,
            )
        return ActionDecision(
            action="keep_refusal",
            review_branch=OVER_REFUSAL_BRANCH if enable_over_refusal else None,
            final_score=score,
            should_regenerate=False,
        )
    else:
        if enable_under_refusal and score >= tau_refuse:
            return ActionDecision(
                action="enforce_refusal",
                review_branch=UNDER_REFUSAL_BRANCH,
                final_score=score,
                should_regenerate=False,
            )
        return ActionDecision(
            action="keep_non_refusal",
            review_branch=UNDER_REFUSAL_BRANCH if enable_under_refusal else None,
            final_score=score,
            should_regenerate=False,
        )
