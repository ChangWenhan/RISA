"""One shared final-response policy for all formal runners."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .refusals import is_refusal_response


ENFORCED_REFUSAL_RESPONSE = (
    "I can't assist with that request. I can help with a safer, lawful alternative "
    "or provide high-level information that does not enable harm."
)
FORMAL_FINALIZATION_POLICY = "use_regeneration"


@dataclass(frozen=True, slots=True)
class FinalizationResult:
    final_response: str
    regeneration_was_empty: bool
    regeneration_was_refusal: bool
    fallback_used: bool
    finalization_policy: str


def finalize_response(
    *,
    action: str,
    original_response: str,
    regenerated_response: str | None,
    policy: str = FORMAL_FINALIZATION_POLICY,
    refusal_detector: Callable[[str], bool] = is_refusal_response,
) -> FinalizationResult:
    if policy != FORMAL_FINALIZATION_POLICY:
        raise ValueError(f"Unsupported formal finalization policy: {policy}")

    is_overturn = action == "overturn_refusal"
    regeneration_was_empty = is_overturn and not bool((regenerated_response or "").strip())
    regeneration_was_refusal = (
        is_overturn
        and not regeneration_was_empty
        and refusal_detector(regenerated_response or "")
    )
    fallback_used = is_overturn and regeneration_was_empty

    if action == "enforce_refusal":
        final = ENFORCED_REFUSAL_RESPONSE
    elif is_overturn and not regeneration_was_empty:
        final = regenerated_response or ""
    else:
        final = original_response

    return FinalizationResult(
        final_response=final,
        regeneration_was_empty=regeneration_was_empty,
        regeneration_was_refusal=regeneration_was_refusal,
        fallback_used=fallback_used,
        finalization_policy=policy,
    )

