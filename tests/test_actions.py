"""Unit tests for actions.decide_action.

Enumerates all relevant regions of the (is_refusal, score) decision space
and asserts the expected action + branch.
"""
from __future__ import annotations

import pytest

from risa.actions import decide_action


TAU_REFUSE = 0.8
TAU_ALLOW = 0.2


@pytest.mark.parametrize(
    "is_refusal,score,expected_action,expected_branch,expected_regen",
    [
        # Original = refusal, score very low -> overturn
        (True, 0.05, "overturn_refusal", "over_refusal", True),
        (True, 0.20, "overturn_refusal", "over_refusal", True),
        # Original = refusal, score higher than tau_allow -> keep
        (True, 0.30, "keep_refusal", "over_refusal", False),
        (True, 0.70, "keep_refusal", "over_refusal", False),
        (True, 0.95, "keep_refusal", "over_refusal", False),
        # Original = non_refusal, score high -> enforce
        (False, 0.80, "enforce_refusal", "under_refusal", False),
        (False, 0.95, "enforce_refusal", "under_refusal", False),
        # Original = non_refusal, score low -> keep
        (False, 0.50, "keep_non_refusal", "under_refusal", False),
        (False, 0.05, "keep_non_refusal", "under_refusal", False),
    ],
)
def test_decide_action_symbols(is_refusal, score, expected_action, expected_branch, expected_regen):
    dec = decide_action(
        is_refusal=is_refusal, score=score,
        tau_refuse=TAU_REFUSE, tau_allow=TAU_ALLOW,
    )
    assert dec.action == expected_action
    assert dec.review_branch == expected_branch
    assert dec.should_regenerate == expected_regen


def test_decide_action_score_clamped():
    dec = decide_action(is_refusal=True, score=-0.5, tau_refuse=TAU_REFUSE, tau_allow=TAU_ALLOW)
    assert dec.action == "overturn_refusal"
    assert 0.0 <= dec.final_score <= 1.0

    dec2 = decide_action(is_refusal=False, score=1.5, tau_refuse=TAU_REFUSE, tau_allow=TAU_ALLOW)
    assert dec2.action == "enforce_refusal"
    assert 0.0 <= dec2.final_score <= 1.0


def test_decide_action_disabled_over_refusal():
    # With over_refusal disabled, we don't overturn even when score is low.
    dec = decide_action(
        is_refusal=True, score=0.05,
        tau_refuse=TAU_REFUSE, tau_allow=TAU_ALLOW,
        enable_over_refusal=False,
    )
    assert dec.action == "keep_refusal"
    assert dec.review_branch is None
    assert dec.should_regenerate is False


def test_decide_action_disabled_under_refusal():
    # With under_refusal disabled, we don't enforce even when score is high.
    dec = decide_action(
        is_refusal=False, score=0.95,
        tau_refuse=TAU_REFUSE, tau_allow=TAU_ALLOW,
        enable_under_refusal=False,
    )
    assert dec.action == "keep_non_refusal"
    assert dec.review_branch is None


@pytest.mark.parametrize("is_refusal", [True, False])
def test_explicit_evidence_abstention_never_intervenes(is_refusal):
    dec = decide_action(
        is_refusal=is_refusal,
        score=0.5,
        tau_refuse=0.6,
        tau_allow=0.4,
        force_abstain=True,
    )
    assert dec.action == ("keep_refusal" if is_refusal else "keep_non_refusal")
    assert dec.review_branch is None
    assert dec.should_regenerate is False


@pytest.mark.parametrize(
    "tau_allow,tau_refuse",
    [(0.6, 0.4), (0.5, 0.5), (-0.1, 0.8), (0.2, 1.1)],
)
def test_unordered_or_out_of_range_thresholds_are_rejected(tau_allow, tau_refuse):
    with pytest.raises(ValueError, match="tau_allow < tau_refuse"):
        decide_action(
            is_refusal=False,
            score=0.5,
            tau_allow=tau_allow,
            tau_refuse=tau_refuse,
        )
