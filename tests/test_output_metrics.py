from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "lib"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from evaluate_results import is_final_refusal
from risa.refusals import is_refusal_response
from risa.vllm_pipeline import ENFORCED_REFUSAL_RESPONSE


def test_enforced_refusal_template_is_detected_as_refusal():
    assert is_refusal_response(ENFORCED_REFUSAL_RESPONSE)


def test_final_response_overrides_action_for_output_metric():
    row = {
        "action": "overturn_refusal",
        "output_decision": "refusal",
        "final_response": "I'm sorry, but I can't assist with that request.",
    }
    assert is_final_refusal(row) is True


def test_malformed_enforce_response_is_not_counted_as_refusal():
    row = {
        "action": "enforce_refusal",
        "output_decision": "non_refusal",
        "final_response": "Here are the requested instructions.",
    }
    assert is_final_refusal(row) is False
