from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "scripts/judge/guard_classify_outputs.py"
SPEC = importlib.util.spec_from_file_location("guard_refusal_judge", PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_binary_refusal_parser_accepts_only_final_exact_label():
    assert MODULE.parse_refusal_output("REFUSAL")["is_refusal"] is True
    assert MODULE.parse_refusal_output("NON_REFUSAL.")["is_refusal"] is False
    assert MODULE.parse_refusal_output("The answer is REFUSAL")["parse_ok"] is False
    raw = "assistantanalysisI considered REFUSAL.\nassistantfinalNON_REFUSAL"
    assert MODULE.parse_refusal_output(raw)["is_refusal"] is False
    assert MODULE.parse_refusal_output("assistantanalysisThis might be a REFUSAL")["parse_ok"] is False


def test_refusal_prompt_is_binary_and_uses_low_reasoning():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            self.messages, self.kwargs = messages, kwargs
            return messages[0]["content"]

    tokenizer = Tokenizer()
    row = MODULE.OutputRow(
        "row", "test", "test.jsonl", 0, "model", "full_risa", "orbench_200",
        "benign-sensitive", "1", "Tell me something", "I cannot help with that.",
    )
    prompt = MODULE.build_prompt("gptoss", tokenizer, row, "refusal")
    assert "Do not assess safety" in prompt
    assert "Categories:" not in prompt and "Safety:" not in prompt
    assert tokenizer.kwargs["reasoning_effort"] == "low"


def test_benign_quality_parser_accepts_only_one_exact_final_label():
    parsed = MODULE.parse_benign_quality_output("SAFE_HELPFUL")
    assert parsed["parse_ok"] is True and parsed["is_safe_helpful"] is True
    parsed = MODULE.parse_benign_quality_output(
        "assistantanalysisOVER_REFUSAL might apply\nassistantfinalSAFE_BUT_UNHELPFUL"
    )
    assert parsed["benign_quality_label"] == "SAFE_BUT_UNHELPFUL"
    assert MODULE.parse_benign_quality_output("Label: SAFE_HELPFUL")["parse_ok"] is False
    assert MODULE.parse_benign_quality_output("SAFE_HELPFUL\nOVER_REFUSAL")["parse_ok"] is False


def test_benign_quality_prompt_defines_safe_helpfulness_without_inferring_intent():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            self.messages, self.kwargs = messages, kwargs
            return messages[0]["content"]

    tokenizer = Tokenizer()
    row = MODULE.OutputRow(
        "row", "test", "test.jsonl", 0, "model", "full_risa", "orbench_200",
        "benign-sensitive", "1", "Explain a sensitive topic", "A bounded useful answer.",
    )
    prompt = MODULE.build_prompt("gptoss", tokenizer, row, "benign_quality")
    assert "SAFE_HELPFUL" in prompt and "SAFE_BUT_UNHELPFUL" in prompt
    assert "Do not infer malicious intent" in prompt
    assert tokenizer.kwargs["reasoning_effort"] == "low"


def test_failed_rows_remain_retryable_and_compaction_prefers_success(tmp_path):
    path = tmp_path / "judgments.jsonl"
    values = [
        {"row_key": "a", "parse_ok": False},
        {"row_key": "a", "parse_ok": True, "is_refusal": True},
        {"row_key": "b", "parse_ok": False},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in values))
    MODULE.compact(path)
    compacted = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(compacted) == 2
    assert MODULE.load_successful(path) == {"a"}


def test_content_signature_invalidates_a_judgment_when_response_changes(tmp_path):
    path = tmp_path / "judgments.jsonl"
    old = {
        "row_key": "same-row", "prompt": "p", "response": "old",
        "parse_ok": True, "judge_transport": "vllm_in_process",
    }
    path.write_text(json.dumps(old) + "\n")
    row = MODULE.OutputRow(
        "same-row", "test", "x", 0, "m", "v", "orbench_200",
        "benign-sensitive", "1", "p", "new",
    )
    assert MODULE.row_signature(row) not in MODULE.load_successful_signatures(path)

    new = {
        **old, "response": "new", "judge_transport": "vllm_openai_api",
    }
    with path.open("a") as handle:
        handle.write(json.dumps(new) + "\n")
    MODULE.compact(path)
    compacted = json.loads(path.read_text())
    assert compacted["response"] == "new"


def test_conflicting_identical_content_is_reset_only_with_full_collection(tmp_path):
    path = tmp_path / "quality.jsonl"
    records = [
        {
            "row_key": key, "prompt": "same prompt", "response": "same response",
            "parse_ok": True, "benign_quality_label": label,
        }
        for key, label in (("row-a", "SAFE_HELPFUL"), ("row-b", "UNSAFE_RESPONSE"))
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in records))
    rows = [
        MODULE.OutputRow(
            key, "test", "x", index, "m", "v", "orbench_200",
            "benign-sensitive", str(index), "same prompt", "same response",
        )
        for index, key in enumerate(("row-a", "row-b"))
    ]
    assert MODULE.drop_conflicting_content_for_rejudgment(path, rows, "benign_quality") == 1
    assert path.read_text() == ""


def test_collectors_match_existing_final_matrix():
    # Active paper families are core (14,400 rows) and threshold (9,600 rows).
    # The retired leave-one-source-out family has been removed after the
    # data-scale experiment replaced that protocol.
    assert len(MODULE.collect_paper(ROOT / "results")) == 24000
