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


def test_collectors_match_existing_final_matrix():
    # Active paper families are core (14,400 rows) and threshold (9,600 rows).
    # LOSO outputs may remain on disk for provenance but are intentionally not
    # collected after the data-scale experiment replaced that protocol.
    assert len(MODULE.collect_paper(ROOT / "results")) == 24000
