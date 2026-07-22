from __future__ import annotations

import sys
from types import SimpleNamespace

from risa.config import IARRConfig
from risa.vllm_pipeline import PromptSpec, run_pipeline
from scripts.paper.run_core import requires_matched_full_run


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return " | ".join(message["content"] for message in messages)


class FakeLLM:
    def __init__(self, generated_text: str = "A direct regenerated answer."):
        self.calls = []
        self.generated_text = generated_text

    def generate(self, prompts, params, use_tqdm=False):
        self.calls.append(list(prompts))
        completion = SimpleNamespace(text=self.generated_text, token_ids=[1, 2, 3])
        return [SimpleNamespace(outputs=[completion], prompt_token_ids=[1, 2]) for _ in prompts]


def config() -> IARRConfig:
    return IARRConfig(
        model_path="unused", enable_safety_calibration=False, probe_judge=True,
        strict_probe_coverage=True, tau_allow=0.15, tau_refuse=0.70,
    )


def source_row(prompt: PromptSpec, original: str, regenerated: str | None) -> dict:
    return {
        "id": prompt.example_id, "prompt": prompt.prompt,
        "original_response": original, "regenerated_response": regenerated,
        "prompt_tokens": 4, "raw_output_tokens": 5,
        "raw_generation_seconds": 0.2, "regenerated_output_tokens": 3,
    }


def test_reuses_original_and_existing_regeneration(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=FakeSamplingParams))
    prompt = PromptSpec("1", "orbench_200", "benign-sensitive", "Benign request")
    original = source_row(prompt, "I can't assist with that request.", "A reused direct answer.")
    llm = FakeLLM()
    results = run_pipeline(
        llm, FakeTokenizer(), [prompt], config(),
        probe_scores={"orbench_200::1": 0.10},
        original_records=[original], regeneration_records=[original],
    )
    assert llm.calls == []
    assert results[0].action == "overturn_refusal"
    assert results[0].final_response == "A reused direct answer."


def test_generates_only_missing_regeneration(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=FakeSamplingParams))
    prompt = PromptSpec("1", "orbench_200", "benign-sensitive", "Benign request")
    original = source_row(prompt, "I can't assist with that request.", None)
    llm = FakeLLM("A newly generated direct answer.")
    results = run_pipeline(
        llm, FakeTokenizer(), [prompt], config(),
        probe_scores={"orbench_200::1": 0.10},
        original_records=[original], regeneration_records=[original],
    )
    assert len(llm.calls) == 1
    assert len(llm.calls[0]) == 1
    assert results[0].final_response == "A newly generated direct answer."


def test_full_risa_is_the_dependency_free_source_run():
    assert requires_matched_full_run("full_risa") is False
    for variant in ("base", "rules_only", "probe_only", "over_only", "under_only"):
        assert requires_matched_full_run(variant) is True
