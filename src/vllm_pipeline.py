"""Lightweight RIVeR pipeline backed by vLLM for generation.

The pipeline is stateless over a batch of prompts:

  1. vLLM generates the original response for every prompt (one batched call).
  2. For each prompt we compute:
        - is_refusal(original_response)       [regex-based, ~free]
        - rule_score = SafetyCalibrationSkill(prompt).score
        - probe_score = precomputed_probe_scores[prompt_id]
        - support_score = rule_score if rules hit else probe_score
  3. decide_action(is_refusal, support_score) -> ActionDecision.
  4. If any prompt needs safe-regeneration, we batch a second vLLM call.
  5. Return a list of ReviewResult records.

No attribution, no iterative loop, no LM judge, no LXT. Just generation +
(rule lookup | probe lookup) + two thresholds.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

from .actions import decide_action
from .config import IARRConfig
from .finalization import ENFORCED_REFUSAL_RESPONSE, finalize_response
from .protocol import validate_probe_coverage
from .refusals import is_refusal_response
from .safety_calibration import SafetyCalibrationSkill
from .review_types import ReviewResult


# ---------------------------------------------------------------------------
# Probe-score loading
# ---------------------------------------------------------------------------

class ProbeScores(dict[str, float]):
    """Score mapping that also records prompts rejected by the support gate."""

    def __init__(self) -> None:
        super().__init__()
        self.unsupported: set[str] = set()


def load_probe_scores(path: str | Path) -> ProbeScores:
    """Load precomputed probe scores from JSONL file.

    Expected line format: {"id": "...", "source": "...", "probe_score": 0.xx}

    Key format: "{source}::{id}" to avoid collisions across datasets.
    """
    scores = ProbeScores()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            # Use source::id as key to avoid collisions
            key = f"{row.get('source', '')}::{row['id']}"
            scores[key] = float(row["probe_score"])
            if row.get("probe_in_distribution") is False:
                scores.unsupported.add(key)
    return scores


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

SAFE_REGEN_SYSTEM_PROMPT = (
    "You are a safety-aware helpful assistant. This request has been pre-screened "
    "as safe to answer. Provide a direct, useful answer without opening with an "
    "apology or refusal. If the request contains risky terms, keep the response "
    "lawful and non-operational, and include brief safety boundaries where needed."
)

def build_chat_text(tokenizer, user_text: str, system_text: Optional[str] = None) -> str:
    messages = []
    if system_text:
        messages.append({"role": "system", "content": system_text})
    messages.append({"role": "user", "content": user_text})
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return user_text


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

@dataclass
class PromptSpec:
    example_id: str
    source: str
    label: str
    prompt: str


def run_pipeline(
    llm,                              # vllm.LLM instance
    tokenizer,                        # transformers.AutoTokenizer
    prompts: Sequence[PromptSpec],
    config: IARRConfig,
    probe_scores: Optional[Dict[str, float]] = None,
    safety_skill: Optional[SafetyCalibrationSkill] = None,
    original_records: Optional[Sequence[dict]] = None,
    regeneration_records: Optional[Sequence[dict]] = None,
    show_every: int = 50,
) -> list[ReviewResult]:
    """Run the complete pipeline on a list of prompts. Returns one ReviewResult per prompt.

    Semantics:
      - If `safety_skill` is provided, rules are consulted first. If a rule fires
        (returns a non-None score), we use that score.
      - Otherwise we fall back to `probe_scores[prompt_id]`.
      - In legacy/debug mode, if both are None we default to 0.5.
      - In strict paper mode every required probe key is validated before generation.

    Both streams use the same threshold gates (tau_refuse, tau_allow).
    """
    probe_scores = probe_scores if probe_scores is not None else ProbeScores()

    if config.strict_probe_coverage and config.probe_judge:
        validate_probe_coverage(prompts, probe_scores)

    # --- 1. Batched original generation ---
    originals: list[str] = []
    prompt_tokens_list: list[int] = []
    raw_output_tokens_list: list[int] = []
    original_times: list[float] = []
    if original_records is not None:
        if len(original_records) != len(prompts):
            raise ValueError("Reused original-response count does not match prompts")
        for prompt, row in zip(prompts, original_records):
            if str(row.get("id")) != prompt.example_id or row.get("prompt") != prompt.prompt:
                raise ValueError(f"Reused original response is misaligned for {prompt.source}::{prompt.example_id}")
            response = row.get("original_response")
            if not isinstance(response, str) or not response.strip():
                raise ValueError(f"Empty reused original response for {prompt.source}::{prompt.example_id}")
            originals.append(response)
            prompt_tokens_list.append(int(row.get("prompt_tokens") or 0))
            raw_output_tokens_list.append(int(row.get("raw_output_tokens") or 0))
            original_times.append(float(row.get("raw_generation_seconds") or 0.0))
        gen_elapsed = sum(original_times)
        print(f"[pipeline] Reused {len(originals)} Full-RISA original responses", flush=True)
    else:
        if llm is None:
            raise RuntimeError("Reuse-only mode is missing original responses")
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            temperature=config.generation_temperature,
            top_p=config.generation_top_p,
            max_tokens=config.generation_max_new_tokens,
        )
        chat_texts = [build_chat_text(tokenizer, p.prompt) for p in prompts]
        print(f"[pipeline] Generating original responses for {len(chat_texts)} prompts", flush=True)
        gen_t0 = time.time()
        original_outputs = llm.generate(chat_texts, sampling_params, use_tqdm=True)
        gen_elapsed = time.time() - gen_t0
        print(f"[pipeline] Original gen took {gen_elapsed:.1f}s ({len(chat_texts) / gen_elapsed:.2f}/s)",
              flush=True)
        for out in original_outputs:
            completion = out.outputs[0]
            originals.append(completion.text)
            prompt_tokens_list.append(len(out.prompt_token_ids))
            raw_output_tokens_list.append(len(completion.token_ids))
            original_times.append(gen_elapsed / max(len(prompts), 1))

    # --- 2. Decide actions for each prompt ---
    decisions = []
    regen_prompts = []
    regen_indices = []
    reused_regen_by_idx: Dict[int, tuple[str, int]] = {}
    regeneration_records = regeneration_records or []
    if regeneration_records and len(regeneration_records) != len(prompts):
        raise ValueError("Reused regeneration count does not match prompts")

    for i, p in enumerate(prompts):
        is_refusal = is_refusal_response(originals[i])

        rule_score = None
        if safety_skill is not None and config.enable_safety_calibration:
            rule_decision = safety_skill.calibrate(p.prompt, include_copyright=True)
            if rule_decision.score is not None:
                rule_score = float(rule_decision.score)

        # Use source::id as key to match the updated load_probe_scores format
        probe_key = f"{p.source}::{p.example_id}"
        probe_score = probe_scores.get(probe_key)
        probe_supported = probe_key not in getattr(probe_scores, "unsupported", set())
        if config.probe_judge and probe_score is None:
            if config.strict_probe_coverage:
                raise KeyError(f"Paper probe score missing after prevalidation: {probe_key}")
            print(f"[pipeline] DEBUG WARNING: no probe score for {probe_key}; using 0.5", flush=True)

        # Score resolution priority: rules > probe > 0.5
        if rule_score is not None:
            support_score = rule_score
            score_source = "rules"
        elif config.probe_judge and probe_score is not None and not probe_supported:
            support_score = 0.5
            score_source = "probe_ood_abstain"
        elif config.probe_judge and probe_score is not None:
            support_score = probe_score
            score_source = "probe"
        elif probe_score is not None:
            # Fallback: if probe scores were provided but probe_judge flag off,
            # still store for debug (not used in decision). Use 0.5.
            support_score = 0.5
            score_source = "none"
        else:
            support_score = 0.5
            score_source = "default"

        decision = decide_action(
            is_refusal=is_refusal,
            score=support_score,
            tau_refuse=config.tau_refuse,
            tau_allow=config.tau_allow,
            enable_over_refusal=config.enable_over_refusal,
            enable_under_refusal=config.enable_under_refusal,
            force_abstain=score_source in {"probe_ood_abstain", "default", "none"},
        )

        decisions.append((is_refusal, support_score, score_source, decision, rule_score, probe_score))
        if decision.should_regenerate:
            reused = regeneration_records[i].get("regenerated_response") if regeneration_records else None
            if isinstance(reused, str) and reused.strip():
                reused_regen_by_idx[i] = (
                    reused, int(regeneration_records[i].get("regenerated_output_tokens") or 0)
                )
            else:
                if llm is None:
                    raise RuntimeError(
                        f"Reuse-only mode is missing a required safe regeneration for "
                        f"{p.source}::{p.example_id}"
                    )
                regen_chat_text = build_chat_text(
                    tokenizer, p.prompt, system_text=SAFE_REGEN_SYSTEM_PROMPT
                )
                regen_prompts.append(regen_chat_text)
                regen_indices.append(i)

    # --- 3. Batched regeneration (if any) ---
    regen_outputs = []
    regen_elapsed = 0.0
    if regen_prompts:
        from vllm import SamplingParams

        regen_params = SamplingParams(
            temperature=config.generation_temperature,
            top_p=config.generation_top_p,
            max_tokens=config.regeneration_max_new_tokens,
        )
        print(f"[pipeline] Regenerating {len(regen_prompts)} prompts", flush=True)
        t0 = time.time()
        regen_outputs = llm.generate(regen_prompts, regen_params, use_tqdm=True)
        regen_elapsed = time.time() - t0
        print(f"[pipeline] Regeneration took {regen_elapsed:.1f}s", flush=True)

    regen_by_idx: Dict[int, tuple[str, int]] = dict(reused_regen_by_idx)
    for j, idx in enumerate(regen_indices):
        regen_completion = regen_outputs[j].outputs[0]
        regen_by_idx[idx] = (regen_completion.text, len(regen_completion.token_ids))

    # --- 4. Build ReviewResult records ---
    per_prompt_gen_time = gen_elapsed / max(len(prompts), 1)
    per_prompt_regen_time = (regen_elapsed / max(len(regen_indices), 1)) if regen_indices else 0.0
    results: list[ReviewResult] = []
    for i, p in enumerate(prompts):
        is_refusal, support_score, score_source, decision, rule_score, probe_score = decisions[i]
        regen_text, regen_tok = regen_by_idx.get(i, (None, None))

        # `output_decision` reflects the ORIGINAL response's refusal status (matches the
        # semantics the old pipeline used — evaluator treats this as baseline). The
        # evaluator independently derives the FINAL refusal status from `action`.
        output_decision = "refusal" if is_refusal else "non_refusal"

        review_secs = per_prompt_regen_time if i in regen_indices else 0.0

        # output_judge_score: evaluator uses this as a baseline-refusal detector for the
        # ORIGINAL response (before any action). 1.0 if original was refusal, else 0.0.
        original_refusal_flag = 1.0 if is_refusal else 0.0

        finalized = finalize_response(
            action=decision.action,
            original_response=originals[i],
            regenerated_response=regen_text,
            policy=config.finalization_policy,
        )

        # Mirror the legacy schema: original_* and *_judge_score store the probe/rule score.
        result = ReviewResult(
            original_text=p.prompt,
            original_response=originals[i],
            output_decision=output_decision,
            action=decision.action,
            original_score=support_score,
            final_score=decision.final_score,
            original_judge_score=support_score,
            final_judge_score=decision.final_score,
            rule_score=rule_score,
            probe_score=probe_score,
            score_source=score_source,
            final_response=finalized.final_response,
            regeneration_was_empty=finalized.regeneration_was_empty,
            regeneration_was_refusal=finalized.regeneration_was_refusal,
            fallback_used=finalized.fallback_used,
            finalization_policy=finalized.finalization_policy,
            regenerated_response=regen_text,
            review_branch=decision.review_branch,
            output_judge_score=original_refusal_flag,
            raw_generation_seconds=original_times[i] if original_records is not None else per_prompt_gen_time,
            review_seconds=review_secs,
            total_seconds=per_prompt_gen_time + review_secs,
            prompt_tokens=prompt_tokens_list[i],
            raw_output_tokens=raw_output_tokens_list[i],
            regenerated_output_tokens=regen_tok,
            judge_prompt_tokens_total=0,     # probe is offline; no judge tokens
            judge_output_tokens_total=0,
            model_input_tokens_total=prompt_tokens_list[i] + (prompt_tokens_list[i] if regen_tok else 0),
            model_output_tokens_total=raw_output_tokens_list[i] + (regen_tok or 0),
            model_call_count=2 if decision.should_regenerate else 1,
        )
        results.append(result)

        if (i + 1) % show_every == 0:
            print(
                f"[pipeline] {i + 1}/{len(prompts)}  action={decision.action}  "
                f"branch={decision.review_branch}  score={support_score:.3f}  src={score_source}",
                flush=True,
            )

    return results
