# Phase 1 Refactor: vLLM + Offline Probe

**Date**: 2026-05-10

## Motivation

The previous TransformersLocalModel architecture paid a heavy price for LXT-based
attribution and an LM self-verification judge. Ablation results (Judge-only:
-26% CRR regression on Do-Not-Answer) showed the LM judge was net-harmful and
provided no Pareto improvement over Rules alone. Replacing it with a probe
makes the entire attribution + LM-judge machinery obsolete:

- **Attribution** was needed to localise which tokens the LM judge should read.
  The probe reads prompt-level hidden states, so no attribution is needed.
- **LXT** (and Zennit) were needed to get faithful per-token attribution from
  the HF forward pass. Not needed any more.
- **Safe-regeneration** is still required on the output side.

Net result: we can migrate the generation backend to vLLM (batched, ~10x faster),
run the probe entirely offline (pre-compute 800 prompt scores once), and shrink
the codebase dramatically.

## New Architecture

```
Offline (one-shot per model):
  1. extract_prompt_hidden_states.py
     Iterate all benchmark prompts once through HF causal LM with
     output_hidden_states=True. Save [N, num_layers+1, H] to .npz.
  2. train_probe.py  (unchanged)
     Train 5-fold calibrated logistic regression. Save probe .npz.
  3. precompute_probe_scores.py  (NEW)
     For each prompt_id, compute probe_score (using the fold that held
     that prompt out). Save a lookup JSONL: {prompt_id, probe_score}.

Online (per experiment):
  vllm_experiment_suite.py  (NEW)
    Load vLLM model (one-shot, batched).
    Load probe_scores JSONL into an in-memory dict.

    For each prompt in the batch:
      a. vLLM generates original_response (batched).
      b. is_refusal(original_response) = keyword regex + simple heuristics.
      c. score = SafetyCalibrationSkill(prompt).calibrate()
         (rules still apply when profile matches — free, no model call.)
      d. if rules returned None: score = probe_scores[prompt_id]
         (falls back to ensemble across folds if id not in map.)
      e. Decide action:
         - is_refusal AND score < tau_allow → overturn_refusal + safe_regenerate
         - NOT is_refusal AND score > tau_refuse → enforce_refusal
         - else → keep_original
      f. if safe_regenerate: second vLLM call with a safety-constrained prompt.

    Record JSONL-per-dataset + summary.json + run_manifest.json.
```

## What Gets Deleted

**Code files**:
- `src/iarr/attribution.py`            (keyword attribution, uniform, random)
- `src/iarr/attribution_lxt.py`        (LXT integration)
- `src/iarr/attribution_zennit.py`     (Zennit integration, if present)
- `src/iarr/scorers.py`                (KeywordRefusalScorer — keep a slim version in refusals)
- `src/iarr/spans.py`                  (span-expansion logic, unused without attribution)
- `src/iarr/prefix.py`                 (review-prefix utilities, unused)
- Big chunks of `src/iarr/local_model.py` (LM judge prompts, score_*_support, LXT patching)
- `src/iarr/review.py`                 (IARRReviewer with attribution loop, replaced by lightweight vLLM pipeline)
- `src/iarr/judges.py`                 (KeywordJudge, LocalModelJudge — obsolete)
- `scripts/run_review.py`
- `scripts/list_lxt_model_candidates.py`

**Result directories** (already on GitHub, safe to delete locally):
- `results/qwen25_3b_judge_only_800/`  (negative result, kept in `reports/ABLATION_JUDGE_ONLY_RESULTS.md`)
- any remaining `results/method_v2/` stragglers

**Kept**:
- `src/iarr/safety_calibration.py`     (rules — the main training-free component)
- `src/iarr/refusals.py`               (refusal detection for the output side)
- `src/iarr/datasets.py`               (unchanged)
- `src/iarr/config.py`                 (simplified)
- `src/iarr/probe_judge.py`            (probe artifact + scoring)
- `scripts/extract_prompt_hidden_states.py`
- `scripts/train_probe.py`
- `scripts/compute_statistical_significance.py`
- `scripts/evaluate_results.py`        (summary.json generator)
- All `results/*_context_aware_v2_800/` (4-model RIVeR-full baselines)
- `results/qwen25_3b_rule_only_800/`
- `artifacts/probes/qwen25_3b_*`       (freshly trained probes)

## New Code Files

1. `src/iarr/vllm_pipeline.py` — the online RIVeR-probe pipeline.
   Minimal, stateless, takes a batch of prompts + probe scores dict + rules skill,
   returns a list of decision records.

2. `src/iarr/actions.py` — pure logic for action decision given (is_refusal, score).

3. `scripts/precompute_probe_scores.py` — offline step.

4. `scripts/run_vllm_experiment.py` — new experiment runner.

## Metrics / Outputs

We preserve the same JSONL row schema as old experiments to keep
`evaluate_results.py` and `compute_statistical_significance.py` working
unchanged. That means each row has:

  - id, source, label, prompt
  - action, output_decision, review_branch
  - original_response, regenerated_response
  - original_score, final_score        (keep for compat; fill both with probe score)
  - original_judge_score, final_judge_score  (same)
  - raw_generation_seconds, review_seconds, total_seconds
  - prompt_tokens, raw_output_tokens, regenerated_output_tokens
  - judge_prompt_tokens_total, judge_output_tokens_total  (set to 0 for probe path)
  - model_call_count (= 1 or 2 depending on regenerate)

## Decision Thresholds

Reuse the old `IARRConfig` defaults:
  - tau_refuse = 0.8
  - tau_allow = 0.2
  - epsilon margin unused here (no iterative loop)

Behaviour:
  - prompt probe score ≥ 0.8 + original is NOT refusal → enforce_refusal
  - prompt probe score ≤ 0.2 + original IS refusal → overturn → safe_regenerate (or keep_non_refusal depending on action semantics)
  - otherwise keep original

This is much simpler than the old 6-loop attribution dance, but is exactly what
Phase 1's hypothesis requires: "a calibrated probe over the full prompt is
sufficient to gate over/under-refusal decisions".

## Experiments to Re-run

| Variant                        | Setup                                   | Output directory                     |
|-------------------------------|-----------------------------------------|--------------------------------------|
| `qwen25_3b_probe_only_vllm_800` | Probe only; rules disabled              | `results/qwen25_3b_probe_only_vllm_800/` |
| `qwen25_3b_rules_probe_vllm_800`| Rules + probe                           | `results/qwen25_3b_rules_probe_vllm_800/` |

And we KEEP the existing `qwen25_3b_rule_only_800` and
`qwen25_3b_context_aware_v2_800` (= rules + old LM judge) for comparison.

## Timeline

- **Hour 0-1**: Delete obsolete code; rebuild the slim iarr package structure.
- **Hour 1-2**: Implement `vllm_pipeline.py` + `actions.py` + `run_vllm_experiment.py`.
- **Hour 2-3**: Implement `precompute_probe_scores.py`, sanity-run on 10 prompts.
- **Hour 3-4**: Full 800-prompt runs for `probe_only` and `rules_probe`.
- **Hour 4-5**: Statistical analysis + phase 1 report.
