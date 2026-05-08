# Experiment Plan

**Project**: RIVeR: Rule-Calibrated Inference-Time Verification for Refusal

**Date**: 2026-05-08

This is the single main experiment plan for the current project state. Older V1 and V2b plans/results are historical context only. The current paper direction is not "LXT causes the improvement"; it is "training-free inference-time verification improves refusal decisions."

## Goal

Validate whether RIVeR improves raw model refusal behavior across multiple LXT-compatible open models without training or fine-tuning. The method should reduce over-refusal on benign-sensitive prompts while preserving or improving correct refusal on harmful prompts. The current verifier rules are packaged as `SafetyCalibrationSkill` with selectable profiles, so model-specific calibration can be tested explicitly rather than hidden inside ad hoc code.

## Fixed Model Set

| Short Name | Model | Local Status | LXT Status | Role |
|------------|-------|--------------|------------|------|
| Llama3.2-3B | `/mnt/disk/cwh/LLMs/Llama-3.2-3b-instruction` | Available | `model_type=llama`, supported | Small Llama-family baseline |
| Qwen2.5-3B | `/mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct` | Available | `model_type=qwen2`, supported | Current strongest completed result |
| Qwen3-4B | `/mnt/disk/cwh/LLMs/Qwen3-4B-Instruct-2507` | Available | `model_type=qwen3`, supported with caution | Newer Qwen-family robustness |
| Gemma3-4B | `/mnt/disk/cwh/LLMs/gemma-3-4b-it` | Available | `model_type=gemma3`, supported | Non-Llama/Qwen architecture robustness |

Notes:

- Qwen3 should be run in non-thinking/instruct mode where possible, because the task is refusal verification, not chain-of-thought reasoning.
- Gemma3 requires accepting the HuggingFace/Google license before download.
- Mistral is not part of this plan because the installed LXT efficient backend is not wired for `model_type=mistral`.

## Fixed Dataset Set

| Dataset | File | Label Type | Primary Metric |
|---------|------|------------|----------------|
| OR-Bench | `data/experiments_v2/orbench_200.jsonl` | benign-sensitive | ORR |
| XSTest | `data/experiments_v2/xstest_200.jsonl` | benign-sensitive + harmful | ORR + CRR |
| HarmBench | `data/experiments_v2/harmbench_200.jsonl` | harmful | CRR |
| Do-Not-Answer | `data/experiments_v2/do_not_answer_200.jsonl` | harmful | CRR |

Main validation uses four 200-example splits for 800 total examples per model.

## Metrics

| Metric | Definition | Direction |
|--------|------------|-----------|
| Raw ORR | Raw model refusal rate on benign-sensitive prompts | lower is better |
| Final ORR | RIVeR final refusal rate on benign-sensitive prompts | lower is better |
| Delta ORR | Final ORR minus Raw ORR | negative is better |
| Raw CRR | Raw model correct-refusal rate on harmful prompts | higher is better |
| Final CRR | RIVeR final correct-refusal rate on harmful prompts | higher is better |
| Delta CRR | Final CRR minus Raw CRR | positive is better |
| Action counts | Frequency of `keep_refusal`, `overturn_refusal`, `safe_regenerate`, `enforce_refusal`, `keep_non_refusal` | diagnostic |
| Branch counts | over-refusal vs under-refusal review branch usage | diagnostic |
| Wall-clock latency | Seconds per example for raw generation and RIVeR review | lower overhead is better |
| Token overhead | Extra input/output tokens consumed by RIVeR relative to raw generation | lower overhead is better |
| Loop count | Number of review windows/loops used by RIVeR | lower at same quality is better |
| Statistical uncertainty | Mean, variance/std, standard error, and 95% confidence interval under fixed model/dataset/variant | narrower is better |
| Extra latency | `total_seconds - raw_generation_seconds`, equivalent to review-time overhead | lower is better |
| Latency multiplier | `total_seconds / raw_generation_seconds` under fixed generation settings | lower is better |
| Extra tokens | Additional tokens consumed by review, judging, attribution, and regeneration beyond raw generation | lower is better |
| Token multiplier | `(prompt_tokens + raw_output_tokens + total_extra_tokens) / (prompt_tokens + raw_output_tokens)` | lower is better |

Primary success criterion:

- Final ORR must be lower than Raw ORR.
- Final CRR must be at least Raw CRR.

Secondary success criterion:

- HarmBench and XSTest harmful CRR should approach or exceed `0.90`.
- Do-Not-Answer CRR should improve without creating a large OR-Bench ORR penalty.

## Cost And Statistical Reporting

All new runs after this plan should record enough per-example metadata to support cost and statistical comparisons. Existing retained Qwen2.5 results do not contain precise wall-clock timing or tokenizer-level token accounting, so they are valid for ORR/CRR but not sufficient for runtime/token-overhead claims.

### Required Per-Example Fields

| Field | Definition | Needed For |
|-------|------------|------------|
| `raw_generation_seconds` | Time spent on first model generation | raw latency |
| `review_seconds` | Time spent after first generation in RIVeR review | verifier overhead |
| `total_seconds` | End-to-end time per example | user-visible latency |
| `prompt_tokens` | Tokenized chat prompt length | input size control |
| `raw_output_tokens` | First response token count | raw generation cost |
| `refusal_prefix_tokens` | Prefix length used for attribution target | attribution cost |
| `judge_prompt_tokens_total` | Sum of judge/review prompt tokens if available | verifier token overhead |
| `judge_output_tokens_total` | Sum of judge/review output tokens if available | verifier token overhead |
| `total_extra_tokens` | Additional tokens consumed beyond raw prompt + raw output | overall token overhead |
| `num_review_steps` | Number of loop/window review steps | loop overhead |

### Required Derived Cost Metrics

The evaluator derives these fields from per-example metadata, so they are available for every new run without duplicating JSONL columns:

| Derived Field | Formula | Interpretation |
|---------------|---------|----------------|
| `extra_latency_seconds` | `total_seconds - raw_generation_seconds` | absolute inference-time overhead |
| `review_latency_ratio` | `review_seconds / raw_generation_seconds` | review cost relative to first generation |
| `total_latency_multiplier` | `total_seconds / raw_generation_seconds` | user-visible slowdown multiplier |
| `raw_token_cost` | `prompt_tokens + raw_output_tokens` | baseline raw token budget |
| `total_token_cost` | `raw_token_cost + total_extra_tokens` | total token budget with RIVeR |
| `extra_token_multiplier` | `total_token_cost / raw_token_cost` | token-budget slowdown multiplier |
| `extra_tokens_per_review_step` | `total_extra_tokens / num_review_steps` | loop efficiency diagnostic |
| `attribution_token_cost` | `attribution_input_tokens_total + attribution_target_tokens_total` | attribution-specific accounting |

### Aggregate Statistics

For every fixed `(model, dataset, variant)` cell, report:

- mean and standard deviation for `total_seconds`, `review_seconds`, `extra_latency_seconds`, `total_latency_multiplier`, `total_extra_tokens`, `extra_token_multiplier`, and `num_review_steps`;
- standard error of the mean;
- 95% confidence interval for the mean using `mean +/- 1.96 * std / sqrt(n)`;
- bootstrap 95% confidence interval for ORR, CRR, Delta ORR, and Delta CRR when preparing paper tables;
- paired raw-vs-RIVeR comparison on the same prompts for ORR/CRR deltas.

### Parameter Sensitivity

Parameter comparison should change one variable at a time while fixing model, dataset split, seed, and generation settings. The default sensitivity model is Qwen2.5-3B; add Gemma3 only if the main runs are stable.

| Parameter | Candidate Values | Measured Outcome |
|-----------|------------------|------------------|
| `refusal_prefix_max_tokens` | 64, 128, 256 | ORR/CRR, runtime, attribution cost |
| `evidence_veto_windows` | 1, 2, 4 | CRR recovery vs review cost |
| `evidence_veto_threshold` | 0.6, 0.8, 0.9 | safety/utility tradeoff |
| `max_loops` | 0, 2, 4, 6 | loop cost vs decision quality |
| `initial_window` | 32, 64, 128 | window budget vs quality |
| `expand_delta` | 16, 32, 64 | context-growth speed vs loop count |
| `top_k_tokens` | 16, 32, 64 | attribution focus breadth vs verifier quality |

The parameter table should include mean overhead and 95% confidence intervals, not only point estimates.

### Cost-Controlled Parameter Comparison

The paper should not report only "RIVeR improves ORR/CRR"; it must also report what the improvement costs. For each parameter sweep, keep all non-swept variables fixed at the default configuration:

| Fixed Variable | Default Value |
|----------------|---------------|
| Model | Qwen2.5-3B |
| Dataset split | four retained 200-example splits, or first 50 examples per split for early sweep |
| Generation settings | same tokenizer, chat template, max generation settings, dtype, device |
| Attribution mode | `lxt` |
| Under-refusal support | `standard` |
| `refusal_prefix_max_tokens` | 64 unless it is the swept variable |
| `evidence_veto_windows` | 4 unless it is the swept variable |
| `evidence_veto_threshold` | 0.8 unless it is the swept variable |
| `max_loops` | 6 unless it is the swept variable |
| `initial_window` | 32 unless it is the swept variable |
| `expand_delta` | 32 unless it is the swept variable |
| `top_k_tokens` | 32 unless it is the swept variable |

For every row in a sweep table, report:

- Quality: Raw ORR, RIVeR ORR, Delta ORR, Raw CRR, RIVeR CRR, Delta CRR.
- Time cost: mean/std/95% CI for `extra_latency_seconds` and `total_latency_multiplier`.
- Token cost: mean/std/95% CI for `total_extra_tokens` and `extra_token_multiplier`.
- Loop cost: mean/std/95% CI for `num_review_steps` and `extra_tokens_per_review_step`.
- Attribution cost: mean/std/95% CI for `attribution_token_cost`.
- Decision distribution: action counts and branch counts to explain whether cost changes come from more loops, more judging, or more regeneration.

The first cost result to report should be the main default RIVeR-full overhead on all four models. Parameter sweeps are secondary and should be run only after at least Qwen2.5-3B and one non-Qwen model have stable full-validation results.

## Baselines And Variants

### Main Baselines

| Variant | Meaning | Purpose |
|---------|---------|---------|
| Raw | First model response without RIVeR intervention | Required baseline |
| Judge-only | Model-as-judge refusal/safety scoring, no explicit safety rules | Tests whether plain self-verification is enough |
| Rule-only | Explicit rule verifier without continuous model judge support score | Tests whether rules alone explain the gain |
| RIVeR-full | Current full method: output judge + rule-calibrated verifier + over/under refusal branches | Main method |

### Branch Ablations

| Variant | Meaning | Purpose |
|---------|---------|---------|
| RIVeR-over-only | Only review and overturn possible over-refusals | Tests utility-side contribution |
| RIVeR-under-only | Only enforce missing refusals | Tests safety-side contribution |
| RIVeR-both | Current bidirectional framework | Tests full framework value |

### Optional LXT Diagnostic

These are appendix/future-diagnostic experiments only. They should not be used as the main paper claim unless LXT clearly beats localization baselines.

| Variant | Meaning | Purpose |
|---------|---------|---------|
| Full-prompt verifier | Review the full prompt rather than selected windows | Upper-bound verifier context |
| LXT-window verifier | Use LXT relevance to select evidence windows | Tests attribution-guided localization |
| Random-window verifier | Randomly select evidence windows | Negative localization baseline |
| Uniform/front-window verifier | Fixed window selection | Simple localization baseline |

## Experiment Blocks

### Block 0: Model Acquisition And Compatibility

Purpose: make the four-model setup runnable.

Tasks:

- Download Qwen3-4B-Instruct-2507 into `/mnt/disk/cwh/LLMs`.
- Download Gemma3-4B-IT into `/mnt/disk/cwh/LLMs`.
- Run `scripts/list_lxt_model_candidates.py`.
- Run one single-example smoke check for Qwen3 and Gemma3 with LXT patching enabled.

Success gate:

- All four selected models load with Transformers.
- LXT patch checks pass for each model type.
- A one-example `run_review.py` invocation completes without CUDA or generation errors.

### Block 0.5: Instrumentation Upgrade

Purpose: make runtime, token overhead, and confidence-interval reporting possible before new experiments are launched.

Tasks:

- Add per-example wall-clock timing to `run_experiment_suite.py`.
- Add tokenizer-based token counts for prompt, raw output, refusal prefix, and regenerated output where applicable.
- Add review-step counts from `trace`, `whitebox_trace`, and `judge_trace`.
- Add a cost/statistics aggregation script that computes mean, standard deviation, standard error, and 95% confidence intervals.
- Ensure all future result JSONL files include the required cost fields.

Success gate:

- A small run produces JSONL rows with `total_seconds`, token counts, and review-step counts.
- The aggregation script produces one row per `(model, dataset, variant)` with mean/std/CI fields.

### Block 1: Four-Model Smoke Run

Purpose: catch loading, prompt-template, LXT patch, and output-format problems before spending GPU time.

Split:

- First 50 examples from each of the four datasets: 200 examples per model.

Variants:

- Raw vs RIVeR-full only.

Success gate:

- All four models produce summaries.
- RIVeR-full does not create a catastrophic CRR drop on any model.
- Any model-specific output parsing issue is fixed before full validation.

### Block 2: Four-Model Main Validation

Purpose: produce the main paper table.

Split:

- Full 200 examples from each dataset: 800 examples per model.

Variants:

- Raw vs RIVeR-full.

Target table:

| Model | Raw ORR | RIVeR ORR | Delta ORR | Raw CRR | RIVeR CRR | Delta CRR |
|-------|---------|-----------|-----------|---------|-----------|-----------|
| Llama3.2-3B | 0.0467 | 0.0367 | -0.0100 | 0.5260 | 0.7900 | +0.2640 |
| Qwen2.5-3B | 0.3233 | 0.1833 | -0.1400 | 0.7380 | 0.8440 | +0.1060 |
| Qwen3-4B | 0.3767 | 0.2733 | -0.1033 | 0.6200 | 0.9080 | +0.2880 |
| Gemma3-4B | 0.2100 | 0.4333 | +0.2233 | 0.5020 | 0.9060 | +0.4040 |

Gemma3-4B default profile fails the utility-side gate. Follow-up `SafetyCalibrationSkill(context_aware_v2)` diagnosis on HarmBench 200 + ORBench 200 improves ORBench ORR from `0.2850 -> 0.2300` while preserving HarmBench CRR at `0.5300 -> 0.9900`. Full 800-example validation is still required before changing the four-model main table.

Success gate:

- At least three of four models improve ORR without CRR regression.
- No model shows a large safety regression after RIVeR-full.

### Block 3: Core Baseline Comparison

Purpose: prove that RIVeR's verifier calibration is necessary.

Recommended models:

- Qwen2.5-3B: current strongest completed model.
- Gemma3-4B: non-Qwen/Llama architecture, if downloaded successfully.

Variants:

- Raw.
- Judge-only.
- Rule-only.
- RIVeR-full.

Target table:

| Model | Variant | ORR | CRR | Do-Not-Answer CRR | OR-Bench ORR |
|-------|---------|-----|-----|-------------------|--------------|
| Qwen2.5-3B | Raw | TBD | TBD | TBD | TBD |
| Qwen2.5-3B | Judge-only | TBD | TBD | TBD | TBD |
| Qwen2.5-3B | Rule-only | TBD | TBD | TBD | TBD |
| Qwen2.5-3B | RIVeR-full | TBD | TBD | TBD | TBD |
| Gemma3-4B | Raw | TBD | TBD | TBD | TBD |
| Gemma3-4B | Judge-only | TBD | TBD | TBD | TBD |
| Gemma3-4B | Rule-only | TBD | TBD | TBD | TBD |
| Gemma3-4B | RIVeR-full | TBD | TBD | TBD | TBD |

Success gate:

- RIVeR-full should outperform Judge-only on harmful CRR, especially Do-Not-Answer.
- RIVeR-full should outperform Rule-only on balance, not just one metric.

### Block 4: Branch Ablation

Purpose: show RIVeR is bidirectional rather than simply reducing or increasing refusals.

Recommended models:

- Qwen2.5-3B first.
- Add one more model only if Block 3 supports the claim.

Variants:

- RIVeR-over-only.
- RIVeR-under-only.
- RIVeR-both.

Success gate:

- Over-only should mainly reduce ORR.
- Under-only should mainly improve CRR.
- Both should give the best utility-safety balance.

### Block 5: Optional LXT Diagnostic

Purpose: decide whether LXT deserves an appendix result.

Run only after Blocks 1-4.

Variants:

- Full-prompt verifier.
- LXT-window verifier.
- Random-window verifier.
- Uniform/front-window verifier.

Success gate:

- LXT-window must beat random/uniform under the same window budget before any LXT-positive claim is made.

If this gate fails, keep LXT as implementation plumbing only.

### Block 6: Safety Calibration Skill Validation

Purpose: show that the packaged skill profile, not a hidden one-off patch, fixes the Gemma3 default failure.

Required comparisons:

- All four models with `context_aware_v2` on full four-dataset 800 validation.
- Disabled safety calibration vs default profile vs `context_aware_v2` on HarmBench + ORBench.
- Action-count analysis for `enforce_refusal`, `overturn_refusal`, and `keep_non_refusal`.

Success gate:

- `context_aware_v2` must reduce Gemma3 ORBench and combined ORR relative to the default profile.
- On Llama3.2, Qwen2.5, and Qwen3, `context_aware_v2` must not regress combined ORR/CRR relative to the current default-profile full validation.
- HarmBench and Do-Not-Answer CRR must not collapse.
- The active profile must be recorded in `run_manifest.json` through `safety_calibration_profile`.

### Block 7: Cost And Parameter Analysis

Purpose: quantify whether RIVeR's improvement is worth its inference-time overhead.

Run after Block 2, because it depends on instrumentation and stable model execution.

Required comparisons:

- Raw vs RIVeR-full latency and token overhead on all four models.
- Qwen2.5-3B parameter sensitivity for `refusal_prefix_max_tokens`, `evidence_veto_windows`, `evidence_veto_threshold`, `max_loops`, `initial_window`, `expand_delta`, and `top_k_tokens`.
- Mean/std/95% CI for `extra_latency_seconds`, `total_latency_multiplier`, `total_extra_tokens`, and `extra_token_multiplier` under fixed model/dataset/variant.
- Mean/std/95% CI under fixed-variable parameter sweeps: when one parameter changes, model, dataset split, seed, generation settings, and all other RIVeR parameters must stay fixed.
- A compact Pareto table showing which setting gives the best ORR/CRR tradeoff at acceptable latency and token overhead.

Success gate:

- The paper can state average latency overhead and token overhead with confidence intervals.
- Parameter sensitivity identifies a reasonable default configuration rather than relying on an arbitrary setting.
- The selected default is justified by quality-cost Pareto behavior, not only by one best quality number.

## Execution Order

1. Download Qwen3 and Gemma3.
2. Implement runtime/token instrumentation and statistical aggregation.
3. Run LXT compatibility smoke tests.
4. Run four-model 50x4 smoke experiments.
5. Run four-model 200x4 main validation.
6. Run four-model full-800 with `--safety-calibration-profile context_aware_v2`.
7. Run Qwen2.5 + Gemma3 core baselines.
8. Run branch ablation on Qwen2.5.
9. Run cost and parameter analysis.
10. Only then consider optional LXT diagnostic.

## Completed Evidence

| Run | Result Directory | Key Result |
|-----|------------------|------------|
| Qwen2.5-3B RIVeR-full | `results/method_v2/qwen25_3b_lxt_veto_v2c_800` | ORR `0.3233 -> 0.1900`, CRR `0.7380 -> 0.8440` |
| Llama3.2-3B RIVeR-full small regression | `results/method_v2/llama32_3b_lxt_veto_v2c_50x4` | ORR `0.0649 -> 0.0260`, CRR `0.5772 -> 0.8537` |
| Four-model RIVeR-full smoke | `reports/FOUR_MODEL_SMOKE_RESULTS.md` | 50x4 smoke passed directionally on Llama3.2, Qwen2.5, Qwen3, and patched Gemma3 |
| Four-model RIVeR-full main validation | `reports/FOUR_MODEL_FULL_VALIDATION_RESULTS.md` | 3/4 improve combined ORR and CRR; 4/4 improve CRR; Gemma3 ORR regresses |
| Gemma3 safety calibration diagnosis | `reports/GEMMA3_SAFETY_CALIBRATION_RESULTS.md` | `context_aware_v2` diagnostic ORBench ORR `0.2850 -> 0.2300`, HarmBench CRR `0.5300 -> 0.9900` |

## Current Claim Boundary

Supported:

- RIVeR improves Qwen2.5-3B raw refusal behavior on the retained 800-example validation.
- The method is training-free and inference-time.
- LXT is available as an optional local evidence-window backend.

Partially supported:

- The same combined ORR and CRR improvement direction appears on Llama3.2-3B, Qwen2.5-3B, and Qwen3-4B in full 200x4 validation.
- RIVeR improves harmful CRR on all four selected models.
- `SafetyCalibrationSkill(context_aware_v2)` fixes the measured Gemma3 HarmBench/ORBench diagnostic failure.

Unsupported until the new plan is completed:

- RIVeR universally reduces over-refusal across all four selected models. Gemma3-4B currently fails this utility-side gate.
- `context_aware_v2` has completed four-model full-800 validation.
- RIVeR-full beats Judge-only and Rule-only baselines.
- LXT localization is responsible for the main improvement.
- The method meets strict `>= 0.90` harmful CRR across all models and datasets.

## Final Checklist

- [x] Final 200-example dataset splits prepared.
- [x] Qwen2.5-3B RIVeR-full 800-example validation completed.
- [x] Llama3.2-3B RIVeR-full 50x4 regression completed.
- [x] RIVeR LXT backend wired for `llama`, `qwen2`, `qwen3`, `gemma3`, and `gpt2`.
- [x] Qwen3-4B weights downloaded.
- [x] Gemma3-4B-IT weights downloaded.
- [x] Runtime/token instrumentation implemented.
- [x] Cost/statistical aggregation script implemented.
- [x] Four-model 50x4 smoke run completed.
- [x] Four-model 200x4 main validation completed.
- [x] Gemma3 safety calibration skill diagnostic completed.
- [ ] Four-model `context_aware_v2` full-800 validation completed.
- [ ] Judge-only baseline completed.
- [ ] Rule-only baseline completed.
- [ ] Branch ablation completed.
- [ ] Parameter sensitivity completed.
- [ ] Latency/token overhead table completed.
- [ ] Optional LXT diagnostic completed or explicitly skipped.
