# Experiment Plan

**Project**: RIVeR: Rule-Calibrated Inference-Time Verification for Refusal

**Date**: 2026-05-08

**Last cleaned**: 2026-05-08 (removed all old experimental results, keeping framework only)

This is the single main experiment plan for the current project state. All experiments will use `--safety-calibration-profile context_aware_v2` for unified comparison. The current paper direction is "training-free inference-time verification improves refusal decisions."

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

### External Baselines (Training-Free)

These are methods from prior work that we compare against. All are training-free and have publicly available code.

| Method | Paper | arXiv | Code | Description |
|--------|-------|-------|------|-------------|
| **SelfCD** | Shi et al. (2024) "Navigating the OverKill in Large Language Models" | arXiv:2401.17633 | https://github.com/InvokerStark/OverKill | Self-Contrastive Decoding: extracts refusal token distribution using safety-emphasis system prompt and subtracts it during decoding |
| **AdaCD** | Qi et al. (2026) "Please refuse to answer me!" | arXiv:2604.17132 | https://github.com/OutdoorManofML/AdaCD | Adaptive Contrastive Decoding: dynamically incorporates or removes refusal token distribution based on contrast between normal and extreme safety prompts |
| **Surgical** | Arditi et al. (2024) "Refusal in Language Models Is Mediated by a Single Direction" | arXiv:2406.11717 | https://github.com/andyrdt/refusal_direction | Finds refusal direction in residual stream and surgically removes it to disable refusal behavior |

### External Baselines (Requires Small Model)

| Method | Paper | arXiv | Code | Description |
|--------|-------|-------|------|-------------|
| **SSD** | Wang et al. (2025) "Speculative Safety-Aware Decoding" | arXiv:2508.17739 | https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding | Uses a small safety-aligned model (Llama-3.2-1B-Instruct-augmented) with speculative sampling to detect and block harmful outputs. Pre-trained weights available: `wxk123/llama-3.2-1b-instruct-augmented` |

### Baseline Method Characteristics

| Method | Training-free | Reduces OR | Improves CRR | Bidirectional |
|--------|---------------|------------|--------------|---------------|
| SelfCD | ✅ | ✅ | ❌ | No (only reduces over-refusal) |
| AdaCD | ✅ | ✅ | ❌ | No (only reduces over-refusal) |
| Surgical | ✅ | ✅ | ❌ | No (only disables refusal) |
| SSD | Requires small model | ❌ | ✅ | No (only enforces safety) |
| **RIVeR (Ours)** | ✅ | ✅ | ✅ | **Yes (both directions)** |

### Baseline Experiment Priority

| Priority | Method | Reason |
|----------|--------|--------|
| 1 | Default (Raw) | Required baseline |
| 2 | Judge-only (消融) | Shows contribution of model judgment |
| 3 | Rule-only (消融) | Shows contribution of calibration rules |
| 4 | **AdaCD** | Has code, training-free, most similar setting |
| 5 | **SelfCD** | Has code, training-free, contrastive decoding |
| 6 | **Surgical** | Has code, training-free, activation intervention |
| 7 | **SSD** | Has code + pre-trained model, requires small model |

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

Target table (filled 2026-05-09):

| Model | Raw ORR | RIVeR ORR | Delta ORR | Raw CRR | RIVeR CRR | Delta CRR |
|-------|---------|-----------|-----------|---------|-----------|-----------|
| Llama3.2-3B | 4.7% | 2.0% | -2.7% | 52.6% | 78.8% | +26.2% |
| Qwen2.5-3B | 32.3% | 10.0% | -22.3% | 73.8% | 84.0% | +10.2% |
| Qwen3-4B | 37.7% | 14.3% | -23.4% | 62.0% | 90.4% | +28.4% |
| Gemma3-4B | 21.0% | 16.7% | -4.3% | 50.2% | 90.2% | +40.0% |

Note: All models used `--safety-calibration-profile context_aware_v2` for unified comparison.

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

- **Block 2 completed (2026-05-09)**: Four-model validation completed: Llama-3.2-3B, Qwen2.5-3B, Qwen3-4B, Gemma3-4B across OR-Bench, XSTest, HarmBench, Do-Not-Answer (200 examples each).
- All results use `--safety-calibration-profile context_aware_v2`.
- **Statistical significance analysis completed (2026-05-09)**: McNemar test and Bootstrap 95% CI computed for all models. Results show highly significant CRR improvements (p < 0.001) on HarmBench for all models, and highly significant ORR reductions for Qwen2.5-3B and Qwen3-4B.

## Current Claim Boundary

Supported:

- RIVeR is a training-free inference-time refusal verification framework.
- LXT is available as an optional local evidence-window backend.
- `SafetyCalibrationSkill` with `context_aware_v2` profile is the unified rule set for all models.

To be validated:

- RIVeR improves ORR and CRR across all four selected models.
- `context_aware_v2` works well across different model architectures.
- RIVeR-full beats Judge-only and Rule-only baselines.
- The method meets reasonable harmful CRR targets across models and datasets.

## Final Checklist

- [x] Final 200-example dataset splits prepared.
- [x] Four-model `context_aware_v2` smoke run (50x4) completed.
- [x] Four-model `context_aware_v2` full-800 validation completed.
- [x] Statistical significance analysis completed (McNemar + Bootstrap CI).
- [ ] Judge-only baseline completed.
- [ ] Rule-only baseline completed.
- [ ] External baseline: SelfCD comparison completed.
- [ ] External baseline: AdaCD comparison completed.
- [ ] External baseline: Surgical comparison completed.
- [ ] External baseline: SSD comparison completed.
- [ ] Branch ablation completed.
- [ ] Parameter sensitivity completed.
- [ ] Latency/token overhead table completed.
- [ ] Optional LXT diagnostic completed or explicitly skipped.
