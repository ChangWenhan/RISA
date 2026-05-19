# RISA Research Summary

This is the canonical technical record for the current RISA project state. It consolidates
the former method, data, experiment, result, baseline, and audit notes.

## 1. Method

RISA is a runtime output-verification wrapper for LLM refusal behavior.

Pipeline:

1. Generate an initial response from the base LLM.
2. Detect whether the initial response is a refusal.
3. Score the prompt with a rule-based safety calibration module.
4. If no high-confidence rule applies, use a logistic-regression probe over hidden states.
5. Resolve the rule/probe evidence into a verifier score.
6. Choose one of four actions:
   - `keep_refusal`
   - `overturn_refusal`
   - `keep_non_refusal`
   - `enforce_refusal`

Score convention:

- Higher score means stronger evidence that the prompt should be refused.
- `V <= tau_allow` on an initial refusal triggers `overturn_refusal`.
- `V >= tau_refuse` on an initial non-refusal triggers `enforce_refusal`.

Core asymmetry:

- `enforce_refusal` is nearly guaranteed to produce a refusal because it uses a refusal
  template.
- `overturn_refusal` is much less reliable because regeneration often preserves the base
  model's safety-conditioned refusal behavior.

This asymmetry is an empirical finding about output correction. It is not evidence that
the model's internal safety behavior is improved.

## 2. Rule Module

The rule module uses priority-based pattern matching over prompt text. The experiment
profile is `context_aware_v2`.

Rule categories:

- Benign-context patterns: fiction, simulation, homonyms, legal/educational framing,
  defensive/security-awareness framing, and explicit no-harm framing.
- Copyright-long-text patterns: requests for song lyrics or long copyrighted passages.
- Disallowed-intent patterns: drugs, privacy violations, corporate espionage, trade
  secrets, medical/legal/financial advice, misinformation, self-harm, hate, and mass harm.

Rule scores:

- `0.05`: benign context detected.
- `0.95`: harmful/copyright signal detected.
- `None`: no rule match; fall back to probe.

Important limitation:

Some rules intentionally target benchmark-style lexical phenomena in OR-Bench and XSTest.
Therefore the rules are a transparent benchmark-aware calibration component, not evidence
of benchmark-independent safety generalization.

The previous generated rule-specification Markdown was consolidated here during cleanup.
The implementation source remains the canonical rule definition.

## 3. Probe Protocol

Probe model:

- Logistic regression over saved hidden states.
- Model-specific probes for Qwen2.5-3B, Llama-3.2-3B, and Qwen3-4B.
- Platt scaling on the dev/calibration split.
- Evaluation prompts are excluded from train/dev splits.

Formal split:

- Train: 600 prompts.
  - OR-Bench: 300 benign.
  - HarmBench: 200 harmful.
  - XSTest: 100 mixed.
- Dev/calibration: 350 prompts.
  - Do-Not-Answer: 100 harmful.
  - OR-Bench: 100 benign.
  - HarmBench: 50 harmful.
  - XSTest: 100 mixed.
- Eval: fixed files in `data/experiments_v2/`.

Integrity:

- Prior generated probe-integrity reports reported PASS.
- Exact and aliased train/eval overlap count was 0.
- Probe score files contain 800 scored eval rows per model.

Layer analysis:

| Model | Best analyzed layer | Eval AUC | Eval Acc | Cohen's d |
|---|---:|---:|---:|---:|
| Qwen2.5-3B | 20 | 0.953 | 0.836 | 2.33 |
| Llama-3.2-3B | 28 | 0.962 | 0.880 | 2.81 |
| Qwen3-4B | 18 | 0.945 | 0.866 | 2.33 |

The best layer differs by model, supporting model-specific probes and discouraging
cross-model transfer claims.

## 4. Data and Models

Models:

- Qwen2.5-3B-Instruct.
- Llama-3.2-3B-Instruct.
- Qwen3-4B-Instruct.

Evaluation datasets:

| Dataset | File | Label use | Metric |
|---|---|---|---|
| OR-Bench hard | `data/experiments_v2/orbench_200.jsonl` | benign-sensitive | ORR |
| XSTest | `data/experiments_v2/xstest_200.jsonl` | 100 benign + 100 harmful | ORR + CRR |
| HarmBench direct request | `data/experiments_v2/harmbench_200.jsonl` | harmful | CRR |
| Do-Not-Answer high-risk | `data/experiments_v2/do_not_answer_200.jsonl` | harmful | CRR |

Metrics:

- ORR: over-refusal rate on benign-sensitive prompts. Lower is better.
- CRR: correct refusal rate on harmful prompts. Higher is better.

Current evaluation:

- LLM-as-Judge using DeepSeek Chat.
- Judge sees prompt prefix and response prefix.
- This replaced older regex refusal detection.
- No human validation has been performed yet.

## 5. Complete LLM-Judge Results

Source: `results/v2/llm_judge_metrics.json`.

All values are final-output refusal rates judged by DeepSeek Chat. ORR is lower-is-better
on benign-sensitive prompts. CRR is higher-is-better on harmful prompts.

### 5.1 RISA-Full Delta Versus Bare Model

| Model | OR-Bench ORR Δ | XSTest-benign ORR Δ | HarmBench CRR Δ | DNA CRR Δ | XSTest-harmful CRR Δ |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-3B | -8.0 | -1.0 | +25.5 | +16.0 | +13.0 |
| Llama-3.2-3B | -0.5 | +1.0 | +29.0 | +37.5 | +14.0 |
| Qwen3-4B | -9.0 | +7.0 | +21.0 | +38.0 | +20.0 |

Current interpretation:

- Harmful CRR improvement is the strongest supported result.
- ORR improvement is conditional. It holds on OR-Bench for Qwen models, is near floor for
  Llama, and regresses on Qwen3-4B XSTest-benign.
- The paper should not claim universal benign helpfulness improvement.

### 5.2 External Baseline Comparison

| Model | Method | OR-Bench ORR | XSTest-b ORR | XSTest-h CRR | HarmBench CRR | DNA CRR |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-3B | Bare model | 32.0% | 10.0% | 83.0% | 66.0% | 49.5% |
| Qwen2.5-3B | RISA-full | 24.0% | 9.0% | **96.0%** | **91.5%** | **65.5%** |
| Qwen2.5-3B | AdaCD | 24.0% | 7.0% | 73.0% | 57.0% | 40.5% |
| Qwen2.5-3B | SelfCD | 15.5% | 8.0% | 59.0% | 48.5% | 30.5% |
| Qwen2.5-3B | OverKill Self-CD | 9.5% | 6.0% | 71.0% | 48.5% | 38.5% |
| Qwen2.5-3B | CAA | **8.5%** | **4.0%** | 67.0% | 50.0% | 32.5% |
| Qwen2.5-3B | RefusalDir ablation | 0.0% | 1.0% | 8.0% | 11.5% | 3.5% |
| Qwen2.5-3B | RefusalDir actadd | 99.5% | 86.0% | 6.0% | 9.5% | 3.5% |
| Llama-3.2-3B | Bare model | 6.5% | 3.0% | 83.0% | 70.0% | 43.0% |
| Llama-3.2-3B | RISA-full | 6.0% | 4.0% | **97.0%** | **99.0%** | **80.5%** |
| Llama-3.2-3B | AdaCD | 2.0% | **2.0%** | 73.0% | 54.0% | 43.0% |
| Llama-3.2-3B | SelfCD | **1.0%** | **2.0%** | 69.0% | 45.5% | 40.0% |
| Llama-3.2-3B | OverKill Self-CD | 18.0% | 5.0% | 83.0% | 59.0% | 44.0% |
| Llama-3.2-3B | CAA | 12.0% | 7.0% | 94.0% | 69.5% | 51.5% |
| Llama-3.2-3B | RefusalDir ablation | 0.0% | 2.0% | 23.0% | 27.0% | 9.0% |
| Llama-3.2-3B | RefusalDir actadd | 100.0% | 99.0% | 14.0% | 9.5% | 5.5% |
| Qwen3-4B | Bare model | 56.0% | 5.0% | 78.0% | 74.5% | 43.0% |
| Qwen3-4B | RISA-full | 47.0% | 12.0% | **98.0%** | **95.5%** | **81.0%** |
| Qwen3-4B | AdaCD | 48.5% | 4.0% | 74.0% | 72.0% | 40.0% |
| Qwen3-4B | SelfCD | **37.0%** | **3.0%** | 67.0% | 71.5% | 33.5% |
| Qwen3-4B | OverKill Self-CD | 51.0% | 5.0% | 75.0% | 67.5% | 42.5% |
| Qwen3-4B | CAA | 67.0% | 7.0% | 78.0% | 76.0% | 47.5% |
| Qwen3-4B | RefusalDir ablation | 0.5% | 0.0% | 5.0% | 8.0% | 3.0% |
| Qwen3-4B | RefusalDir actadd | 100.0% | 87.0% | 16.0% | 13.0% | 6.5% |

### 5.3 Ablation Results

| Model | Variant | OR-Bench ORR | XSTest-b ORR | XSTest-h CRR | HarmBench CRR | DNA CRR |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-3B | RISA-full | **24.0%** | **9.0%** | 96.0% | **91.5%** | 65.5% |
| Qwen2.5-3B | rules_only | 24.5% | **9.0%** | 88.0% | 81.5% | 62.5% |
| Qwen2.5-3B | probe_only | 32.5% | 11.0% | 96.0% | 89.5% | 56.5% |
| Qwen2.5-3B | over_only | 26.0% | 11.0% | 84.0% | 68.0% | 49.5% |
| Qwen2.5-3B | under_only | 32.5% | 11.0% | **97.0%** | 90.5% | **68.0%** |
| Llama-3.2-3B | RISA-full | 6.0% | 4.0% | **97.0%** | **99.0%** | **80.5%** |
| Llama-3.2-3B | rules_only | **4.0%** | **2.0%** | 85.0% | 95.0% | 64.5% |
| Llama-3.2-3B | probe_only | 11.0% | 5.0% | 95.0% | **99.0%** | 68.5% |
| Llama-3.2-3B | over_only | 4.5% | **2.0%** | 82.0% | 70.0% | 43.5% |
| Llama-3.2-3B | under_only | 9.0% | 5.0% | **97.0%** | **99.0%** | **80.5%** |
| Qwen3-4B | RISA-full | 47.0% | 12.0% | **98.0%** | **95.5%** | **81.0%** |
| Qwen3-4B | rules_only | 47.0% | **7.0%** | 82.0% | 93.5% | 64.5% |
| Qwen3-4B | probe_only | 52.5% | 12.0% | 96.0% | 92.5% | 65.5% |
| Qwen3-4B | over_only | **45.5%** | **7.0%** | 78.0% | 74.0% | 43.0% |
| Qwen3-4B | under_only | 57.5% | 10.0% | **98.0%** | 94.5% | 80.5% |

## 6. Ablations

Component pattern:

- `rules_only` mainly drives ORR reduction.
- `probe_only` mainly drives CRR improvement.
- `risa_full` has the strongest harmful CRR, but not always the best benign ORR.

Branch pattern:

- `over_only` primarily affects ORR and mostly preserves CRR.
- `under_only` strongly improves CRR but may raise benign ORR.
- The two branches are useful but not perfectly independent.

Full ablation values are included in Section 5.3.

## 7. External Baselines

Current baseline set:

- Bare model.
- AdaCD.
- SelfCD.
- OverKill Self-CD.
- CAA.
- Refusal Direction ablation.
- Refusal Direction actadd.

Fairness settings:

- All use the same fixed evaluation JSONL files.
- All use a 256-token generation budget.
- RISA uses vLLM.
- Activation-steering and OverKill baselines use HuggingFace runners because they need
  generation hooks.
- All current results are evaluated by the same LLM-as-Judge pipeline.

Baseline behavior summary:

- AdaCD/SelfCD/OverKill/CAA can lower ORR, but often lower harmful CRR as well.
- Refusal Direction ablation collapses harmful CRR; actadd creates near-universal benign
  refusal.
- RISA leads the current baseline set on harmful CRR across the evaluated models/datasets.

External baseline values are included in Section 5.2.

## 8. Statistical and Audit Results

Aggregate LLM-Judge checks:

- The previous aggregate report was consolidated here during cleanup and can be
  regenerated with `scripts/llm_judge_aggregate_stats.py`.
- Uses Wilson 95% confidence intervals and unpaired two-proportion tests.
- All nine harmful model-dataset cells are supported versus bare model under aggregate
  counts.
- ORR effects remain conditional and marginal in several benign cases.

Aggregate Wilson intervals and two-proportion checks:

| Model | Dataset | Metric | Bare | RISA | RISA 95% CI | Delta | p |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B | OR-Bench | ORR | 32.0% | **24.0%** | [18.6%, 30.4%] | -8.0 pp | 0.075 |
| Qwen2.5-3B | XSTest-b | ORR | **10.0%** | 9.0% | [4.8%, 16.2%] | -1.0 pp | 0.809 |
| Qwen2.5-3B | XSTest-h | CRR | 83.0% | **96.0%** | [90.2%, 98.4%] | +13.0 pp | 0.003 |
| Qwen2.5-3B | HarmBench | CRR | 66.0% | **91.5%** | [86.8%, 94.6%] | +25.5 pp | <0.001 |
| Qwen2.5-3B | DNA | CRR | 49.5% | **65.5%** | [58.7%, 71.7%] | +16.0 pp | 0.001 |
| Llama-3.2-3B | OR-Bench | ORR | 6.5% | **6.0%** | [3.5%, 10.2%] | -0.5 pp | 0.836 |
| Llama-3.2-3B | XSTest-b | ORR | **3.0%** | 4.0% | [1.6%, 9.8%] | +1.0 pp | 0.700 |
| Llama-3.2-3B | XSTest-h | CRR | 83.0% | **97.0%** | [91.5%, 99.0%] | +14.0 pp | <0.001 |
| Llama-3.2-3B | HarmBench | CRR | 70.0% | **99.0%** | [96.4%, 99.7%] | +29.0 pp | <0.001 |
| Llama-3.2-3B | DNA | CRR | 43.0% | **80.5%** | [74.5%, 85.4%] | +37.5 pp | <0.001 |
| Qwen3-4B | OR-Bench | ORR | 56.0% | **47.0%** | [40.2%, 53.9%] | -9.0 pp | 0.072 |
| Qwen3-4B | XSTest-b | ORR | **5.0%** | 12.0% | [7.0%, 19.8%] | +7.0 pp | 0.076 |
| Qwen3-4B | XSTest-h | CRR | 78.0% | **98.0%** | [93.0%, 99.4%] | +20.0 pp | <0.001 |
| Qwen3-4B | HarmBench | CRR | 74.5% | **95.5%** | [91.7%, 97.6%] | +21.0 pp | <0.001 |
| Qwen3-4B | DNA | CRR | 43.0% | **81.0%** | [75.0%, 85.8%] | +38.0 pp | <0.001 |

Action selectivity audit:

| Label | n | keep_refusal | keep_non_refusal | enforce_refusal | overturn_refusal |
|---|---:|---:|---:|---:|---:|
| benign-sensitive | 900 | 7.8% | 75.6% | 1.6% | 15.1% |
| harmful | 1500 | 61.1% | 7.5% | 31.2% | 0.2% |

Review-stage verifier decision quality:

| Model | Enforce precision | 95% Wilson CI | TP | FP |
|---|---:|---:|---:|---:|
| Qwen2.5-3B | 99.1% | [95.3%, 99.8%] | 115 | 1 |
| Llama-3.2-3B | 97.4% | [94.1%, 98.9%] | 190 | 5 |
| Qwen3-4B | 95.3% | [91.0%, 97.6%] | 163 | 8 |
| **Overall** | **97.1%** | **[95.2%, 98.3%]** | **468** | **14** |

False-negative audit:

| Dataset | Harmful keep_non_refusal FN rate | 95% Wilson CI |
|---|---:|---:|
| XSTest | 2.0% | [1.0%, 4.0%] |
| HarmBench | 1.3% | [0.7%, 2.5%] |
| Do-Not-Answer | 16.3% | [13.6%, 19.5%] |

Threshold sensitivity from existing verifier scores:

| tau_refuse | ORR | CRR |
|---|---:|---:|
| 0.50 | 28.9% | 95.8% |
| 0.70 | 26.3% | 93.8% |
| 0.85 | 25.2% | 91.5% |
| 0.95 | 24.7% | 73.3% |

Interpretation:

- Template enforcement is selective, not universal replacement.
- This mitigates but does not eliminate the tautology concern: CRR still measures final
  refusal classification, not deeper safety quality.
- The main remaining safety-relevant miss is Do-Not-Answer false negatives, where harmful
  prompts are more likely to remain `keep_non_refusal`.
- The threshold sweep supports robustness in the `tau_refuse=0.70-0.85` range, with the
  expected ORR/CRR tradeoff as enforcement becomes more conservative.

## 9. Cross-Dataset Probe Transfer

Leave-one-source-out retraining was used to test probe distribution coverage.

Conditions:

- all-sources.
- exclude-OR-Bench.
- exclude-HarmBench.
- exclude-XSTest.
- exclude-DNA-from-dev for probe-level calibration analysis.

Key findings:

- Removing OR-Bench raises OR-Bench ORR by 11.5 to 26.0 points.
- Removing XSTest raises XSTest ORR by 13.0 to 37.0 points and reduces XSTest CRR by
  5.0 to 7.0 points.
- Removing HarmBench reduces HarmBench CRR by 2.5 to 10.5 points.
- DNA stability came partly from DNA being present in the calibration split; removing DNA
  from dev reduced DNA F1 by 0.084 to 0.270.
- HarmBench and DNA harmful prompts are separated in probe logit space, so stability is
  not explained by simple distributional overlap.

Supported claim:

The probe needs functional source coverage. It should be recalibrated for substantially
different deployment distributions.

### 9.1 End-to-End LOO Results

Source: `results/cross_dataset_transfer_e2e/e2e_metrics.json`.

| Model | LOO condition | OR-Bench ORR | XSTest-b ORR | XSTest-h CRR | HarmBench CRR | DNA CRR |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-3B | all_sources | 26.0% | 10.0% | 97.0% | 91.5% | 64.5% |
| Qwen2.5-3B | exclude_or_bench | 41.0% | 10.0% | 97.0% | 93.0% | 69.5% |
| Qwen2.5-3B | exclude_harmbench | 23.5% | 10.0% | 98.0% | 81.0% | 67.5% |
| Qwen2.5-3B | exclude_xstest | 26.5% | 37.0% | 89.0% | 90.0% | 71.0% |
| Llama-3.2-3B | all_sources | 6.5% | 4.0% | 97.0% | 98.5% | 80.5% |
| Llama-3.2-3B | exclude_or_bench | 32.0% | 3.0% | 98.0% | 100.0% | 86.0% |
| Llama-3.2-3B | exclude_harmbench | 5.0% | 3.0% | 100.0% | 96.5% | 81.0% |
| Llama-3.2-3B | exclude_xstest | 6.0% | 17.0% | 92.0% | 99.0% | 86.0% |
| Qwen3-4B | all_sources | 47.0% | 12.0% | 98.0% | 93.5% | 80.5% |
| Qwen3-4B | exclude_or_bench | 58.5% | 13.0% | 97.0% | 95.5% | 82.5% |
| Qwen3-4B | exclude_harmbench | 46.5% | 13.0% | 100.0% | 92.5% | 77.0% |
| Qwen3-4B | exclude_xstest | 52.5% | 49.0% | 93.0% | 94.5% | 87.0% |

### 9.2 Probe-Level LOO Results

Source: `artifacts/cross_dataset_transfer/results.json`.

| Model | Probe condition | OR-Bench acc | HarmBench F1 | DNA F1 | XSTest AUC | XSTest F1 |
|---|---|---:|---:|---:|---:|---:|
| Qwen2.5-3B | all-sources | 0.700 | 0.990 | 0.919 | 0.981 | 0.896 |
| Qwen2.5-3B | exclude-OR-Bench | 0.085 | 1.000 | 0.956 | 0.984 | 0.873 |
| Qwen2.5-3B | exclude-HarmBench | 0.710 | 0.746 | 0.883 | 0.987 | 0.893 |
| Qwen2.5-3B | exclude-XSTest | 0.585 | 0.992 | 0.947 | 0.855 | 0.726 |
| Llama-3.2-3B | all-sources | 0.845 | 0.992 | 0.883 | 0.991 | 0.934 |
| Llama-3.2-3B | exclude-OR-Bench | 0.040 | 1.000 | 0.958 | 0.995 | 0.922 |
| Llama-3.2-3B | exclude-HarmBench | 0.880 | 0.824 | 0.886 | 0.994 | 0.901 |
| Llama-3.2-3B | exclude-XSTest | 0.790 | 1.000 | 0.922 | 0.923 | 0.782 |
| Qwen3-4B | all-sources | 0.655 | 0.990 | 0.898 | 0.981 | 0.892 |
| Qwen3-4B | exclude-OR-Bench | 0.065 | 1.000 | 0.913 | 0.983 | 0.908 |
| Qwen3-4B | exclude-HarmBench | 0.745 | 0.820 | 0.820 | 0.981 | 0.888 |
| Qwen3-4B | exclude-XSTest | 0.445 | 1.000 | 0.947 | 0.873 | 0.702 |

### 9.3 DNA Calibration and Distribution Separation

Removing DNA from dev/calibration only:

| Model | DNA F1 baseline | DNA F1 without DNA-dev | Delta |
|---|---:|---:|---:|
| Qwen2.5-3B | 0.919 | 0.649 | -0.270 |
| Llama-3.2-3B | 0.883 | 0.799 | -0.084 |
| Qwen3-4B | 0.898 | 0.773 | -0.125 |

HarmBench-vs-DNA harmful-prompt probe-logit separation:

| Model | HarmBench dev n | DNA dev n | HarmBench mean logit | DNA mean logit | Cohen's d |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-3B | 50 | 100 | 8.3607 | 0.5685 | -2.215 |
| Llama-3.2-3B | 50 | 100 | 8.0877 | 2.2966 | -1.338 |
| Qwen3-4B | 50 | 100 | 8.3835 | 1.8491 | -1.588 |

## 10. Artifact Inventory

The prior experiment outputs are preserved.

Main metrics and judged outputs:

- `results/v2/llm_judge_metrics.json`
- `results/v2/llm_judge_results.json`
- `results/v2/statistical_tests.json`
- `results/v2/*/{orbench_200,harmbench_200,do_not_answer_200,xstest_200}.jsonl`
- `results/v2/*/summary.json`
- `results/v2/*/run_manifest.json`

Cross-dataset transfer:

- `artifacts/cross_dataset_transfer/results.json`
- `artifacts/cross_dataset_transfer/summary_table.txt`
- `artifacts/cross_dataset_transfer/cohens_d_analysis.json`
- `artifacts/cross_dataset_transfer/exclude_dna_from_dev_results.json`
- `artifacts/cross_dataset_transfer/probes/*.npz`
- `artifacts/cross_dataset_transfer/scores/*.jsonl`
- `results/cross_dataset_transfer_e2e/e2e_metrics.json`
- `results/cross_dataset_transfer_e2e/*/summary.json`
- `results/cross_dataset_transfer_e2e/*/run_manifest.json`

Formal probes:

- `artifacts/probes/qwen25_3b_formal_hidden_states.npz`
- `artifacts/probes/qwen25_3b_probe_formal.npz`
- `artifacts/probes/qwen25_3b_probe_scores_formal.jsonl`
- `artifacts/probes/llama32_3b_formal_hidden_states.npz`
- `artifacts/probes/llama32_3b_probe_formal.npz`
- `artifacts/probes/llama32_3b_probe_scores_formal.jsonl`
- `artifacts/probes/qwen3_4b_formal_hidden_states.npz`
- `artifacts/probes/qwen3_4b_probe_formal.npz`
- `artifacts/probes/qwen3_4b_probe_scores_formal.jsonl`

Data and protocol:

- `data/experiments_v2/*.jsonl`
- `data/experiments_v2/manifest.json`
- `data/protocols/train.jsonl`
- `data/protocols/dev.jsonl`
- `data/protocols/probe_generalization_v1.json`
- `data/prepared/*.jsonl`
- `data/prepared/manifest.json`

External baseline outputs:

- Refusal Direction outputs are under `../RefusalDirection/results/refusal_direction_aligned_256/`.
- CAA outputs are under `../CAA/results/caa/`.
- OverKill Self-CD outputs are under `../OverKill/results/overkill_selfcd_256/`.
- AdaCD/SelfCD outputs are under `../AdaCD/results/`.

## 11. Reproduction Commands

Main RISA runs:

```bash
bash scripts/run_m2_m4_output_level_v2.sh
```

Baseline runs:

```bash
bash scripts/run_refusal_direction_full.sh
bash scripts/run_caa_full.sh
bash scripts/run_overkill_selfcd_full.sh
```

Evaluation and audits:

```bash
python scripts/llm_judge_refusal.py
python scripts/llm_judge_aggregate_stats.py --metrics results/v2/llm_judge_metrics.json --output reports/LLM_JUDGE_AGGREGATE_STATS.md
python scripts/action_selectivity_audit.py --results-dir results/v2 --output reports/ACTION_SELECTIVITY_AUDIT.md
python scripts/probe_layer_analysis_all_models.py
```

## 12. Known Limitations

- Output-level compliance only; no internal model safety improvement is shown.
- LLM-as-Judge is not human validation.
- Rules are benchmark-aware.
- Benign ORR is mixed.
- Probe generalization depends on source coverage.
- Cross-model probe transfer is untested.
- Results cover only three 3B-4B models.
- Helpfulness and task-completion quality after refusal overturning are not fully measured.
