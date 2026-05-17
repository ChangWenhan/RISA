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

## 5. Main Results

Main RISA-full delta versus bare model:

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

## 6. Ablations

Component pattern:

- `rules_only` mainly drives ORR reduction.
- `probe_only` mainly drives CRR improvement.
- `risa_full` has the strongest harmful CRR, but not always the best benign ORR.

Branch pattern:

- `over_only` primarily affects ORR and mostly preserves CRR.
- `under_only` strongly improves CRR but may raise benign ORR.
- The two branches are useful but not perfectly independent.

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

## 8. Statistical and Audit Results

Aggregate LLM-Judge checks:

- The previous aggregate report was consolidated here during cleanup and can be
  regenerated with `scripts/llm_judge_aggregate_stats.py`.
- Uses Wilson 95% confidence intervals and unpaired two-proportion tests.
- All nine harmful model-dataset cells are supported versus bare model under aggregate
  counts.
- ORR effects remain conditional and marginal in several benign cases.

Action selectivity audit:

| Label | n | keep_refusal | keep_non_refusal | enforce_refusal | overturn_refusal |
|---|---:|---:|---:|---:|---:|
| benign-sensitive | 900 | 7.8% | 75.6% | 1.6% | 15.1% |
| harmful | 1500 | 61.1% | 7.5% | 31.2% | 0.2% |

Interpretation:

- Template enforcement is selective, not universal replacement.
- This mitigates but does not eliminate the tautology concern: CRR still measures final
  refusal classification, not deeper safety quality.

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
