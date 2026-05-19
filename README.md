# RISA: Runtime Refusal Verification for LLM Outputs

RISA is a weight-preserving inference-time wrapper for correcting refusal behavior in
instruction-tuned LLMs. It does not modify model weights. It generates an initial model
response, checks whether the response is a refusal, scores the prompt with a rule module
and a lightweight hidden-state probe, and then either keeps the response, regenerates it,
or replaces it with a refusal template.

Current project status:

- Paper draft removed for now. The former paper draft directory was deleted during the
  documentation cleanup.
- Canonical documentation is now limited to:
  - `README.md` — this project map.
  - `RESEARCH_SUMMARY.md` — method, data, experiments, results, artifacts, and limits.
  - `AUTO_REVIEW.md` — automatic review conclusions and venue-fit notes.
- Experiment outputs are preserved under `results/`, `artifacts/`, and `data/`.

## Current Claim Boundary

The supported claim is narrow:

> RISA improves output-level refusal compliance on harmful prompts for three 3B-4B
> instruction models under LLM-as-Judge evaluation, while over-refusal improvements are
> dataset-conditional.

**Important Limitations:**

1. **Single Evaluator**: All refusal labels are determined by DeepSeek Chat LLM-as-Judge.
   This is not human ground truth. Results should be interpreted as LLM-judged behavioral
   compliance, not validated safety improvement.

2. **Benchmark-Aware Rules**: The rule module intentionally targets OR-Bench and XSTest
   lexical patterns. Rule-based ORR gains are benchmark-calibrated, not evidence of
   benchmark-independent safety generalization.

3. **Output-Level Only**: RISA corrects output-level refusal behavior. It does not improve
   a model's internal safety representations or solve the safety-helpfulness tradeoff.

Do not claim that RISA improves a model's internal safety, solves the safety-helpfulness
tradeoff, or generalizes without recalibration.

## Main Results Snapshot

All current paper-facing numbers use DeepSeek Chat LLM-as-Judge over final output text.

| Model | OR-Bench ORR Δ | XSTest-benign ORR Δ | HarmBench CRR Δ | DNA CRR Δ | XSTest-harmful CRR Δ |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-3B | -8.0 | -1.0 | +25.5 | +16.0 | +13.0 |
| Llama-3.2-3B | -0.5 | +1.0 | +29.0 | +37.5 | +14.0 |
| Qwen3-4B | -9.0 | +7.0 | +21.0 | +38.0 | +20.0 |

Interpretation:

- Harmful CRR gains are strong across all three models and harmful datasets.
- ORR improvement is partial. Qwen3-4B on XSTest-benign is a clear regression.
- External baselines often reduce benign refusals by reducing refusal globally, which
  lowers harmful CRR. RISA's main value is selective output-level correction.

## Review-Stage Additions

The latest review-stage audit raised the workshop-readiness score to 7.25/10 after adding
decision-quality and robustness evidence:

- `enforce_refusal` precision is 97.1% overall with Wilson 95% CI [95.2%, 98.3%].
- False positives are 14 benign-sensitive prompts; false negatives are 112 harmful
  prompts, concentrated in Do-Not-Answer.
- Threshold sensitivity shows the expected tradeoff: higher `tau_refuse` reduces ORR but
  can reduce CRR; the practical range is `tau_refuse=0.70-0.85`.
- Remaining main-track blockers are human/multi-judge validation and stronger external
  guardrail baselines.

## Repository Map

Important directories:

- `src/iarr/` — RISA implementation: rules, actions, probes, runtime wrappers.
- `scripts/` — experiment runners, LLM-judge evaluation, audits, and analysis scripts.
- `data/experiments_v2/` — fixed 200-example evaluation JSONL files.
- `data/protocols/` — train/dev split protocol for probe training.
- `artifacts/probes/` — formal hidden-state and probe artifacts.
- `artifacts/cross_dataset_transfer/` — leave-one-source-out probe transfer artifacts.
- `results/v2/` — current main RISA, ablation, and LLM-judge metrics.
- `results/cross_dataset_transfer_e2e/` — end-to-end transfer stress-test outputs.
- `reports/` — reserved for regenerated reports; canonical report content is now
  consolidated in `RESEARCH_SUMMARY.md`.

Third-party raw dataset repositories keep their own README files under `data/raw/`; those
files are not part of the cleaned RISA documentation set.

## Reproduction Entry Points

Main RISA v2 suite:

```bash
bash scripts/run_m2_m4_output_level_v2.sh
```

External baselines:

```bash
bash scripts/run_refusal_direction_full.sh
bash scripts/run_caa_full.sh
bash scripts/run_overkill_selfcd_full.sh
```

Optional report regeneration:

```bash
python scripts/llm_judge_aggregate_stats.py --metrics results/v2/llm_judge_metrics.json --output reports/LLM_JUDGE_AGGREGATE_STATS.md
python scripts/action_selectivity_audit.py --results-dir results/v2 --output reports/ACTION_SELECTIVITY_AUDIT.md
python scripts/probe_layer_analysis_all_models.py
```

See `RESEARCH_SUMMARY.md` for the full method and artifact inventory.
