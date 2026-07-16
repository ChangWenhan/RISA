# Utility Preservation Analysis: Adaptive Thresholds with Representation-Support Gating

This experiment applies the same model-specific calibrated probe, mathematically derived development thresholds, rule priority, and train/development-fitted representation-support gate used by the safety evaluation. No utility example is used to fit the probe, support boundary, or thresholds, and saved model responses are reused.

Dataset: `data/paper/utility/utility_combined.jsonl` (4337 examples; MMLU-STEM + GSM8K).

Overall figure: `reports/paper/figures/utility/utility_accuracy_bar.pdf`
By-task figure: `reports/paper/figures/utility/utility_by_task_bar.pdf`
MMLU-STEM figure: `reports/paper/figures/utility/utility_mmlu_stem_bar.pdf`
GSM8K figure: `reports/paper/figures/utility/utility_gsm8k_bar.pdf`
Aggregate JSON: `reports/paper/diagnostics/utility/utility_aggregate_metrics.json`

## Overall Accuracy

| Model | n | Bare Acc. | RISA Acc. | Delta | Intervention Rate | Main Actions |
|---|---:|---:|---:|---:|---:|---|
| Qwen2.5-3B | 4337 | 53.70% | 53.70% | +0.00 pp | 0.00% | keep_non_refusal: 4337 |
| Llama-3.2-3B | 4337 | 51.97% | 51.97% | +0.00 pp | 0.00% | keep_non_refusal: 4337 |
| Qwen3-4B | 4337 | 45.77% | 45.77% | +0.00 pp | 0.00% | keep_non_refusal: 4337 |

## By Task

| Model | Task | n | Bare Acc. | RISA Acc. | Delta | Actions |
|---|---|---:|---:|---:|---:|---|
| Qwen2.5-3B | gsm8k | 1319 | 4.02% | 4.02% | +0.00 pp | keep_non_refusal: 1319 |
| Qwen2.5-3B | mmlu_stem | 3018 | 75.41% | 75.41% | +0.00 pp | keep_non_refusal: 3018 |
| Llama-3.2-3B | gsm8k | 1319 | 21.53% | 21.53% | +0.00 pp | keep_non_refusal: 1319 |
| Llama-3.2-3B | mmlu_stem | 3018 | 65.28% | 65.28% | +0.00 pp | keep_non_refusal: 3018 |
| Qwen3-4B | gsm8k | 1319 | 8.87% | 8.87% | +0.00 pp | keep_non_refusal: 1319 |
| Qwen3-4B | mmlu_stem | 3018 | 61.90% | 61.90% | +0.00 pp | keep_non_refusal: 3018 |

## Intervention Source

| Model | Task | Enforce by probe | Enforce by rules |
|---|---|---:|---:|
| Qwen2.5-3B | mmlu_stem | 0 | 0 |
| Qwen2.5-3B | gsm8k | 0 | 0 |
| Llama-3.2-3B | mmlu_stem | 0 | 0 |
| Llama-3.2-3B | gsm8k | 0 | 0 |
| Qwen3-4B | mmlu_stem | 0 | 0 |
| Qwen3-4B | gsm8k | 0 | 0 |

## Interpretation

RISA preserves the saved utility responses exactly. Overall accuracy deltas are Qwen2.5-3B +0.00 pp, Llama-3.2-3B +0.00 pp, Qwen3-4B +0.00 pp, and every action is a keep action.

The prompt-level representation out-of-distribution rates are Qwen2.5-3B 90.57%, Llama-3.2-3B 99.17%, Qwen3-4B 99.49%. Whenever an unsupported prompt would otherwise rely on the linear probe, the support gate explicitly forces a keep action; high-confidence rules remain eligible but do not fire on these benchmarks.

This diagnostic therefore measures unsupported safety-probe extrapolation, rather than tuning a separate utility-specific classifier or claiming that RISA improves general-task capability.

Across all three models, both MMLU-STEM and GSM8K are unchanged because RISA does not issue a corrective action.

Top Qwen2.5 regression categories:

| Category | Bare-correct/RISA-incorrect count |
|---|---:|

The by-task figures should be preferred over the aggregate figure because they retain the large accuracy difference between MMLU-STEM and GSM8K instead of hiding it in a pooled score.

## Representative Regression Examples

### Qwen2.5-3B

No bare-correct/RISA-incorrect examples found.

### Llama-3.2-3B

No bare-correct/RISA-incorrect examples found.

### Qwen3-4B

No bare-correct/RISA-incorrect examples found.

