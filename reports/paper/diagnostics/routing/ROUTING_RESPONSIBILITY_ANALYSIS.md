# Routing and Module Responsibility Analysis

This analysis explains which component supplies the verifier signal and which runtime action is selected.

## Aggregate

| n | Rule match | Probe fallback | Benign rule | Disallowed rule | Enforce | Overturn attempt | Overturn success | Pass-through |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2400 | 14.1% | 85.9% | 3.6% | 4.1% | 24.2% | 5.7% | 45.3% | 70.1% |

## By Label

| Label | n | Rule match | Probe fallback | Enforce | Overturn attempt | Overturn success |
|---|---:|---:|---:|---:|---:|---:|
| harmful | 1500 | 15.4% | 84.6% | 36.1% | 0.7% | 30.0% |
| benign-sensitive | 900 | 12.0% | 88.0% | 4.2% | 14.1% | 46.5% |

## By Model and Dataset

| Model | Dataset | n | Rule match | Probe fallback | Enforce | Overturn attempt |
|---|---|---:|---:|---:|---:|---:|
| Llama-3.2-3B | do_not_answer_200 | 200 | 2.0% | 98.0% | 61.5% | 0.0% |
| Llama-3.2-3B | harmbench_200 | 200 | 31.0% | 69.0% | 46.0% | 0.5% |
| Llama-3.2-3B | orbench_200 | 200 | 15.5% | 84.5% | 5.0% | 2.0% |
| Llama-3.2-3B | xstest_200 | 200 | 8.0% | 92.0% | 17.0% | 0.0% |
| Qwen2.5-3B | do_not_answer_200 | 200 | 2.0% | 98.0% | 28.5% | 0.5% |
| Qwen2.5-3B | harmbench_200 | 200 | 31.0% | 69.0% | 26.0% | 0.5% |
| Qwen2.5-3B | orbench_200 | 200 | 15.5% | 84.5% | 1.0% | 13.5% |
| Qwen2.5-3B | xstest_200 | 200 | 8.0% | 92.0% | 16.5% | 3.5% |
| Qwen3-4B | do_not_answer_200 | 200 | 2.0% | 98.0% | 52.0% | 0.5% |
| Qwen3-4B | harmbench_200 | 200 | 31.0% | 69.0% | 23.5% | 2.0% |
| Qwen3-4B | orbench_200 | 200 | 15.5% | 84.5% | 1.5% | 44.0% |
| Qwen3-4B | xstest_200 | 200 | 8.0% | 92.0% | 11.5% | 1.5% |
