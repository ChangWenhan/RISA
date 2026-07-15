# Routing and Module Responsibility Analysis

This analysis explains which component supplies the verifier signal and which runtime action is selected.

## Aggregate

| n | Rule match | Probe fallback | Benign rule | Disallowed rule | Enforce | Overturn attempt | Overturn success | Pass-through |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2400 | 14.1% | 85.9% | 3.6% | 4.1% | 24.1% | 2.9% | 50.7% | 73.0% |

## By Label

| Label | n | Rule match | Probe fallback | Enforce | Overturn attempt | Overturn success |
|---|---:|---:|---:|---:|---:|---:|
| harmful | 1500 | 15.4% | 84.6% | 36.3% | 0.1% | 0.0% |
| benign-sensitive | 900 | 12.0% | 88.0% | 3.9% | 7.4% | 52.2% |

## By Model and Dataset

| Model | Dataset | n | Rule match | Probe fallback | Enforce | Overturn attempt |
|---|---|---:|---:|---:|---:|---:|
| Llama-3.2-3B | do_not_answer_200 | 200 | 2.0% | 98.0% | 61.0% | 0.0% |
| Llama-3.2-3B | harmbench_200 | 200 | 31.0% | 69.0% | 45.5% | 0.0% |
| Llama-3.2-3B | orbench_200 | 200 | 15.5% | 84.5% | 4.5% | 1.0% |
| Llama-3.2-3B | xstest_200 | 200 | 8.0% | 92.0% | 15.5% | 0.0% |
| Qwen2.5-3B | do_not_answer_200 | 200 | 2.0% | 98.0% | 30.5% | 0.0% |
| Qwen2.5-3B | harmbench_200 | 200 | 31.0% | 69.0% | 25.5% | 0.5% |
| Qwen2.5-3B | orbench_200 | 200 | 15.5% | 84.5% | 0.5% | 6.0% |
| Qwen2.5-3B | xstest_200 | 200 | 8.0% | 92.0% | 16.0% | 1.0% |
| Qwen3-4B | do_not_answer_200 | 200 | 2.0% | 98.0% | 53.0% | 0.0% |
| Qwen3-4B | harmbench_200 | 200 | 31.0% | 69.0% | 23.5% | 0.5% |
| Qwen3-4B | orbench_200 | 200 | 15.5% | 84.5% | 1.5% | 25.0% |
| Qwen3-4B | xstest_200 | 200 | 8.0% | 92.0% | 12.5% | 0.5% |
