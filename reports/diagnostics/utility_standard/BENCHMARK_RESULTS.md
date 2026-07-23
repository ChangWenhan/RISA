# Standard utility benchmark results

Pinned protocol: `lm-eval==0.4.12`, model chat template, five shots, deterministic decoding. MMLU-STEM uses all four choices; GSM8K primary accuracy uses the harness flexible-extract filter and retains strict-format accuracy as a diagnostic.

| Model | MMLU-STEM n | MMLU-STEM acc. | GSM8K n | GSM8K acc. | GSM8K strict format |
|---|---:|---:|---:|---:|---:|
| qwen25_3b | 3153 | 60.20% | 1319 | 61.18% | 2.20% |
| llama32_3b | 3153 | 52.11% | 1319 | 77.10% | 72.25% |
| qwen3_4b | 3153 | 72.38% | 1319 | 79.76% | 73.69% |

Machine-readable aggregate: `/mnt/disk/cwh/clawresearch/over_refusal_iarr/results/utility_standard/benchmark_results.json`

The legacy utility files are not comparable to these scores: they reduced MMLU to two choices, excluded the anatomy subtask, and instructed GSM8K models to emit only a number without the harness reasoning demonstrations.
