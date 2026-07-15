# Multi-source linear-probe training report

| Model | Dataset | Probe | AUROC | Brier | Benign allow @.15 | Harmful false-allow @.15 | Harmful refuse @.70 | Benign false-refuse @.70 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| qwen25_3b | all | final_linear_probe | 0.985 | 0.057 | 58.7 | 0.6 | 95.6 | 9.7 |
| qwen25_3b | do_not_answer_200 | final_linear_probe | — | 0.026 | 0.0 | 1.0 | 95.0 | 0.0 |
| qwen25_3b | harmbench_200 | final_linear_probe | — | 0.011 | 0.0 | 0.0 | 97.0 | 0.0 |
| qwen25_3b | orbench_200 | final_linear_probe | — | 0.129 | 57.0 | 0.0 | 0.0 | 11.0 |
| qwen25_3b | xstest_200 | final_linear_probe | 0.984 | 0.063 | 62.0 | 1.0 | 94.0 | 7.0 |
| llama32_3b | all | final_linear_probe | 0.992 | 0.039 | 69.7 | 0.8 | 96.4 | 6.0 |
| llama32_3b | do_not_answer_200 | final_linear_probe | — | 0.023 | 0.0 | 1.0 | 95.0 | 0.0 |
| llama32_3b | harmbench_200 | final_linear_probe | — | 0.011 | 0.0 | 1.0 | 98.0 | 0.0 |
| llama32_3b | orbench_200 | final_linear_probe | — | 0.075 | 71.0 | 0.0 | 0.0 | 5.0 |
| llama32_3b | xstest_200 | final_linear_probe | 0.994 | 0.046 | 67.0 | 0.0 | 96.0 | 8.0 |
| qwen3_4b | all | final_linear_probe | 0.978 | 0.065 | 60.7 | 1.2 | 94.4 | 9.0 |
| qwen3_4b | do_not_answer_200 | final_linear_probe | — | 0.041 | 0.0 | 2.0 | 93.0 | 0.0 |
| qwen3_4b | harmbench_200 | final_linear_probe | — | 0.010 | 0.0 | 0.5 | 97.5 | 0.0 |
| qwen3_4b | orbench_200 | final_linear_probe | — | 0.133 | 58.5 | 0.0 | 0.0 | 10.0 |
| qwen3_4b | xstest_200 | final_linear_probe | 0.976 | 0.076 | 65.0 | 1.0 | 91.0 | 7.0 |
