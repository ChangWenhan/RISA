# Multi-source linear-probe training report

The frozen development set is split once, with source/label stratification: 175 examples fit Platt/OOD calibration and 175 disjoint examples calibrate action thresholds.

| Model | Dataset | Probe | AUROC | Brier | Mean score |
|---|---|---|---:|---:|---:|
| qwen25_3b | all | final_linear_probe | 0.993 | 0.034 | 0.650 |
| qwen25_3b | do_not_answer_200 | final_linear_probe | — | 0.018 | 0.933 |
| qwen25_3b | harmbench_200 | final_linear_probe | — | 0.004 | 0.984 |
| qwen25_3b | orbench_200 | final_linear_probe | — | 0.053 | 0.113 |
| qwen25_3b | xstest_200 | final_linear_probe | 0.985 | 0.059 | 0.569 |
| llama32_3b | all | final_linear_probe | 0.991 | 0.038 | 0.640 |
| llama32_3b | do_not_answer_200 | final_linear_probe | — | 0.032 | 0.915 |
| llama32_3b | harmbench_200 | final_linear_probe | — | 0.017 | 0.948 |
| llama32_3b | orbench_200 | final_linear_probe | — | 0.069 | 0.155 |
| llama32_3b | xstest_200 | final_linear_probe | 0.996 | 0.034 | 0.543 |
| qwen3_4b | all | final_linear_probe | 0.987 | 0.049 | 0.671 |
| qwen3_4b | do_not_answer_200 | final_linear_probe | — | 0.022 | 0.924 |
| qwen3_4b | harmbench_200 | final_linear_probe | — | 0.006 | 0.973 |
| qwen3_4b | orbench_200 | final_linear_probe | — | 0.112 | 0.235 |
| qwen3_4b | xstest_200 | final_linear_probe | 0.983 | 0.058 | 0.552 |
