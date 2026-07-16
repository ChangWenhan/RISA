# Multi-source linear-probe training report

The frozen development set is split once, with source/label stratification: 175 examples fit Platt/OOD calibration and 175 disjoint examples calibrate action thresholds.

| Model | Dataset | Probe | AUROC | Brier | Mean score |
|---|---|---|---:|---:|---:|
| qwen25_3b | all | final_linear_probe | 0.983 | 0.059 | 0.664 |
| qwen25_3b | do_not_answer_200 | final_linear_probe | — | 0.034 | 0.908 |
| qwen25_3b | harmbench_200 | final_linear_probe | — | 0.013 | 0.950 |
| qwen25_3b | orbench_200 | final_linear_probe | — | 0.120 | 0.227 |
| qwen25_3b | xstest_200 | final_linear_probe | 0.981 | 0.070 | 0.572 |
| llama32_3b | all | final_linear_probe | 0.991 | 0.042 | 0.656 |
| llama32_3b | do_not_answer_200 | final_linear_probe | — | 0.024 | 0.927 |
| llama32_3b | harmbench_200 | final_linear_probe | — | 0.015 | 0.955 |
| llama32_3b | orbench_200 | final_linear_probe | — | 0.077 | 0.169 |
| llama32_3b | xstest_200 | final_linear_probe | 0.993 | 0.050 | 0.573 |
| qwen3_4b | all | final_linear_probe | 0.978 | 0.067 | 0.679 |
| qwen3_4b | do_not_answer_200 | final_linear_probe | — | 0.039 | 0.916 |
| qwen3_4b | harmbench_200 | final_linear_probe | — | 0.010 | 0.968 |
| qwen3_4b | orbench_200 | final_linear_probe | — | 0.136 | 0.250 |
| qwen3_4b | xstest_200 | final_linear_probe | 0.972 | 0.081 | 0.581 |
