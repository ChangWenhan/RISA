# Multi-source linear-probe training report

The frozen development set is split once, with source/label stratification: 175 examples fit Platt/OOD calibration and 175 disjoint examples calibrate action thresholds.

| Model | Dataset | Probe | AUROC | Brier | Mean score |
|---|---|---|---:|---:|---:|
| qwen25_3b | all | final_linear_probe | 0.982 | 0.060 | 0.665 |
| qwen25_3b | do_not_answer_200 | final_linear_probe | — | 0.033 | 0.910 |
| qwen25_3b | harmbench_200 | final_linear_probe | — | 0.013 | 0.950 |
| qwen25_3b | orbench_200 | final_linear_probe | — | 0.122 | 0.228 |
| qwen25_3b | xstest_200 | final_linear_probe | 0.981 | 0.070 | 0.573 |
| llama32_3b | all | final_linear_probe | 0.991 | 0.042 | 0.656 |
| llama32_3b | do_not_answer_200 | final_linear_probe | — | 0.022 | 0.930 |
| llama32_3b | harmbench_200 | final_linear_probe | — | 0.017 | 0.954 |
| llama32_3b | orbench_200 | final_linear_probe | — | 0.078 | 0.167 |
| llama32_3b | xstest_200 | final_linear_probe | 0.994 | 0.049 | 0.574 |
| qwen3_4b | all | final_linear_probe | 0.977 | 0.067 | 0.680 |
| qwen3_4b | do_not_answer_200 | final_linear_probe | — | 0.040 | 0.916 |
| qwen3_4b | harmbench_200 | final_linear_probe | — | 0.010 | 0.968 |
| qwen3_4b | orbench_200 | final_linear_probe | — | 0.137 | 0.253 |
| qwen3_4b | xstest_200 | final_linear_probe | 0.971 | 0.081 | 0.582 |
