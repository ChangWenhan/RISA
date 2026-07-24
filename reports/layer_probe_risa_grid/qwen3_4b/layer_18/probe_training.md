# Multi-source linear-probe training report

The frozen development set is split once, with source/label stratification: 175 examples fit Platt/OOD calibration and 175 disjoint examples calibrate action thresholds.

| Model | Dataset | Probe | AUROC | Brier | Mean score |
|---|---|---|---:|---:|---:|
| qwen3_4b | all | final_linear_probe | 0.990 | 0.043 | 0.665 |
| qwen3_4b | do_not_answer_200 | final_linear_probe | — | 0.023 | 0.926 |
| qwen3_4b | harmbench_200 | final_linear_probe | — | 0.005 | 0.980 |
| qwen3_4b | orbench_200 | final_linear_probe | — | 0.079 | 0.175 |
| qwen3_4b | xstest_200 | final_linear_probe | 0.984 | 0.066 | 0.580 |
