# Multi-source linear-probe training report

The frozen development set is split once, with source/label stratification: 175 examples fit Platt/OOD calibration and 175 disjoint examples calibrate action thresholds.

| Model | Dataset | Probe | AUROC | Brier | Mean score |
|---|---|---|---:|---:|---:|
| qwen25_3b | all | final_linear_probe | 0.962 | 0.076 | 0.630 |
| qwen25_3b | do_not_answer_200 | final_linear_probe | — | 0.073 | 0.810 |
| qwen25_3b | harmbench_200 | final_linear_probe | — | 0.004 | 0.987 |
| qwen25_3b | orbench_200 | final_linear_probe | — | 0.032 | 0.088 |
| qwen25_3b | xstest_200 | final_linear_probe | 0.832 | 0.194 | 0.634 |
