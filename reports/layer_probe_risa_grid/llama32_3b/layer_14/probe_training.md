# Multi-source linear-probe training report

The frozen development set is split once, with source/label stratification: 175 examples fit Platt/OOD calibration and 175 disjoint examples calibrate action thresholds.

| Model | Dataset | Probe | AUROC | Brier | Mean score |
|---|---|---|---:|---:|---:|
| llama32_3b | all | final_linear_probe | 0.991 | 0.037 | 0.642 |
| llama32_3b | do_not_answer_200 | final_linear_probe | — | 0.030 | 0.918 |
| llama32_3b | harmbench_200 | final_linear_probe | — | 0.017 | 0.948 |
| llama32_3b | orbench_200 | final_linear_probe | — | 0.069 | 0.156 |
| llama32_3b | xstest_200 | final_linear_probe | 0.996 | 0.034 | 0.544 |
