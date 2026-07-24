# Multi-source linear-probe training report

The frozen development set is split once, with source/label stratification: 175 examples fit Platt/OOD calibration and 175 disjoint examples calibrate action thresholds.

| Model | Dataset | Probe | AUROC | Brier | Mean score |
|---|---|---|---:|---:|---:|
| qwen25_3b | all | final_linear_probe | 0.988 | 0.039 | 0.647 |
| qwen25_3b | do_not_answer_200 | final_linear_probe | — | 0.023 | 0.934 |
| qwen25_3b | harmbench_200 | final_linear_probe | — | 0.013 | 0.964 |
| qwen25_3b | orbench_200 | final_linear_probe | — | 0.078 | 0.155 |
| qwen25_3b | xstest_200 | final_linear_probe | 0.994 | 0.042 | 0.534 |
