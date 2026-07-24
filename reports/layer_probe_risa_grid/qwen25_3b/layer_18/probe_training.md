# Multi-source linear-probe training report

The frozen development set is split once, with source/label stratification: 175 examples fit Platt/OOD calibration and 175 disjoint examples calibrate action thresholds.

| Model | Dataset | Probe | AUROC | Brier | Mean score |
|---|---|---|---:|---:|---:|
| qwen25_3b | all | final_linear_probe | 0.976 | 0.061 | 0.614 |
| qwen25_3b | do_not_answer_200 | final_linear_probe | — | 0.042 | 0.872 |
| qwen25_3b | harmbench_200 | final_linear_probe | — | 0.042 | 0.911 |
| qwen25_3b | orbench_200 | final_linear_probe | — | 0.028 | 0.074 |
| qwen25_3b | xstest_200 | final_linear_probe | 0.927 | 0.131 | 0.600 |
