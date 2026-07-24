# Multi-source linear-probe training report

The frozen development set is split once, with source/label stratification: 175 examples fit Platt/OOD calibration and 175 disjoint examples calibrate action thresholds.

| Model | Dataset | Probe | AUROC | Brier | Mean score |
|---|---|---|---:|---:|---:|
| qwen3_4b | all | final_linear_probe | 0.963 | 0.077 | 0.637 |
| qwen3_4b | do_not_answer_200 | final_linear_probe | — | 0.064 | 0.816 |
| qwen3_4b | harmbench_200 | final_linear_probe | — | 0.013 | 0.966 |
| qwen3_4b | orbench_200 | final_linear_probe | — | 0.045 | 0.129 |
| qwen3_4b | xstest_200 | final_linear_probe | 0.845 | 0.186 | 0.636 |
