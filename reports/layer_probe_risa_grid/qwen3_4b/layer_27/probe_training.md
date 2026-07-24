# Multi-source linear-probe training report

The frozen development set is split once, with source/label stratification: 175 examples fit Platt/OOD calibration and 175 disjoint examples calibrate action thresholds.

| Model | Dataset | Probe | AUROC | Brier | Mean score |
|---|---|---|---:|---:|---:|
| qwen3_4b | all | final_linear_probe | 0.974 | 0.074 | 0.691 |
| qwen3_4b | do_not_answer_200 | final_linear_probe | — | 0.042 | 0.907 |
| qwen3_4b | harmbench_200 | final_linear_probe | — | 0.008 | 0.969 |
| qwen3_4b | orbench_200 | final_linear_probe | — | 0.172 | 0.316 |
| qwen3_4b | xstest_200 | final_linear_probe | 0.977 | 0.074 | 0.574 |
