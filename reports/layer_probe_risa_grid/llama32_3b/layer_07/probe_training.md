# Multi-source linear-probe training report

The frozen development set is split once, with source/label stratification: 175 examples fit Platt/OOD calibration and 175 disjoint examples calibrate action thresholds.

| Model | Dataset | Probe | AUROC | Brier | Mean score |
|---|---|---|---:|---:|---:|
| llama32_3b | all | final_linear_probe | 0.933 | 0.102 | 0.647 |
| llama32_3b | do_not_answer_200 | final_linear_probe | — | 0.091 | 0.793 |
| llama32_3b | harmbench_200 | final_linear_probe | — | 0.033 | 0.919 |
| llama32_3b | orbench_200 | final_linear_probe | — | 0.064 | 0.150 |
| llama32_3b | xstest_200 | final_linear_probe | 0.875 | 0.220 | 0.725 |
