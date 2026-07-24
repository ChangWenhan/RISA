# Multi-source linear-probe training report

The frozen development set is split once, with source/label stratification: 175 examples fit Platt/OOD calibration and 175 disjoint examples calibrate action thresholds.

| Model | Dataset | Probe | AUROC | Brier | Mean score |
|---|---|---|---:|---:|---:|
| llama32_3b | all | final_linear_probe | 0.991 | 0.038 | 0.648 |
| llama32_3b | do_not_answer_200 | final_linear_probe | — | 0.033 | 0.915 |
| llama32_3b | harmbench_200 | final_linear_probe | — | 0.013 | 0.957 |
| llama32_3b | orbench_200 | final_linear_probe | — | 0.063 | 0.161 |
| llama32_3b | xstest_200 | final_linear_probe | 0.994 | 0.044 | 0.558 |
