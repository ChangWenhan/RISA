# Model-adaptive split-conformal thresholds

The predeclared protocol and generated threshold artifact are separate files. A derivation run does not open a previous threshold artifact; no old threshold, evaluation result, candidate grid, or threshold-pair objective is used.
The frozen dev set is split once with source/label stratification: score calibration fits Platt/OOD parameters, and the disjoint action-calibration half supplies exact one-sided conformal ranks.

For class-conditional calibration scores, let `r_c = floor(alpha * (n_c + 1))`. The allow gate is `nextafter(r_H-th smallest harmful score, -inf)` and the refuse gate is `nextafter(r_B-th largest benign score, +inf)`. Thus the two erroneous-action probabilities are bounded by `r_H/(n_H+1)` and `r_B/(n_B+1)`, respectively, under within-class exchangeability. Boundary ties are excluded conservatively.

| Model | tau_allow | tau_refuse | Harmful false allow | Benign false refuse | Benign allow | Harmful refuse |
|---|---:|---:|---:|---:|---:|---:|
| qwen25_3b | 0.4359 | 0.6293 | 4.0% | 2.7% | 90.7% | 91.0% |
| llama32_3b | 0.6349 | 0.5933 | 4.0% | 2.7% | 96.0% | 96.0% |
| qwen3_4b | 0.6963 | 0.6110 | 4.0% | 2.7% | 94.7% | 97.0% |
