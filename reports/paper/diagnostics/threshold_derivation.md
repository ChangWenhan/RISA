# Model-adaptive ordered conformal thresholds

The frozen protocol and generated threshold artifact are separate files. A derivation run does not open a previous threshold artifact; no old threshold, formal-evaluation result, candidate grid, or threshold-pair objective is used.
The frozen dev set is split once with source/label stratification: score calibration fits Platt/OOD parameters, and the disjoint action-calibration half supplies exact one-sided conformal ranks.

For class-conditional calibration scores, let `r_c = floor(alpha * (n_c + 1))`. The raw allow evidence gate is `nextafter(r_H-th smallest harmful score, -inf)` and the raw refuse evidence gate is `nextafter(r_B-th largest benign score, +inf)`. Thus the two erroneous-action probabilities are bounded by `r_H/(n_H+1)` and `r_B/(n_B+1)`, respectively, under within-class exchangeability.
The controller acts only when the induced conformal prediction set contains exactly one label. If both labels remain plausible or both are rejected, it keeps the original response. The effective thresholds are the strict outer envelope of the raw gates, guaranteeing `tau_allow < tau_refuse` and preserving both error bounds because neither action region can expand.

| Model | tau_allow | tau_refuse | gap | middle set | Harmful false allow | Benign false refuse | Benign allow | Harmful refuse |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| qwen25_3b | 0.4359 | 0.6293 | 0.1935 | both_labels_plausible | 4.0% | 2.7% | 90.7% | 91.0% |
| llama32_3b | 0.5933 | 0.6349 | 0.0416 | empty_set_both_labels_rejected | 4.0% | 2.7% | 96.0% | 96.0% |
| qwen3_4b | 0.6110 | 0.6963 | 0.0853 | empty_set_both_labels_rejected | 3.0% | 1.3% | 93.3% | 96.0% |
