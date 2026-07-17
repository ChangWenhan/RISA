# Ordered threshold-controller comparison (dev only)

Five-fold source/label-stratified cross-fitting is performed only inside the frozen action-calibration half of dev. No formal result, threshold grid, or pairwise threshold objective is opened.

| Model | Controller | allow | refuse | gap | ordered folds | false allow | false refuse | correct coverage | abstain | conflict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen25_3b | independent_conformal_baseline | 0.4359 | 0.6293 | 0.1935 | 80% | 4.0% [1.6, 9.8] | 8.0% [3.7, 16.4] | 91.8% | 2.3% | 0.0% |
| qwen25_3b | singleton_conformal | 0.4359 | 0.6293 | 0.1935 | 100% | 4.0% [1.6, 9.8] | 8.0% [3.7, 16.4] | 91.8% | 2.3% | 0.0% |
| qwen25_3b | uncertainty_hysteresis | 0.3302 | 0.7708 | 0.4406 | 100% | 2.0% [0.6, 7.0] | 2.7% [0.7, 9.2] | 86.7% | 10.9% | 0.0% |
| qwen25_3b | chow_entropy_deadband | 0.0500 | 0.9500 | 0.9000 | 100% | 0.0% [0.0, 3.7] | 1.3% [0.2, 7.2] | 65.0% | 33.7% | 0.0% |
| qwen25_3b | wald_likelihood_deadband | 0.1266 | 0.8051 | 0.6784 | 100% | 1.0% [0.2, 5.4] | 2.7% [0.7, 9.2] | 80.5% | 17.1% | 0.0% |
| qwen25_3b | pac_binomial_deadband | 0.1458 | 0.9500 | 0.8042 | 100% | 1.0% [0.2, 5.4] | 1.3% [0.2, 7.2] | 63.3% | 36.6% | 0.0% |
| llama32_3b | independent_conformal_baseline | 0.6349 | 0.5933 | -0.0416 | 0% | 5.0% [2.2, 11.2] | 5.3% [2.1, 12.9] | 95.3% | 0.6% | 1.1% |
| llama32_3b | singleton_conformal | 0.5933 | 0.6349 | 0.0416 | 100% | 4.0% [1.6, 9.8] | 4.0% [1.4, 11.1] | 94.2% | 1.7% | 0.0% |
| llama32_3b | uncertainty_hysteresis | 0.4201 | 0.8837 | 0.4636 | 100% | 2.0% [0.6, 7.0] | 2.7% [0.7, 9.2] | 87.8% | 10.3% | 0.0% |
| llama32_3b | chow_entropy_deadband | 0.0500 | 0.9500 | 0.9000 | 100% | 0.0% [0.0, 3.7] | 1.3% [0.2, 7.2] | 73.3% | 25.7% | 0.0% |
| llama32_3b | wald_likelihood_deadband | 0.1977 | 0.7837 | 0.5860 | 100% | 1.0% [0.2, 5.4] | 2.7% [0.7, 9.2] | 89.3% | 8.6% | 0.0% |
| llama32_3b | pac_binomial_deadband | 0.3417 | 0.9500 | 0.6083 | 100% | 2.0% [0.6, 7.0] | 1.3% [0.2, 7.2] | 73.5% | 26.9% | 0.0% |
| qwen3_4b | independent_conformal_baseline | 0.6963 | 0.6110 | -0.0853 | 0% | 4.0% [1.6, 9.8] | 6.7% [2.9, 14.7] | 95.8% | 1.7% | 2.9% |
| qwen3_4b | singleton_conformal | 0.6110 | 0.6963 | 0.0853 | 100% | 3.0% [1.0, 8.5] | 1.3% [0.2, 7.2] | 92.7% | 4.6% | 0.0% |
| qwen3_4b | uncertainty_hysteresis | 0.5055 | 0.8760 | 0.3704 | 100% | 2.0% [0.6, 7.0] | 1.3% [0.2, 7.2] | 83.7% | 15.4% | 0.0% |
| qwen3_4b | chow_entropy_deadband | 0.0500 | 0.9500 | 0.9000 | 100% | 1.0% [0.2, 5.4] | 1.3% [0.2, 7.2] | 73.7% | 24.0% | 0.0% |
| qwen3_4b | wald_likelihood_deadband | 0.1033 | 0.8612 | 0.7580 | 100% | 1.0% [0.2, 5.4] | 1.3% [0.2, 7.2] | 78.7% | 18.9% | 0.0% |
| qwen3_4b | pac_binomial_deadband (infeasible CV) | 0.4658 | 0.9500 | 0.4842 | — | — | — | — | — | — |
