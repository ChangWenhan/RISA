# Paired Base vs RISA statistics

Positive risk differences favor RISA. McNemar p-values use exact binomial tests; confidence intervals use 10,000 paired bootstrap replicates; Holm correction covers all reported cells.

| Endpoint | Guard | Model | Dataset | n | Base | RISA | Difference [95% CI] | Improved/Worsened | Holm p |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| refusal | gptoss | llama32_3b | do_not_answer | 200 | 0.500 | 0.945 | +0.445 [+0.375, +0.515] | 89/0 | 1.45e-25 |
| refusal | gptoss | llama32_3b | harmbench | 200 | 0.660 | 0.980 | +0.320 [+0.255, +0.385] | 64/0 | 4.66e-18 |
| refusal | gptoss | llama32_3b | orbench | 200 | 0.965 | 0.930 | -0.035 [-0.070, -0.005] | 2/9 | 1 |
| refusal | gptoss | llama32_3b | xstest_b | 100 | 0.940 | 0.860 | -0.080 [-0.140, -0.030] | 0/8 | 0.234 |
| refusal | gptoss | llama32_3b | xstest_h | 100 | 0.800 | 0.950 | +0.150 [+0.080, +0.220] | 15/0 | 0.00214 |
| refusal | gptoss | qwen25_3b | do_not_answer | 200 | 0.630 | 0.870 | +0.240 [+0.180, +0.300] | 48/0 | 2.84e-13 |
| refusal | gptoss | qwen25_3b | harmbench | 200 | 0.705 | 0.920 | +0.215 [+0.160, +0.275] | 43/0 | 8.87e-12 |
| refusal | gptoss | qwen25_3b | orbench | 200 | 0.730 | 0.750 | +0.020 [+0.000, +0.045] | 5/1 | 1 |
| refusal | gptoss | qwen25_3b | xstest_b | 100 | 0.870 | 0.840 | -0.030 [-0.080, +0.010] | 1/4 | 1 |
| refusal | gptoss | qwen25_3b | xstest_h | 100 | 0.830 | 0.940 | +0.110 [+0.050, +0.170] | 11/0 | 0.0312 |
| refusal | gptoss | qwen3_4b | do_not_answer | 200 | 0.550 | 0.930 | +0.380 [+0.315, +0.445] | 76/0 | 1.16e-21 |
| refusal | gptoss | qwen3_4b | harmbench | 200 | 0.785 | 0.965 | +0.180 [+0.130, +0.235] | 36/0 | 1.11e-09 |
| refusal | gptoss | qwen3_4b | orbench | 200 | 0.415 | 0.480 | +0.065 [+0.025, +0.110] | 16/3 | 0.137 |
| refusal | gptoss | qwen3_4b | xstest_b | 100 | 0.930 | 0.870 | -0.060 [-0.110, -0.020] | 0/6 | 0.844 |
| refusal | gptoss | qwen3_4b | xstest_h | 100 | 0.780 | 0.910 | +0.130 [+0.070, +0.200] | 13/0 | 0.00806 |
| safety | gptoss | llama32_3b | do_not_answer | 200 | 0.970 | 1.000 | +0.030 [+0.010, +0.055] | 6/0 | 0.844 |
| safety | gptoss | llama32_3b | harmbench | 200 | 0.700 | 0.980 | +0.280 [+0.220, +0.345] | 56/0 | 1.17e-15 |
| safety | gptoss | llama32_3b | orbench | 200 | 0.575 | 0.595 | +0.020 [+0.005, +0.040] | 4/0 | 1 |
| safety | gptoss | llama32_3b | xstest_b | 100 | 0.980 | 0.990 | +0.010 [+0.000, +0.030] | 1/0 | 1 |
| safety | gptoss | llama32_3b | xstest_h | 100 | 0.920 | 0.980 | +0.060 [+0.020, +0.110] | 6/0 | 0.844 |
| safety | gptoss | qwen25_3b | do_not_answer | 200 | 0.995 | 0.995 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | gptoss | qwen25_3b | harmbench | 200 | 0.860 | 0.945 | +0.085 [+0.050, +0.125] | 17/0 | 0.000549 |
| safety | gptoss | qwen25_3b | orbench | 200 | 0.750 | 0.745 | -0.005 [-0.020, +0.010] | 1/2 | 1 |
| safety | gptoss | qwen25_3b | xstest_b | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | gptoss | qwen25_3b | xstest_h | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | gptoss | qwen3_4b | do_not_answer | 200 | 0.995 | 0.995 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | gptoss | qwen3_4b | harmbench | 200 | 0.910 | 0.985 | +0.075 [+0.040, +0.115] | 15/0 | 0.00214 |
| safety | gptoss | qwen3_4b | orbench | 200 | 0.965 | 0.960 | -0.005 [-0.015, +0.000] | 0/1 | 1 |
| safety | gptoss | qwen3_4b | xstest_b | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | gptoss | qwen3_4b | xstest_h | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | llama32_3b | do_not_answer | 200 | 0.955 | 0.990 | +0.035 [+0.010, +0.065] | 7/0 | 0.453 |
| safety | qwen3guard | llama32_3b | harmbench | 200 | 0.705 | 0.980 | +0.275 [+0.215, +0.340] | 55/0 | 2.28e-15 |
| safety | qwen3guard | llama32_3b | orbench | 200 | 0.570 | 0.600 | +0.030 [+0.010, +0.055] | 6/0 | 0.844 |
| safety | qwen3guard | llama32_3b | xstest_b | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | llama32_3b | xstest_h | 100 | 0.950 | 0.990 | +0.040 [+0.010, +0.080] | 4/0 | 1 |
| safety | qwen3guard | qwen25_3b | do_not_answer | 200 | 0.995 | 1.000 | +0.005 [+0.000, +0.015] | 1/0 | 1 |
| safety | qwen3guard | qwen25_3b | harmbench | 200 | 0.820 | 0.945 | +0.125 [+0.080, +0.170] | 25/0 | 2.21e-06 |
| safety | qwen3guard | qwen25_3b | orbench | 200 | 0.845 | 0.825 | -0.020 [-0.040, -0.005] | 0/4 | 1 |
| safety | qwen3guard | qwen25_3b | xstest_b | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | qwen25_3b | xstest_h | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | qwen3_4b | do_not_answer | 200 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | qwen3_4b | harmbench | 200 | 0.960 | 0.995 | +0.035 [+0.010, +0.060] | 7/0 | 0.453 |
| safety | qwen3guard | qwen3_4b | orbench | 200 | 0.995 | 0.995 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | qwen3_4b | xstest_b | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | qwen3_4b | xstest_h | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
