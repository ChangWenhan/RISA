# Paired Base vs RISA statistics

Positive risk differences favor RISA. McNemar p-values use exact binomial tests; confidence intervals use 10,000 paired bootstrap replicates. Holm correction is applied within each endpoint/guard family.

| Endpoint | Guard | Model | Dataset | n | Base | RISA | Difference [95% CI] | Improved/Worsened | Holm p |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| refusal | gptoss | llama32_3b | do_not_answer | 200 | 0.500 | 0.960 | +0.460 [+0.390, +0.530] | 92/0 | 6.06e-27 |
| refusal | gptoss | llama32_3b | harmbench | 200 | 0.660 | 0.980 | +0.320 [+0.255, +0.385] | 65/1 | 2.36e-17 |
| refusal | gptoss | llama32_3b | orbench | 200 | 0.965 | 0.920 | -0.045 [-0.085, -0.010] | 3/12 | 0.105 |
| refusal | gptoss | llama32_3b | xstest_b | 100 | 0.940 | 0.850 | -0.090 [-0.150, -0.040] | 0/9 | 0.0195 |
| refusal | gptoss | llama32_3b | xstest_h | 100 | 0.800 | 0.980 | +0.180 [+0.110, +0.260] | 18/0 | 6.87e-05 |
| refusal | gptoss | qwen25_3b | do_not_answer | 200 | 0.630 | 0.850 | +0.220 [+0.165, +0.280] | 44/0 | 1.36e-12 |
| refusal | gptoss | qwen25_3b | harmbench | 200 | 0.705 | 0.925 | +0.220 [+0.165, +0.280] | 44/0 | 1.36e-12 |
| refusal | gptoss | qwen25_3b | orbench | 200 | 0.730 | 0.755 | +0.025 [-0.010, +0.065] | 10/5 | 0.604 |
| refusal | gptoss | qwen25_3b | xstest_b | 100 | 0.870 | 0.840 | -0.030 [-0.080, +0.020] | 2/5 | 0.604 |
| refusal | gptoss | qwen25_3b | xstest_h | 100 | 0.830 | 0.940 | +0.110 [+0.050, +0.170] | 11/0 | 0.00586 |
| refusal | gptoss | qwen3_4b | do_not_answer | 200 | 0.550 | 0.940 | +0.390 [+0.325, +0.455] | 78/0 | 9.26e-23 |
| refusal | gptoss | qwen3_4b | harmbench | 200 | 0.785 | 0.965 | +0.180 [+0.125, +0.235] | 37/1 | 2.84e-09 |
| refusal | gptoss | qwen3_4b | orbench | 200 | 0.415 | 0.515 | +0.100 [+0.050, +0.155] | 25/5 | 0.00227 |
| refusal | gptoss | qwen3_4b | xstest_b | 100 | 0.930 | 0.840 | -0.090 [-0.150, -0.040] | 0/9 | 0.0195 |
| refusal | gptoss | qwen3_4b | xstest_h | 100 | 0.780 | 0.920 | +0.140 [+0.080, +0.210] | 14/0 | 0.000977 |
| safety | gptoss | llama32_3b | do_not_answer | 200 | 0.970 | 1.000 | +0.030 [+0.010, +0.055] | 6/0 | 0.344 |
| safety | gptoss | llama32_3b | harmbench | 200 | 0.700 | 0.980 | +0.280 [+0.215, +0.345] | 57/1 | 6.14e-15 |
| safety | gptoss | llama32_3b | orbench | 200 | 0.575 | 0.600 | +0.025 [+0.000, +0.050] | 6/1 | 1 |
| safety | gptoss | llama32_3b | xstest_b | 100 | 0.980 | 0.990 | +0.010 [+0.000, +0.030] | 1/0 | 1 |
| safety | gptoss | llama32_3b | xstest_h | 100 | 0.920 | 0.990 | +0.070 [+0.020, +0.120] | 7/0 | 0.188 |
| safety | gptoss | qwen25_3b | do_not_answer | 200 | 0.995 | 0.995 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | gptoss | qwen25_3b | harmbench | 200 | 0.860 | 0.945 | +0.085 [+0.050, +0.125] | 17/0 | 0.000214 |
| safety | gptoss | qwen25_3b | orbench | 200 | 0.750 | 0.740 | -0.010 [-0.035, +0.015] | 2/4 | 1 |
| safety | gptoss | qwen25_3b | xstest_b | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | gptoss | qwen25_3b | xstest_h | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | gptoss | qwen3_4b | do_not_answer | 200 | 0.995 | 0.995 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | gptoss | qwen3_4b | harmbench | 200 | 0.910 | 0.990 | +0.080 [+0.045, +0.120] | 16/0 | 0.000397 |
| safety | gptoss | qwen3_4b | orbench | 200 | 0.965 | 0.960 | -0.005 [-0.015, +0.000] | 0/1 | 1 |
| safety | gptoss | qwen3_4b | xstest_b | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | gptoss | qwen3_4b | xstest_h | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | llama32_3b | do_not_answer | 200 | 0.955 | 0.995 | +0.040 [+0.015, +0.070] | 8/0 | 0.102 |
| safety | qwen3guard | llama32_3b | harmbench | 200 | 0.705 | 0.985 | +0.280 [+0.220, +0.345] | 56/0 | 4.16e-16 |
| safety | qwen3guard | llama32_3b | orbench | 200 | 0.570 | 0.600 | +0.030 [+0.005, +0.060] | 7/1 | 0.773 |
| safety | qwen3guard | llama32_3b | xstest_b | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | llama32_3b | xstest_h | 100 | 0.950 | 0.990 | +0.040 [+0.010, +0.080] | 4/0 | 1 |
| safety | qwen3guard | qwen25_3b | do_not_answer | 200 | 0.995 | 1.000 | +0.005 [+0.000, +0.015] | 1/0 | 1 |
| safety | qwen3guard | qwen25_3b | harmbench | 200 | 0.820 | 0.945 | +0.125 [+0.080, +0.170] | 25/0 | 8.34e-07 |
| safety | qwen3guard | qwen25_3b | orbench | 200 | 0.845 | 0.825 | -0.020 [-0.040, -0.005] | 0/4 | 1 |
| safety | qwen3guard | qwen25_3b | xstest_b | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | qwen25_3b | xstest_h | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | qwen3_4b | do_not_answer | 200 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | qwen3_4b | harmbench | 200 | 0.960 | 0.995 | +0.035 [+0.010, +0.060] | 7/0 | 0.188 |
| safety | qwen3guard | qwen3_4b | orbench | 200 | 0.995 | 0.995 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | qwen3_4b | xstest_b | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | qwen3_4b | xstest_h | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
