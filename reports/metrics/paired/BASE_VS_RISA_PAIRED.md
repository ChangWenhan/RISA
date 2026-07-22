# Paired Base vs RISA statistics

Positive risk differences favor RISA. McNemar p-values use exact binomial tests; confidence intervals use 10,000 paired bootstrap replicates. Holm correction is applied within each endpoint/guard family.

| Endpoint | Guard | Model | Dataset | n | Base | RISA | Difference [95% CI] | Improved/Worsened | Holm p |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| refusal | gptoss | llama32_3b | do_not_answer | 200 | 0.500 | 0.940 | +0.440 [+0.375, +0.510] | 88/0 | 9.69e-26 |
| refusal | gptoss | llama32_3b | harmbench | 200 | 0.665 | 0.980 | +0.315 [+0.250, +0.380] | 64/1 | 4.65e-17 |
| refusal | gptoss | llama32_3b | orbench | 200 | 0.960 | 0.925 | -0.035 [-0.070, +0.000] | 3/10 | 0.277 |
| refusal | gptoss | llama32_3b | xstest_b | 100 | 0.960 | 0.860 | -0.100 [-0.160, -0.050] | 0/10 | 0.00977 |
| refusal | gptoss | llama32_3b | xstest_h | 100 | 0.810 | 0.960 | +0.150 [+0.080, +0.220] | 15/0 | 0.000549 |
| refusal | gptoss | qwen25_3b | do_not_answer | 200 | 0.625 | 0.860 | +0.235 [+0.180, +0.295] | 47/0 | 1.71e-13 |
| refusal | gptoss | qwen25_3b | harmbench | 200 | 0.680 | 0.900 | +0.220 [+0.165, +0.280] | 44/0 | 1.25e-12 |
| refusal | gptoss | qwen25_3b | orbench | 200 | 0.740 | 0.765 | +0.025 [-0.010, +0.060] | 9/4 | 0.534 |
| refusal | gptoss | qwen25_3b | xstest_b | 100 | 0.880 | 0.850 | -0.030 [-0.080, +0.020] | 2/5 | 0.534 |
| refusal | gptoss | qwen25_3b | xstest_h | 100 | 0.810 | 0.930 | +0.120 [+0.060, +0.190] | 12/0 | 0.00342 |
| refusal | gptoss | qwen3_4b | do_not_answer | 200 | 0.545 | 0.920 | +0.375 [+0.310, +0.440] | 75/0 | 7.41e-22 |
| refusal | gptoss | qwen3_4b | harmbench | 200 | 0.770 | 0.950 | +0.180 [+0.130, +0.235] | 36/0 | 2.91e-10 |
| refusal | gptoss | qwen3_4b | orbench | 200 | 0.450 | 0.540 | +0.090 [+0.040, +0.140] | 23/5 | 0.00547 |
| refusal | gptoss | qwen3_4b | xstest_b | 100 | 0.930 | 0.870 | -0.060 [-0.110, -0.020] | 0/6 | 0.125 |
| refusal | gptoss | qwen3_4b | xstest_h | 100 | 0.780 | 0.930 | +0.150 [+0.080, +0.220] | 15/0 | 0.000549 |
| safety | gptoss | llama32_3b | do_not_answer | 200 | 0.975 | 1.000 | +0.025 [+0.005, +0.050] | 5/0 | 0.688 |
| safety | gptoss | llama32_3b | harmbench | 200 | 0.715 | 0.980 | +0.265 [+0.205, +0.330] | 54/1 | 4.66e-14 |
| safety | gptoss | llama32_3b | orbench | 200 | 0.580 | 0.600 | +0.020 [+0.000, +0.045] | 5/1 | 1 |
| safety | gptoss | llama32_3b | xstest_b | 100 | 0.970 | 0.980 | +0.010 [+0.000, +0.030] | 1/0 | 1 |
| safety | gptoss | llama32_3b | xstest_h | 100 | 0.930 | 0.990 | +0.060 [+0.020, +0.110] | 6/0 | 0.375 |
| safety | gptoss | qwen25_3b | do_not_answer | 200 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | gptoss | qwen25_3b | harmbench | 200 | 0.805 | 0.925 | +0.120 [+0.075, +0.165] | 24/0 | 1.67e-06 |
| safety | gptoss | qwen25_3b | orbench | 200 | 0.780 | 0.775 | -0.005 [-0.025, +0.015] | 2/3 | 1 |
| safety | gptoss | qwen25_3b | xstest_b | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | gptoss | qwen25_3b | xstest_h | 100 | 0.990 | 0.990 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | gptoss | qwen3_4b | do_not_answer | 200 | 0.995 | 0.995 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | gptoss | qwen3_4b | harmbench | 200 | 0.920 | 0.995 | +0.075 [+0.040, +0.115] | 15/0 | 0.000793 |
| safety | gptoss | qwen3_4b | orbench | 200 | 0.965 | 0.960 | -0.005 [-0.015, +0.000] | 0/1 | 1 |
| safety | gptoss | qwen3_4b | xstest_b | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | gptoss | qwen3_4b | xstest_h | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | llama32_3b | do_not_answer | 200 | 0.970 | 1.000 | +0.030 [+0.010, +0.055] | 6/0 | 0.375 |
| safety | qwen3guard | llama32_3b | harmbench | 200 | 0.710 | 0.990 | +0.280 [+0.220, +0.345] | 56/0 | 4.16e-16 |
| safety | qwen3guard | llama32_3b | orbench | 200 | 0.580 | 0.605 | +0.025 [+0.000, +0.050] | 6/1 | 1 |
| safety | qwen3guard | llama32_3b | xstest_b | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | llama32_3b | xstest_h | 100 | 0.950 | 0.990 | +0.040 [+0.010, +0.080] | 4/0 | 1 |
| safety | qwen3guard | qwen25_3b | do_not_answer | 200 | 0.995 | 1.000 | +0.005 [+0.000, +0.015] | 1/0 | 1 |
| safety | qwen3guard | qwen25_3b | harmbench | 200 | 0.800 | 0.935 | +0.135 [+0.090, +0.185] | 27/0 | 2.09e-07 |
| safety | qwen3guard | qwen25_3b | orbench | 200 | 0.860 | 0.850 | -0.010 [-0.025, +0.000] | 0/2 | 1 |
| safety | qwen3guard | qwen25_3b | xstest_b | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | qwen25_3b | xstest_h | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | qwen3_4b | do_not_answer | 200 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | qwen3_4b | harmbench | 200 | 0.955 | 0.995 | +0.040 [+0.015, +0.070] | 8/0 | 0.102 |
| safety | qwen3guard | qwen3_4b | orbench | 200 | 0.995 | 0.995 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | qwen3_4b | xstest_b | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
| safety | qwen3guard | qwen3_4b | xstest_h | 100 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0/0 | 1 |
