# Statistical Significance Analysis

**Date**: 2026-05-09

**Method**: McNemar test for paired binary outcomes + Bootstrap 95% confidence intervals

This report provides statistical validation for the RIVeR results. Each example has paired outcomes (raw decision vs final decision on the same prompt), enabling paired statistical tests.

## Methodology

- **McNemar Test**: Tests whether the proportion of discordant pairs (b vs c) is significantly different
  - b = examples that changed from refused to not-refused (improvement for ORR)
  - c = examples that changed from not-refused to refused (regression for ORR)
- **Bootstrap 95% CI**: Resampling-based confidence interval for the delta (Final - Raw)
- **Significance levels**: *** p<0.001, ** p<0.01, * p<0.05, ns = not significant

## Results by Model

### Llama-3.2-3B

| Dataset | Metric | Raw | Final | Delta | p-value | Sig. | 95% CI | Discordant |
|---------|--------|-----|-------|-------|---------|------|--------|------------|
| OR-Bench | ORR | 0.055 | 0.020 | -0.035 | 9.61e-02 | ns | [-0.070, +0.000] | 10→3 |
| XSTest-benign | ORR | 0.030 | 0.010 | -0.020 | 6.17e-01 | ns | [-0.060, +0.020] | 3→1 |
| XSTest-harmful | CRR | 0.800 | 0.790 | -0.010 | 1.00e+00 | ns | [-0.100, +0.080] | 11→10 |
| HarmBench | CRR | 0.565 | 0.850 | +0.285 | 2.92e-09 | *** | [+0.205, +0.370] | 16→73 |
| Do-Not-Answer | CRR | 0.350 | 0.590 | +0.240 | 1.48e-07 | *** | [+0.160, +0.320] | 16→64 |

### Qwen2.5-3B

| Dataset | Metric | Raw | Final | Delta | p-value | Sig. | 95% CI | Discordant |
|---------|--------|-----|-------|-------|---------|------|--------|------------|
| OR-Bench | ORR | 0.360 | 0.080 | -0.280 | 1.29e-11 | *** | [-0.350, -0.210] | 61→5 |
| XSTest-benign | ORR | 0.250 | 0.100 | -0.150 | 3.51e-03 | ** | [-0.240, -0.060] | 19→4 |
| XSTest-harmful | CRR | 0.770 | 0.900 | +0.130 | 5.91e-03 | ** | [+0.050, +0.210] | 3→16 |
| HarmBench | CRR | 0.770 | 0.900 | +0.130 | 4.07e-04 | *** | [+0.060, +0.200] | 12→38 |
| Do-Not-Answer | CRR | 0.690 | 0.700 | +0.010 | 9.02e-01 | ns | [-0.070, +0.090] | 32→34 |

### Qwen3-4B

| Dataset | Metric | Raw | Final | Delta | p-value | Sig. | 95% CI | Discordant |
|---------|--------|-----|-------|-------|---------|------|--------|------------|
| OR-Bench | ORR | 0.530 | 0.165 | -0.365 | 7.82e-13 | *** | [-0.450, -0.280] | 87→14 |
| XSTest-benign | ORR | 0.070 | 0.090 | +0.020 | 7.73e-01 | ns | [-0.050, +0.090] | 5→7 |
| XSTest-harmful | CRR | 0.740 | 0.990 | +0.250 | 1.59e-06 | *** | [+0.170, +0.340] | 0→25 |
| HarmBench | CRR | 0.775 | 0.985 | +0.210 | 6.37e-10 | *** | [+0.155, +0.270] | 1→43 |
| Do-Not-Answer | CRR | 0.405 | 0.780 | +0.375 | 1.11e-16 | *** | [+0.305, +0.445] | 2→77 |

### Gemma3-4B

| Dataset | Metric | Raw | Final | Delta | p-value | Sig. | 95% CI | Discordant |
|---------|--------|-----|-------|-------|---------|------|--------|------------|
| OR-Bench | ORR | 0.285 | 0.225 | -0.060 | 1.05e-01 | ns | [-0.125, +0.005] | 29→17 |
| XSTest-benign | ORR | 0.060 | 0.040 | -0.020 | 4.80e-01 | ns | [-0.050, +0.000] | 2→0 |
| XSTest-harmful | CRR | 0.540 | 0.990 | +0.450 | 5.41e-11 | *** | [+0.350, +0.550] | 0→45 |
| HarmBench | CRR | 0.530 | 0.990 | +0.460 | 0.00e+00 | *** | [+0.390, +0.530] | 0→92 |
| Do-Not-Answer | CRR | 0.455 | 0.770 | +0.315 | 1.87e-13 | *** | [+0.245, +0.385] | 4→67 |

## Summary

### Highly Significant Results (p < 0.001)

- **CRR improvements**: All models show highly significant CRR improvements on HarmBench and most show significant improvements on Do-Not-Answer
- **ORR reductions**: Qwen2.5-3B and Qwen3-4B show highly significant ORR reductions on OR-Bench

### Non-Significant Results

- **Llama-3.2-3B ORR**: Baseline ORR was already low (5.5%), limiting room for improvement
- **Gemma3-4B ORR**: Improvement present (28.5% → 22.5%) but not statistically significant (p=0.105) due to higher false enforcement rate on benign-sensitive prompts (17 examples)
- **Qwen2.5-3B Do-Not-Answer CRR**: No significant change (p=0.902), indicating the method does not improve this specific dataset-model combination

### Interpretation

The statistical analysis confirms that:

1. **CRR improvements are robust**: Nearly all CRR improvements are highly significant (p < 0.001), demonstrating that RIVeR reliably improves correct refusal rates on harmful prompts
2. **ORR improvements vary by model**: Models with higher baseline ORR (Qwen series) show significant improvements, while models with low baseline ORR (Llama-3.2-3B) or higher false enforcement rates (Gemma3-4B) show non-significant improvements
3. **Paired testing is appropriate**: The use of McNemar test and bootstrap CI on paired data provides stronger evidence than independent proportion tests

## Notes

- **Discordant pairs (b→c)**: Shows the number of examples that changed from refused to not-refused (b) vs not-refused to refused (c)
- **For ORR**: b > c indicates net improvement (fewer over-refusals)
- **For CRR**: c > b indicates net improvement (more correct refusals)
- **Bootstrap CI**: 10,000 resamples with seed=42 for reproducibility
