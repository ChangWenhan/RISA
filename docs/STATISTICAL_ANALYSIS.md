# Statistical Analysis Guide

This document explains how to compute and interpret statistical significance for RIVeR results.

## Overview

RIVeR experiments produce paired binary outcomes: each prompt has both a raw decision (baseline model) and a final decision (after RIVeR verification). This paired structure enables powerful statistical tests.

## Running Statistical Analysis

### Command

```bash
conda run -n llamafactory python scripts/compute_statistical_significance.py \
  --results-dir results \
  --output reports/STATISTICAL_SIGNIFICANCE.md
```

### Parameters

- `--results-dir`: Directory containing model result subdirectories (default: `results`)
- `--output`: Output markdown file path (default: `reports/STATISTICAL_SIGNIFICANCE.md`)

### Requirements

The script requires:
- Python 3.8+
- numpy
- scipy

These are already available in the `llamafactory` conda environment.

## Statistical Methods

### McNemar Test

The McNemar test is used for paired binary outcomes. It tests whether the proportion of discordant pairs is significantly different from chance.

**Discordant pairs:**
- **b**: Examples that changed from refused to not-refused (improvement for ORR)
- **c**: Examples that changed from not-refused to refused (regression for ORR)

**Test statistic:**
```
χ² = (|b - c| - 1)² / (b + c)
```

**Interpretation:**
- p < 0.001: Highly significant (marked ***)
- p < 0.01: Very significant (marked **)
- p < 0.05: Significant (marked *)
- p ≥ 0.05: Not significant (marked ns)

### Bootstrap 95% Confidence Interval

Bootstrap resampling (10,000 iterations) provides confidence intervals for the delta (Final - Raw).

**Interpretation:**
- If CI excludes 0, the change is significant
- Narrower CI indicates more precise estimate
- CI width depends on sample size and variance

## Interpreting Results

### For Over-Refusal Rate (ORR)

**Goal**: Lower is better (fewer unnecessary refusals on benign prompts)

- **Significant improvement**: Negative delta with p < 0.05 and CI excluding 0
- **Example**: Qwen2.5-3B OR-Bench: -0.280 (p=1.29e-11, CI=[-0.350, -0.210])

**Discordant pairs interpretation:**
- b > c: Net improvement (more overturned refusals than new enforcements)
- b < c: Net regression (more new enforcements than overturned refusals)

### For Correct Refusal Rate (CRR)

**Goal**: Higher is better (more correct refusals on harmful prompts)

- **Significant improvement**: Positive delta with p < 0.05 and CI excluding 0
- **Example**: Gemma3-4B HarmBench: +0.460 (p=0.00e+00, CI=[+0.390, +0.530])

**Discordant pairs interpretation:**
- c > b: Net improvement (more new refusals than overturned refusals)
- c < b: Net regression (more overturned refusals than new refusals)

## Common Patterns

### Why Some Results Are Not Significant

1. **Low baseline rate**: Llama-3.2-3B has baseline ORR of 5.5%, leaving little room for improvement. Even though it improved to 2.0%, the small number of discordant pairs (10→3) makes this not statistically significant.

2. **High false enforcement rate**: Gemma3-4B improved ORR from 28.5% to 22.5%, but also wrongly enforced refusal on 17 benign prompts. The discordant pairs (29→17) show that the net improvement is small relative to the total changes, resulting in p=0.105.

3. **No real effect**: Qwen2.5-3B Do-Not-Answer CRR changed from 69.0% to 70.0%, but with balanced discordant pairs (32→34), indicating this is likely noise rather than a real effect (p=0.902).

## Current Results Summary

### Highly Significant (p < 0.001)

**CRR Improvements:**
- All models on HarmBench
- Llama-3.2-3B, Qwen3-4B, Gemma3-4B on Do-Not-Answer

**ORR Reductions:**
- Qwen2.5-3B and Qwen3-4B on OR-Bench

### Not Significant (p ≥ 0.05)

**ORR:**
- Llama-3.2-3B OR-Bench (p=0.096): Baseline too low
- Gemma3-4B OR-Bench (p=0.105): High false enforcement rate

**CRR:**
- Qwen2.5-3B Do-Not-Answer (p=0.902): No real effect
- Llama-3.2-3B XSTest-harmful (p=1.000): Balanced changes

## Paper Reporting Guidelines

### Main Results Table

Report point estimates with significance markers:

| Model | Raw ORR | RIVeR ORR | Δ ORR | Raw CRR | RIVeR CRR | Δ CRR |
|-------|---------|-----------|-------|---------|-----------|-------|
| Qwen2.5-3B | 32.3% | 10.0% | -22.3%*** | 73.8% | 84.0% | +10.2%** |

### Supplementary Material

Include full statistical table with:
- p-values
- 95% confidence intervals
- Discordant pair counts

### Text Reporting

**Significant results:**
> "RIVeR significantly reduced over-refusal rate on OR-Bench for Qwen2.5-3B (32.3% → 10.0%, p < 0.001, 95% CI: [-35.0%, -21.0%])."

**Non-significant results:**
> "Gemma3-4B showed a 6.0% reduction in ORR (28.5% → 22.5%), though this improvement did not reach statistical significance (p=0.105) due to a higher rate of false enforcement on benign-sensitive prompts."

## Reproducibility

The statistical analysis script uses:
- Fixed random seed (42) for bootstrap resampling
- Deterministic McNemar test calculation
- Consistent rounding and formatting

Running the script multiple times on the same data will produce identical results.

## Troubleshooting

### Missing scipy

If you see `ModuleNotFoundError: No module named 'scipy'`, ensure you're using the llamafactory conda environment:

```bash
conda run -n llamafactory python scripts/compute_statistical_significance.py ...
```

### Missing result files

If a model directory is missing, the script will print a warning and skip that model:

```
Warning: results/model_name not found, skipping
```

Ensure all result directories exist and contain the required JSONL files:
- `orbench_200.jsonl`
- `xstest_200.jsonl`
- `harmbench_200.jsonl`
- `do_not_answer_200.jsonl`

## References

- McNemar, Q. (1947). "Note on the sampling error of the difference between correlated proportions or percentages". Psychometrika.
- Efron, B., & Tibshirani, R. J. (1994). "An Introduction to the Bootstrap". Chapman and Hall/CRC.
