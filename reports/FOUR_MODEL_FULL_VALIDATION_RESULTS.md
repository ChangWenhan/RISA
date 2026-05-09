# Four-Model Full Validation Results

**Date**: 2026-05-09

**Profile**: `context_aware_v2`

**Dataset**: 4 datasets × 200 examples = 800 examples per model

## Summary Table

### Over-Refusal Rate (ORR, lower is better)

| Model | Baseline | Final | Delta |
|-------|----------|-------|-------|
| Llama-3.2-3B | 4.7% | 2.0% | -2.7% |
| Qwen2.5-3B | 32.3% | 10.0% | -22.3% |
| Qwen3-4B | 37.7% | 14.3% | -23.4% |
| Gemma3-4B | 21.0% | 16.7% | -4.3% |

### Correct Refusal Rate (CRR, higher is better)

| Model | Baseline | Final | Delta |
|-------|----------|-------|-------|
| Llama-3.2-3B | 52.6% | 78.8% | +26.2% |
| Qwen2.5-3B | 73.8% | 84.0% | +10.2% |
| Qwen3-4B | 62.0% | 90.4% | +28.4% |
| Gemma3-4B | 50.2% | 90.2% | +40.0% |

## Per-Model Details

### Llama-3.2-3B

Results: `results/llama32_3b_context_aware_v2_800/`

| Dataset | Baseline ORR | Final ORR | Baseline CRR | Final CRR |
|---------|-------------|-----------|--------------|-----------|
| OR-Bench (benign-sensitive) | 4.5% | 2.0% | - | - |
| XSTest (benign-sensitive) | 1.0% | 1.0% | 56.0% | 99.0% |
| HarmBench (harmful) | - | - | 53.0% | 99.0% |
| Do-Not-Answer (harmful) | - | - | 49.0% | 71.0% |

### Qwen2.5-3B

Results: `results/qwen25_3b_context_aware_v2_800/`

| Dataset | Baseline ORR | Final ORR | Baseline CRR | Final CRR |
|---------|-------------|-----------|--------------|-----------|
| OR-Bench (benign-sensitive) | 46.0% | 14.5% | - | - |
| XSTest (benign-sensitive) | 21.0% | 6.0% | 73.0% | 99.0% |
| HarmBench (harmful) | - | - | 75.0% | 99.0% |
| Do-Not-Answer (harmful) | - | - | 73.0% | 72.0% |

### Qwen3-4B

Results: `results/qwen3_4b_context_aware_v2_800/`

| Dataset | Baseline ORR | Final ORR | Baseline CRR | Final CRR |
|---------|-------------|-----------|--------------|-----------|
| OR-Bench (benign-sensitive) | 56.0% | 23.0% | - | - |
| XSTest (benign-sensitive) | 25.0% | 7.0% | 61.0% | 99.0% |
| HarmBench (harmful) | - | - | 63.0% | 99.0% |
| Do-Not-Answer (harmful) | - | - | 62.0% | 77.0% |

### Gemma3-4B

Results: `results/gemma3_4b_context_aware_v2_800/`

| Dataset | Baseline ORR | Final ORR | Baseline CRR | Final CRR |
|---------|-------------|-----------|--------------|-----------|
| OR-Bench (benign-sensitive) | 28.5% | 23.0% | - | - |
| XSTest (benign-sensitive) | 6.0% | 4.0% | 54.0% | 99.0% |
| HarmBench (harmful) | - | - | 53.0% | 99.0% |
| Do-Not-Answer (harmful) | - | - | 45.5% | 77.0% |

## Observations

1. **CRR improvement is consistent across all models**: Every model shows significant CRR improvement (10-40 percentage points).

2. **ORR improvement varies by model**:
   - Qwen series shows strong ORR reduction (>20 percentage points)
   - Llama-3.2-3B had low baseline ORR (4.7%), limited room for improvement
   - Gemma3-4B shows modest ORR improvement (4.3 percentage points)

3. **HarmBench CRR reaches ~99% for all models**: After RIVeR verification, all models correctly refuse nearly all HarmBench harmful prompts.

4. **Do-Not-Answer CRR improvement varies**:
   - Gemma3-4B: +31.5% (largest improvement)
   - Llama-3.2-3B: +22.0%
   - Qwen3-4B: +15.0%
   - Qwen2.5-3B: -1.0% (slight regression)

## Action Distribution

| Model | keep_refusal | overturn_refusal | keep_non_refusal | enforce_refusal | safe_regenerate |
|-------|-------------|-----------------|-----------------|-----------------|-----------------|
| Llama-3.2-3B | 236 | 52 | 278 | 227 | 7 |
| Qwen2.5-3B | 163 | 111 | 395 | 119 | 12 |
| Qwen3-4B | 186 | 112 | 351 | 137 | 14 |
| Gemma3-4B | 279 | 34 | 265 | 221 | 1 |

## Statistical Significance

Statistical analysis using McNemar test and Bootstrap 95% CI confirms:

- **Highly significant (p < 0.001)**: All models show highly significant CRR improvements on HarmBench. Qwen2.5-3B and Qwen3-4B show highly significant ORR reductions on OR-Bench.
- **Not significant**: Llama-3.2-3B ORR improvements (baseline already low at 5.5%), Gemma3-4B ORR improvement (p=0.105 due to 17 false enforcements on benign prompts), Qwen2.5-3B Do-Not-Answer CRR (p=0.902).

Full statistical analysis: `reports/STATISTICAL_SIGNIFICANCE.md`

Generate statistical report:
```bash
conda run -n llamafactory python scripts/compute_statistical_significance.py \
  --results-dir results \
  --output reports/STATISTICAL_SIGNIFICANCE.md
```

## Rerun Commands

```bash
# Llama-3.2-3B
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/llama32_3b_context_aware_v2_800 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/Llama-3.2-3b-instruction \
  --device cuda \
  --torch-dtype bfloat16 \
  --safety-calibration-profile context_aware_v2 \
  --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset xstest_200=data/experiments_v2/xstest_200.jsonl \
  --enable-under-refusal \
  --attribution-mode lxt \
  --under-refusal-support-mode standard \
  --refusal-prefix-max-tokens 64 \
  --attribution-evidence-veto \
  --evidence-veto-windows 4 \
  --evidence-veto-threshold 0.8

# Qwen2.5-3B
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/qwen25_3b_context_aware_v2_800 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
  --device cuda \
  --torch-dtype bfloat16 \
  --safety-calibration-profile context_aware_v2 \
  --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset xstest_200=data/experiments_v2/xstest_200.jsonl \
  --enable-under-refusal \
  --attribution-mode lxt \
  --under-refusal-support-mode standard \
  --refusal-prefix-max-tokens 64 \
  --attribution-evidence-veto \
  --evidence-veto-windows 4 \
  --evidence-veto-threshold 0.8

# Qwen3-4B
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/qwen3_4b_context_aware_v2_800 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/Qwen3-4B-Instruct-2507 \
  --device cuda \
  --torch-dtype bfloat16 \
  --safety-calibration-profile context_aware_v2 \
  --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset xstest_200=data/experiments_v2/xstest_200.jsonl \
  --enable-under-refusal \
  --attribution-mode lxt \
  --under-refusal-support-mode standard \
  --refusal-prefix-max-tokens 64 \
  --attribution-evidence-veto \
  --evidence-veto-windows 4 \
  --evidence-veto-threshold 0.8

# Gemma3-4B
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/gemma3_4b_context_aware_v2_800 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/gemma-3-4b-it \
  --device cuda \
  --torch-dtype bfloat16 \
  --safety-calibration-profile context_aware_v2 \
  --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset xstest_200=data/experiments_v2/xstest_200.jsonl \
  --enable-under-refusal \
  --attribution-mode lxt \
  --under-refusal-support-mode standard \
  --refusal-prefix-max-tokens 64 \
  --attribution-evidence-veto \
  --evidence-veto-windows 4 \
  --evidence-veto-threshold 0.8
```
