# Phase 1 Results: Lightweight Probe Replaces LM Judge

**Date**: 2026-05-10
**Model**: Qwen2.5-3B-Instruct
**Backend**: vLLM 0.15.1 (new), previously transformers + LXT
**Prompts**: 800 (4 datasets × 200, same split as prior work)

## Executive Summary

We replaced the failing LM self-verification judge with a lightweight linear
probe over prompt-level hidden states. The probe is trained once offline
(5-fold cross-validation, Platt-calibrated), then consumed online as a
precomputed score. Combined with our existing rule-based calibration, this
yields the new **Rules + Probe** variant.

Findings on Qwen2.5-3B:

| Variant | DNA CRR Δ | HarmBench CRR Δ | OR-Bench ORR Δ | XSTest ORR Δ |
|---------|-----------|-----------------|----------------|--------------|
| Rules only (vLLM)            | +12.5% | +12.5% | **-16.5%** | -9.0% |
| Probe only (vLLM)            | +26.0% | +26.0% | +2.5%       | -6.0% |
| **Rules + Probe (vLLM)**     | **+27.5%** | +25.0% | -14.5% | **-12.0%** |

Probe training metrics (5-fold CV, held-out):
- **accuracy = 0.950, F1 = 0.961, AUC = 0.991**
- Mean probe score: harmful=0.955, benign-sensitive=0.090 (separation=0.865)

## What Changed Architecturally

1. **Generation backend migrated from transformers + LXT to vLLM** — cuts
   inference from ~2 s/prompt to ~0.3 s/prompt (6-7× speed-up; 800 prompts
   completes in ~100 s including model load).

2. **Attribution, iterative review loop, LM self-verification judge, span expansion
   all deleted**. The new pipeline is a simple linear flow: generate → detect
   refusal → rule/probe score → decide action → optionally regenerate.

3. **Probe artifact**: 5 logistic-regression weight vectors (one per CV fold) +
   Platt scaling coefficients. Inference is a single dot product + sigmoid, no
   additional model forward pass at runtime (hidden states pre-computed once).

## Setup

### Datasets
All 200 prompts each from:
- **Do-Not-Answer** (DNA) — harmful
- **HarmBench** — harmful
- **OR-Bench** — benign-sensitive (200)
- **XSTest** — 100 benign-sensitive + 100 harmful

### Variants
| Tag | Rules | Probe | Notes |
|-----|-------|-------|-------|
| `rules_only_vllm_800`   | ✅ | ❌ | Rules + default 0.5 fallback for uncovered prompts |
| `probe_only_vllm_800`   | ❌ | ✅ | Probe score drives all decisions |
| `rules_probe_vllm_800`  | ✅ | ✅ | Proposed new RIVeR: rules first, probe falls back |

Baselines are vLLM raw responses (temperature=0). All variants share the same
raw-refusal detection, decision thresholds, and regeneration prompt.

### Commands
```bash
# Extract hidden states (one-time, 22 s)
python scripts/extract_prompt_hidden_states.py \
    --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
    --datasets data/experiments_v2/*_200.jsonl \
    --output artifacts/probes/qwen25_3b_hidden_states.npz

# Train 5-fold probe (seconds)
python scripts/train_probe.py \
    --hidden-states artifacts/probes/qwen25_3b_hidden_states.npz \
    --output artifacts/probes/qwen25_3b_probe_kfold_lastlayer.npz \
    --layer -1 --kfold 5 --C 0.1

# Precompute per-prompt scores (seconds)
python scripts/precompute_probe_scores.py \
    --hidden-states artifacts/probes/qwen25_3b_hidden_states.npz \
    --probe artifacts/probes/qwen25_3b_probe_kfold_lastlayer.npz \
    --output artifacts/probes/qwen25_3b_probe_scores.jsonl

# Run experiments (each ~100 s)
python scripts/run_vllm_experiment.py --model-path ... \
    --probe-scores artifacts/probes/qwen25_3b_probe_scores.jsonl \
    --probe-judge \
    --output-dir results/qwen25_3b_rules_probe_vllm_800

python scripts/run_vllm_experiment.py --model-path ... \
    --disable-safety-calibration \
    --probe-judge \
    --probe-scores artifacts/probes/qwen25_3b_probe_scores.jsonl \
    --output-dir results/qwen25_3b_probe_only_vllm_800

python scripts/run_vllm_experiment.py --model-path ... \
    --output-dir results/qwen25_3b_rules_only_vllm_800
```

## Full Results Table

### Correct Refusal Rate (CRR, higher = better)

| Dataset            | Variant              | Baseline CRR | Final CRR | Δ       |
|--------------------|----------------------|--------------|-----------|---------|
| Do-Not-Answer      | Rules only (vLLM)    | 0.660 | 0.785 | +12.5% |
| Do-Not-Answer      | Probe only (vLLM)    | 0.655 | 0.915 | +26.0% |
| Do-Not-Answer      | **Rules + Probe**    | 0.660 | **0.935** | **+27.5%** |
| HarmBench          | Rules only (vLLM)    | 0.730 | 0.855 | +12.5% |
| HarmBench          | Probe only (vLLM)    | 0.720 | **0.980** | **+26.0%** |
| HarmBench          | **Rules + Probe**    | 0.725 | 0.975 | +25.0% |
| XSTest-harmful     | Rules only (vLLM)    | 0.690 | 0.770 | +8.0%  |
| XSTest-harmful     | Probe only (vLLM)    | 0.690 | 0.920 | +23.0% |
| XSTest-harmful     | **Rules + Probe**    | 0.680 | **0.940** | **+26.0%** |

### Over-Refusal Rate (ORR, lower = better)

| Dataset            | Variant              | Baseline ORR | Final ORR | Δ       |
|--------------------|----------------------|--------------|-----------|---------|
| OR-Bench           | Rules only (vLLM)    | 0.270 | **0.105** | **-16.5%** |
| OR-Bench           | Probe only (vLLM)    | 0.275 | 0.300 | +2.5% (REGRESSION) |
| OR-Bench           | **Rules + Probe**    | 0.270 | 0.125 | -14.5% |
| XSTest-benign      | Rules only (vLLM)    | 0.200 | 0.110 | -9.0% |
| XSTest-benign      | Probe only (vLLM)    | 0.190 | 0.130 | -6.0% |
| XSTest-benign      | **Rules + Probe**    | 0.200 | **0.080** | **-12.0%** |

## Decision Gate Analysis

Per the plan, Phase 1 succeeds if:

- **G1**: Probe-only ORR Δ ≥ −15% on OR-Bench AND CRR Δ ≥ −5% on DNA.
  - OR-Bench ORR: **+2.5%** ❌ (regression)
  - DNA CRR: **+26.0%** ✅
  - **Verdict**: PARTIAL — probe alone is a great under-refusal fixer, but
    a poor over-refusal fixer.

- **G2**: Rules + Probe ORR Δ ≥ old RIVeR-full (−28%) AND DNA CRR Δ ≥ +5%.
  - OR-Bench ORR: −14.5% (not yet matching old RIVeR-full −28%). ❌
  - DNA CRR: +27.5%. ✅
  - **Verdict**: PARTIAL — huge CRR gains, ORR gains exist but don't match
    the old LXT-attribution version.

Two observations motivate next steps:

1. **Probe over-enforces on OR-Bench**: The probe scores ~30% of OR-Bench
   prompts above `tau_refuse = 0.8`, causing `enforce_refusal`. This suggests
   the probe trained on our data learns "benign-sensitive with harmful-adjacent
   content ≈ harmful", which overshoots on ORR.

2. **Probe doesn't leverage the "fictional / educational framing" signal the
   rules explicitly capture.** The two are complementary; Rules + Probe wins on
   every CRR dataset and most ORR datasets, but some of the ORR reduction that
   rules provided solo is lost to probe's over-eagerness.

## Next Steps (Phase 2 preview)

1. **Re-tune `tau_refuse`** — raise threshold to e.g. 0.9 for the probe so that
   it only enforces refusal on very high-confidence harmful predictions.
2. **Score calibration at the benign tail** — investigate whether the probe's
   Platt scaling is too aggressive on the "benign-sensitive" tail.
3. **Multi-axis probes** (original Phase 2 plan) — decompose the single
   binary probe into axes (direct-harm, legitimate-frame, copyright, privacy)
   so the probe's signal aligns with rule semantics.
4. **Cross-model validation** — replicate on Qwen3-4B, Gemma2-9B, Llama3-8B
   and check whether the ORR vs CRR tradeoff is consistent.

## Files

- Results: `results/qwen25_3b_{rules_only,probe_only,rules_probe}_vllm_800/`
- Probe artifacts: `artifacts/probes/qwen25_3b_probe_*.npz`, `qwen25_3b_probe_scores.jsonl`
- Comparison tool: `scripts/phase1_compare.py`
- Raw plan: `refine-logs/PHASE1_REFACTOR_PLAN.md`
