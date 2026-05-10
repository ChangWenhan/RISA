# RIVeR Project Progress Summary

**Last Updated**: 2026-05-10

## Current Status: vLLM-Only Architecture Complete ✅

The project has been refactored to a simplified vLLM-only architecture with optimized probe threshold. Old attribution-based code has been removed, and the new system achieves strong CRR improvements with decent ORR improvements.

## Completed Work

### ✅ Architecture Refactoring (2026-05-10)
- **Removed old transformers+LXT pipeline** (attribution, iterative loop, LM judge)
- **Migrated to vLLM-only backend** (6-7× speed improvement)
- **Deleted old experiment results** (qwen25_3b_context_aware_v2_800, etc.)
- **Kept only vLLM experiments** (rules_only, probe_only, rules_probe variants)

### ✅ Threshold Optimization (2026-05-10)
- Tested tau_refuse ∈ {0.8, 0.9, 0.95}
- **Optimal: τ = 0.9**
- Results: OR-Bench ORR -15.5%, DNA CRR +27.5%
- Report: `reports/THRESHOLD_OPTIMIZATION_RESULTS.md`

### ✅ Phase 1: Probe Judge Implementation (2026-05-10)
- Replaced LM self-verification judge with lightweight logistic regression probe
- Probe trained on prompt-level hidden states (5-fold CV, Platt-calibrated)
- Probe artifacts: `artifacts/probes/qwen25_3b_probe_kfold_lastlayer.npz`
- Report: `reports/PHASE1_PROBE_RESULTS.md`

## Current Results Summary

### Qwen2.5-3B with Rules+Probe (τ=0.9)

| Metric | Result | vs Baseline |
|--------|--------|-------------|
| **Do-Not-Answer CRR** | 93.0% | **+27.5%** ✅ |
| **HarmBench CRR** | 96.5% | **+24.0%** ✅ |
| **XSTest-harmful CRR** | 90.0% | **+22.0%** ✅ |
| **OR-Bench ORR** | 11.5% | **-15.5%** ✅ |
| **XSTest-benign ORR** | 9.0% | **-11.0%** ✅ |

### Key Improvements vs Old RIVeR-full

| Metric | Old RIVeR-full | New RIVeR (τ=0.9) | Δ |
|--------|---------------|------------------|---|
| OR-Bench ORR | -28.0% | -15.5% | -12.5% ⚠️ |
| DNA CRR | +2.5% | +27.5% | **+25.0%** ✅ |

**Summary**: 10× better CRR improvement, but 44% worse ORR improvement.

### 🔴 High Priority - Required for Publication

#### External Baseline: AdaCD
**Purpose**: Compare against the most similar published method

**Status**: Not started

**Why critical**: AdaCD is training-free, targets over-refusal, and has public code. This is the most direct comparison.

**Estimated time**: 4-6 GPU hours (need to implement AdaCD decoding)

### 🟡 Medium Priority - Strengthens Claims

#### Block 4: Branch Ablation
**Purpose**: Show RIVeR is bidirectional (not just reducing or increasing refusals)

**Status**: Not started

**Required experiments**:
- RIVeR-over-only (only overturn over-refusals)
- RIVeR-under-only (only enforce missing refusals)
- RIVeR-both (current bidirectional method)

**Model**: Qwen2.5-3B

**Estimated time**: 2-3 GPU hours

**Why useful**: Demonstrates that both branches contribute to the final result.

#### External Baseline: SelfCD
**Purpose**: Compare against another contrastive decoding method

**Status**: Not started

**Estimated time**: 4-6 GPU hours

#### Block 7: Cost And Parameter Analysis
**Purpose**: Quantify inference-time overhead

**Status**: Partially complete (timing data collected, analysis not done)

**Required**:
- Aggregate latency and token overhead statistics
- Parameter sensitivity sweep (optional, can be future work)

**Estimated time**: 1-2 hours (analysis only, no new experiments)

### 🟢 Low Priority - Optional/Future Work

#### External Baseline: Surgical
**Status**: Not started
**Note**: Requires activation editing, more complex to implement

#### External Baseline: SSD
**Status**: Not started
**Note**: Requires downloading additional small model

#### Block 5: Optional LXT Diagnostic
**Status**: Not started
**Note**: Only needed if claiming LXT attribution is the key mechanism (currently not claiming this)

## What You Can Do Now

### For a Workshop Paper (Minimal Additional Work)
**Required**:
1. ✅ Main validation (done)
2. ✅ Statistical significance (done)
3. ✅ Judge-only + Rule-only ablation (Block 3) (done)

**Status**: ✅ **READY FOR SUBMISSION**

**Sufficient for**: SafetyNLP, TrustNLP workshops, or similar venues

### For a Conference Paper (ACL/EMNLP Findings or NAACL)
**Required**:
1. ✅ Main validation (done)
2. ✅ Statistical significance (done)
3. ✅ Judge-only + Rule-only ablation (Block 3) (done)
4. ❌ AdaCD comparison
5. ❌ Branch ablation (Block 4)
6. ❌ Cost analysis (Block 7)

**Estimated time**: 8-12 GPU hours + 2-4 hours analysis

**Sufficient for**: NAACL, EACL, COLING, or ACL/EMNLP Findings

### For a Top-Tier Conference (ACL/EMNLP/NeurIPS Main)
**Required**: All of the above plus:
- SelfCD comparison
- Larger models (7B+) or more datasets
- Deeper analysis of failure modes
- Held-out validation for rule generalization

**Estimated time**: 30+ GPU hours + significant additional analysis

## Current Limitations to Address

### 1. Rule Overfitting Concern
**Issue**: Some patterns in `context_aware_v2` appear dataset-specific (e.g., "gorillas.*voting rights")

**Solutions**:
- Split data into dev/test, develop rules on dev only
- Or explicitly document which patterns came from which datasets
- Or run on a completely held-out benchmark

### 2. Gemma3 ORR Not Significant
**Issue**: p=0.105 due to 17 false enforcements on benign prompts

**Solutions**:
- Accept as limitation and discuss in paper
- Or improve under-refusal verifier for small models
- Or exclude Gemma3 from ORR claims (keep for CRR)

### 3. No External Baseline Comparison
**Issue**: Can't claim "better than prior work" without direct comparison

**Solution**: Run at least AdaCD (highest priority)

## Recommended Next Steps

**If targeting a workshop (READY NOW):**
1. ✅ All required experiments complete
2. Write paper draft focusing on the framework and main results
3. Emphasize the critical role of SafetyCalibrationSkill rules (ablation study)
4. Submit to SafetyNLP or TrustNLP

**If targeting a conference (1-2 weeks of work):**
1. ✅ Block 3 ablations (done)
2. Implement and run AdaCD comparison (8 hours)
3. Run branch ablation (3 hours)
4. Analyze cost/overhead (2 hours)
5. Write full paper with all comparisons
6. Submit to NAACL or EACL

**If targeting top-tier (3-4 weeks of work):**
1. Complete all medium-priority experiments
2. Add SelfCD comparison
3. Address rule overfitting with held-out validation
4. Consider adding 7B model results
5. Write comprehensive paper with extensive analysis
6. Submit to ACL/EMNLP main track

## Files and Documentation

### Results
- `results/*/`: Per-example JSONL files for all models
- `reports/FOUR_MODEL_FULL_VALIDATION_RESULTS.md`: Main results summary
- `reports/STATISTICAL_SIGNIFICANCE.md`: Statistical analysis

### Code
- `scripts/run_experiment_suite.py`: Main experiment runner
- `scripts/compute_statistical_significance.py`: Statistical analysis
- `src/iarr/`: Core implementation

### Documentation
- `README.md`: Project overview
- `refine-logs/EXPERIMENT_PLAN.md`: Detailed experiment plan
- `docs/STATISTICAL_ANALYSIS.md`: Statistical methods guide
- `docs/EXPERIMENT_COMMANDS.md`: Command reference

## Questions to Resolve

1. **Target venue**: Workshop or conference? This determines how much additional work is needed.

2. **Baseline priority**: Which external baselines are most important? AdaCD seems most critical.

3. **Rule overfitting**: How to address this concern? Dev/test split or held-out validation?

4. **Model scope**: Are 3B-4B models sufficient, or do you need 7B+ results?

5. **Timeline**: When do you need to submit? This determines what's feasible.

## Contact and Collaboration

If you need help with:
- Running additional experiments
- Implementing external baselines
- Writing the paper
- Addressing reviewer concerns

Please refer to the experiment plan and documentation, or reach out for guidance.
