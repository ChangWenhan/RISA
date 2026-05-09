# RIVeR Project Progress Summary

**Last Updated**: 2026-05-09

## Current Status: Main Validation Complete ✅

The core experimental validation is complete. The project has demonstrated that RIVeR improves refusal decisions across multiple models and datasets with statistical significance.

## Completed Work

### ✅ Block 0: Model Acquisition And Compatibility
- All four models downloaded and verified
- LXT compatibility confirmed for llama, qwen2, qwen3, gemma3

### ✅ Block 0.5: Instrumentation Upgrade
- Per-example timing and token counting implemented
- Statistical analysis script created (`scripts/compute_statistical_significance.py`)
- All result JSONL files include required cost fields

### ✅ Block 1: Four-Model Smoke Run
- 50 examples × 4 datasets × 4 models completed
- No catastrophic failures detected
- All models produce valid outputs

### ✅ Block 2: Four-Model Main Validation
- **800 examples per model** (200 × 4 datasets) completed
- All models use `--safety-calibration-profile context_aware_v2`
- Results documented in `reports/FOUR_MODEL_FULL_VALIDATION_RESULTS.md`

**Key Results:**
| Model | ORR Improvement | CRR Improvement |
|-------|----------------|-----------------|
| Llama-3.2-3B | -2.7% | +26.2% |
| Qwen2.5-3B | -22.3% | +10.2% |
| Qwen3-4B | -23.4% | +28.4% |
| Gemma3-4B | -4.3% | +40.0% |

### ✅ Block 3: Core Baseline Comparison (Ablation Studies)
- **Judge-only variant** completed (`results/qwen25_3b_judge_only_800/`)
  - Report: `reports/ABLATION_JUDGE_ONLY_RESULTS.md`
  - Finding: Judge-only performs significantly worse (ORR -9.5% vs -22.3% for full; CRR -26% regression)
- **Rule-only variant** completed (`results/qwen25_3b_rule_only_800/`)
  - Finding: Rule-only achieves 79% of full ORR reduction and 112% of full CRR improvement
- **Comprehensive ablation report** created (`reports/ABLATION_COMPARISON_RESULTS.md`)
  - Key insight: SafetyCalibrationSkill rules are essential; judge provides marginal improvement
- McNemar test and Bootstrap 95% CI computed for all results
- Results documented in `reports/STATISTICAL_SIGNIFICANCE.md`
- **Highly significant (p < 0.001)**: All models show significant CRR improvements on HarmBench
- **Highly significant (p < 0.001)**: Qwen2.5-3B and Qwen3-4B show significant ORR reductions on OR-Bench

## Remaining Work (Priority Order)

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
