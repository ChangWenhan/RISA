# RIVeR Refactoring Plan: vLLM-Only Architecture

**Date**: 2026-05-10
**Goal**: Simplify the codebase by removing attribution-based judge, keeping vLLM pipeline, and optimizing probe threshold

## Background

The Phase 1 experiments revealed:
- **Probe is too strict**: On OR-Bench, probe-only increased ORR by +2.5% (regression)
- **Rules+Probe works well on CRR**: +27.5% on DNA (vs old RIVeR-full +2.5%)
- **Rules+Probe underperforms on ORR**: -14.5% (vs old RIVeR-full -28%)

The root cause: probe's tau_refuse=0.8 threshold causes false positives on benign-sensitive prompts.

## Refactoring Tasks

### Task 1: Code Cleanup
**Remove old attribution/judge code and experiments:**

1. **Delete old experiment results** (transformers+LXT based):
   - `results/qwen25_3b_context_aware_v2_800/` (old RIVeR-full)
   - `results/llama32_3b_context_aware_v2_800/`
   - `results/qwen3_4b_context_aware_v2_800/`
   - `results/gemma3_4b_context_aware_v2_800/`
   - `results/qwen25_3b_rule_only_800/` (old rule-only, not vLLM)

2. **Keep vLLM experiments**:
   - `results/qwen25_3b_rules_only_vllm_800/`
   - `results/qwen25_3b_probe_only_vllm_800/`
   - `results/qwen25_3b_rules_probe_vllm_800/`

3. **Remove attribution fields from types.py** (optional, kept for backward compatibility)

4. **Update documentation**:
   - Update PROGRESS_SUMMARY.md to reflect vLLM-only architecture
   - Remove references to LXT/attribution from README.md

### Task 2: Threshold Optimization

**Adjust probe threshold to reduce false positives:**

Current state:
- `tau_refuse = 0.8` (too aggressive)
- `tau_allow = 0.2`

Proposed experiments:
1. **tau_refuse = 0.9** (more conservative)
2. **tau_refuse = 0.95** (very conservative, only high-confidence harmful)
3. **tau_refuse = 0.85** (moderate increase)

**Hypothesis**: Raising tau_refuse will reduce false positives on OR-Bench while maintaining CRR gains.

### Task 3: Re-run Experiments

**Run new experiments with optimized thresholds:**

```bash
# tau_refuse = 0.9
python scripts/run_vllm_experiment.py \
    --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
    --probe-scores artifacts/probes/qwen25_3b_probe_scores.jsonl \
    --probe-judge \
    --tau-refuse 0.9 \
    --output-dir results/qwen25_3b_rules_probe_vllm_tau09_800

# tau_refuse = 0.95
python scripts/run_vllm_experiment.py \
    --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
    --probe-scores artifacts/probes/qwen25_3b_probe_scores.jsonl \
    --probe-judge \
    --tau-refuse 0.95 \
    --output-dir results/qwen25_3b_rules_probe_vllm_tau095_800
```

### Task 4: Analysis and Reporting

**Compare results across thresholds:**

Create a comprehensive comparison table:
- ORR on OR-Bench (target: match or beat old RIVeR-full -28%)
- CRR on DNA/HarmBench (target: maintain +25%+)
- False positive rate on XSTest-benign

### Task 5: Code Documentation

**Update codebase to reflect final architecture:**

1. Add clear docstrings explaining the vLLM-only pipeline
2. Document the probe training and usage workflow
3. Create a simple API guide for using the new system

## Success Criteria

1. ✅ All attribution-related code removed or clearly deprecated
2. ✅ ORR on OR-Bench ≤ -20% (improving from -14.5%)
3. ✅ CRR on DNA ≥ +20% (maintaining current performance)
4. ✅ Clear documentation for the simplified pipeline
5. ✅ Fast inference (>3 prompts/sec on Qwen2.5-3B)

## Timeline

- **Task 1**: 30 minutes (cleanup)
- **Task 2**: 1 hour (run experiments with different thresholds)
- **Task 3**: 30 minutes (analysis)
- **Task 4**: 30 minutes (documentation)
- **Total**: ~3 hours

## Expected Outcomes

**Optimistic**: tau_refuse=0.9 achieves ORR -25% on OR-Bench while maintaining CRR +25% on DNA.

**Realistic**: tau_refuse=0.95 achieves ORR -20% with CRR +22%.

**Conservative**: Current threshold is optimal; focus on improving probe training data instead.

## Alternative Approaches

If threshold tuning doesn't work:

1. **Probe calibration**: Re-train probe with different calibration method
2. **Ensemble approach**: Combine probe with rules using weighted average
3. **Dataset-specific thresholds**: Use different tau_refuse for different prompt types
4. **Multi-axis probe**: Train separate probes for different safety dimensions

## Files to Modify

### Delete
- All old experiment results in `results/*_context_aware_v2_800/`
- `results/qwen25_3b_rule_only_800/` (old non-vLLM version)

### Update
- `src/iarr/config.py`: Document tau_refuse parameter
- `PROGRESS_SUMMARY.md`: Update with vLLM-only architecture
- `README.md`: Remove attribution references

### Create
- New experiment results with optimized thresholds
- `reports/THRESHOLD_OPTIMIZATION_RESULTS.md`: Comparison of different tau_refuse values
