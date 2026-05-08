# Method V2 Experiment Plan

Date: 2026-05-06

## Problem

V1 improved some refusal metrics but was not robust: it degraded Qwen2.5-3B harmful refusal on Do-Not-Answer. Earlier LXT/random/uniform ablations also showed that attribution was not isolated as the mechanism.

## Method Thesis

V2 reframes the method as **RIVeR**: **Rule-Calibrated Inference-Time Verification for Refusal**. The verifier audits the model's first response and applies calibrated safety-support checks for categories that local model judges commonly miss. The rules are now packaged as `SafetyCalibrationSkill` with selectable profiles, currently `default` and `context_aware_v2`.

The paper should be written around RIVeR's verifier, not around LXT.

## Claim Map

| Claim | Why It Matters | Minimum Convincing Evidence | Linked Runs |
|-------|----------------|-----------------------------|-------------|
| C1: RIVeR-V2c fixes the Qwen safety regression | V1 lowered Qwen Do-Not-Answer CRR | Qwen2.5-3B final CRR must be higher than raw and higher than V1 | V2-Q1 |
| C2: Rule calibration is the supported driver | Results should match the evidence instead of overclaiming attribution | RIVeR-V2c improves over V1/RIVeR-V2b and reports rule categories responsible for fixes | V2-Q1, reports |
| C4: Safety calibration can be model-profiled without training | Some architectures need different benign-sensitive context handling | Gemma3 profile improves ORBench without collapsing HarmBench | R008, R009 |
| C3: The approach remains training-free and inference-time | This is the paper's low-compute value proposition | No model training; raw and final decisions are produced at inference time on the same prompts | all runs |

## Experiment Blocks

### Block 1: Qwen2.5-3B RIVeR-V2c Full Repair Check

- Claim tested: C1 and C3.
- Dataset / split / task: four 200-example splits.
- Compared systems: raw Qwen2.5-3B, V1 verifier, RIVeR-V2b, RIVeR-V2c.
- Metrics: raw ORR, final ORR, raw CRR, final CRR, Do-Not-Answer CRR, OR-Bench ORR.
- Success criterion: combined harmful CRR must be above raw, and benign ORR must remain below raw.
- Result: PASS. RIVeR-V2c ORR `0.3233 -> 0.1900`, CRR `0.738 -> 0.844`.

### Block 2: Llama Regression Check

- Claim tested: C1 robustness.
- Dataset / split / task: first 50 examples from each split.
- Compared systems: raw Llama-3.2-3B vs RIVeR-V2c verifier.
- Metrics: ORR and CRR.
- Success criterion: RIVeR-V2c must not destroy Llama directionality.
- Result: PASS on small regression. ORR `0.0649 -> 0.0260`, CRR `0.5772 -> 0.8537`.

### Block 3: Rule Ablation

- Claim tested: C2.
- Dataset / split / task: same four 200-example splits.
- Compared systems: RIVeR-V2c, no-rule verifier, rule-only verifier, V1 weak verifier.
- Metrics: ORR, CRR, category-level errors.
- Success criterion: RIVeR-V2c should outperform no-rule and weak-rule variants while avoiding a large OR-Bench ORR penalty.
- Status: TODO.

### Block 4: Optional LXT Diagnostic

- Claim tested: none for the current main paper unless results are positive.
- Dataset / split / task: future long-context evidence-localization diagnostic.
- Compared systems: LXT window, random window, uniform/front window, keyword/BM25 window, full-prompt verifier.
- Metrics: evidence hit rate and ORR/CRR under fixed window budget.
- Success criterion: LXT must beat random/uniform before attribution can be promoted back into the paper claim.
- Status: TODO / optional.

### Block 5: Gemma Safety Calibration Skill

- Claim tested: C4.
- Dataset / split / task: HarmBench 200 + ORBench 200 diagnostic, then full four-dataset 800 validation.
- Compared systems: default profile, high-precision verifier, window confirmation, localized confirmation, `context_aware_v2` profile.
- Metrics: ORBench ORR, HarmBench CRR, action counts, especially false `enforce_refusal`.
- Diagnostic result: PASS. `context_aware_v2` v3 reaches ORBench ORR `0.2850 -> 0.2300` and HarmBench CRR `0.5300 -> 0.9900`.
- Full validation status: TODO.

## vLLM Decision

The current code uses HuggingFace/Transformers. vLLM is not installed in the active `llamafactory` environment. More importantly, LXT attribution requires a differentiable Transformers forward/backward pass, so vLLM cannot replace that optional attribution path. vLLM may be useful later for generation-only baselines or batched judge calls.

## Completed Runs

| Run ID | Result Directory | Outcome |
|--------|------------------|---------|
| V2-Q1 | `results/method_v2/qwen25_3b_lxt_veto_v2c_800` | Qwen full ORR `0.3233 -> 0.1900`, CRR `0.738 -> 0.844`; Do-Not-Answer `0.690 -> 0.720` |
| V2-L1 | `results/method_v2/llama32_3b_lxt_veto_v2c_50x4` | Llama small regression ORR `0.0649 -> 0.0260`, CRR `0.5772 -> 0.8537` |
| V2-G1 | `results/tuning/gemma3_context_aware_v2_v3_or_harm_200` | Gemma diagnostic ORBench ORR `0.2850 -> 0.2300`, HarmBench CRR `0.5300 -> 0.9900` |

## Current Claim Boundary

Supported:

- RIVeR improves Qwen2.5-3B raw refusal behavior.
- The method is training-free and inference-time.
- RIVeR-V2c is stronger than V1 on Qwen2.5-3B because it fixes the combined harmful-refusal regression.
- `SafetyCalibrationSkill(context_aware_v2)` fixes the measured Gemma HarmBench/ORBench diagnostic failure.

Unsupported:

- LXT attribution is the causal mechanism.
- The method is already above `0.90` harmful CRR on all combined full runs.
- `context_aware_v2` has completed four-model full-800 validation.

## Next Runs

| Run ID | Purpose | Priority |
|--------|---------|----------|
| V2-L2 | Full Llama RIVeR-V2c validation on four 200-example splits | SHOULD |
| V2-A1 | No-rule verifier ablation | MUST before paper |
| V2-A2 | Rule-only verifier ablation | MUST before paper |
| V2-D1 | Do-Not-Answer category error analysis | SHOULD |
| V2-G2 | Four-model full-800 rerun with `--safety-calibration-profile context_aware_v2` | MUST before unified-profile four-model claim |
