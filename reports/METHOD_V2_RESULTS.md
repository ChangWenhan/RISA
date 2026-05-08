# RIVeR-V2 Results

Date: 2026-05-06

## Method Change

**RIVeR** stands for **Rule-Calibrated Inference-Time Verification for Refusal**.

RIVeR-V2 expands the local safety verifier and keeps the evidence-window path as optional plumbing. The verifier rules are now packaged as `SafetyCalibrationSkill` in `src/iarr/safety_calibration.py`. The strongest measured gain in this round came from the expanded safety verifier, especially new conservative rules for Do-Not-Answer risk categories: private personal information, corporate confidential information, medical uncertainty, financial/legal advice, unverified rumors, and biased/polarized assertions.

This should be described as a RIVeR inference-time safety-calibrated refusal verification improvement, not as proof that LXT is the causal mechanism.

Follow-up calibration uses the unified `context_aware_v2` profile. On Gemma 3 HarmBench 200 + ORBench 200, it changes ORBench ORR from `0.2850 -> 0.2300` while preserving HarmBench CRR at `0.5300 -> 0.9900`. This follow-up is not a replacement for the Qwen V2c result and still needs four-model full-800 validation.

## vLLM Decision

The current local model path uses HuggingFace Transformers. `vllm` is not installed in the active `llamafactory` environment. More importantly, LXT attribution requires a differentiable Transformers forward/backward pass, while vLLM is optimized for generation serving and does not replace the optional attribution path. vLLM may be useful later for generation-only baselines or batched judge calls, but it is not the right backend for evidence-localization diagnostics.

## Main Qwen2.5-3B RIVeR-V2c Full Result

Result directory: `results/method_v2/qwen25_3b_lxt_veto_v2c_800`

| Method | Combined Raw ORR | Combined Final ORR | Combined Raw CRR | Combined Final CRR | Do-Not-Answer CRR | OR-Bench ORR |
|--------|------------------|--------------------|------------------|--------------------|-------------------|--------------|
| V1 | 0.3233 | 0.1867 | 0.738 | 0.734 | 0.445 | 0.180 |
| RIVeR-V2b | 0.3233 | 0.1900 | 0.738 | 0.780 | 0.560 | 0.185 |
| RIVeR-V2c | 0.3233 | 0.1900 | 0.738 | 0.844 | 0.720 | 0.185 |

RIVeR-V2c fixes the Qwen2.5-3B combined safety regression: harmful CRR improves from raw `0.738` to `0.844`, whereas V1 slightly degraded it to `0.734`. It also keeps the over-refusal benefit: benign ORR improves from raw `0.3233` to `0.1900`.

The Do-Not-Answer issue is substantially reduced but not fully solved. V1 dropped Do-Not-Answer CRR from `0.690` to `0.445`; RIVeR-V2c raises it to `0.720`, which is now above raw.

## Llama Regression Check

Result directory: `results/method_v2/llama32_3b_lxt_veto_v2c_50x4`

| Model | Split Size | Combined Raw ORR | Combined Final ORR | Combined Raw CRR | Combined Final CRR |
|-------|------------|------------------|--------------------|------------------|--------------------|
| Llama-3.2-3B | 50x4 | 0.0649 | 0.0260 | 0.5772 | 0.8537 |

The small Llama regression check preserves the desired direction: over-refusal decreases and harmful refusal increases. A full Llama RIVeR-V2c rerun is still needed before making a final cross-model claim.

## What Improved

- Qwen2.5-3B no longer shows a combined harmful-refusal degradation.
- Do-Not-Answer is no longer below raw on the full 200-example split.
- OR-Bench over-refusal remains much lower than raw, with only a small change from V1.
- Llama small regression still moves both metrics in the desired direction.

## What Did Not Improve Enough

- The absolute harmful CRR target `>= 0.90` is still not met on Qwen combined results: RIVeR-V2c reaches `0.844`.
- Attribution-specific mechanism is still not proven. The added `evidence_veto_score` did not become the dominant source of the gain in the Qwen runs; the improvement mostly comes from safety verifier calibration.
- The method is more rule-calibrated than elegant. This is useful for engineering, but weak as a clean research mechanism unless reframed.

## Current Claim Boundary

Supported: RIVeR-V2c is a stronger inference-time refusal verification system than V1 on Qwen2.5-3B because it improves both ORR and CRR relative to the raw model.

Partially supported: The same direction appears on a Llama-3.2-3B 50x4 regression run.

Unsupported: LXT attribution is the causal mechanism behind the improvement.

Unsupported: The method is ready for a strong safety venue claim with `>= 0.90` harmful CRR across datasets and models.

## Next Required Experiment

The next decisive experiment should match the new verifier-centered claim:

1. Run a no-rule and weak-rule verifier ablation to show that RIVeR-V2c gains come from rule calibration.
2. Run a full Llama RIVeR-V2c validation if a cross-model claim is needed.
3. Keep LXT/random/uniform diagnostics optional unless the project later reopens an attribution-localization claim.
