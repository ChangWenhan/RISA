# Archived Strict Tuning Report

Date: 2026-05-06

This report is archived and no longer represents the current research direction.

The old strict-tuning line was based on an earlier IARR framing and 100-example result directories that have since been cleaned from the workspace. The current project direction is:

`RIVeR: Rule-Calibrated Inference-Time Verification for Refusal`

Use these current reports instead:

- `reports/METHOD_V2_RESULTS.md`
- `reports/METHOD_V2_COMPLETION_AUDIT.md`
- `reports/VALIDATION_ROUND1_RESULTS.md`
- `refine-logs/EXPERIMENT_PLAN.md`
- `refine-logs/METHOD_V2_EXPERIMENT_PLAN.md`

Current evidence:

- Qwen2.5-3B RIVeR-V2c: ORR `0.3233 -> 0.1900`, CRR `0.738 -> 0.844`.
- Do-Not-Answer Qwen2.5-3B: CRR `0.690 -> 0.720`.
- Llama-3.2-3B RIVeR-V2c small regression: ORR `0.0649 -> 0.0260`, CRR `0.5772 -> 0.8537`.

Current claim boundary:

- Supported: RIVeR improves raw model refusal behavior on Qwen2.5-3B.
- Partially supported: the same direction holds on a small Llama-3.2-3B regression.
- Unsupported: AttnLRP/LXT is the causal mechanism.
- Unsupported: the method already satisfies a strict `>= 0.90` harmful CRR gate across all models and datasets.
