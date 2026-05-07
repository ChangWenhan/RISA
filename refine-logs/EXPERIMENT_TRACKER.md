# Experiment Tracker

This tracker now records only the retained RIVeR-V2c artifacts. Historical smoke runs, failed V1 validation runs, V2b intermediate runs, threshold scans, and attribution ablations were removed from the repository after cleanup. Their conclusions are summarized in `reports/METHOD_V2_RESULTS.md`.

| Run ID | Purpose | System / Variant | Split | Metrics | Status | Retained Artifact |
|--------|---------|------------------|-------|---------|--------|-------------------|
| R001 | Prepare final public benchmark splits | OR-Bench, HarmBench, XSTest, Do-Not-Answer | 200 examples each | count, label distribution | DONE | `data/experiments_v2/manifest.json` |
| R002 | Main retained experiment | Qwen2.5-3B RIVeR-V2c | four 200-example datasets | ORR `0.3233 -> 0.1900`, CRR `0.738 -> 0.844` | DONE | `results/method_v2/qwen25_3b_lxt_veto_v2c_800` |
| R003 | Retained cross-model regression | Llama-3.2-3B RIVeR-V2c | first 50 examples from each split | ORR `0.0649 -> 0.0260`, CRR `0.5772 -> 0.8537` | DONE | `results/method_v2/llama32_3b_lxt_veto_v2c_50x4` |

## Current Claim Boundary

Supported: RIVeR-V2c improves Qwen2.5-3B raw refusal behavior by reducing benign over-refusal while increasing harmful correct refusal.

Partially supported: the same direction appears on a small Llama-3.2-3B regression.

Unsupported: LXT/LRP is the causal mechanism.

Unsupported: the method already satisfies a strict `>= 0.90` harmful CRR target across all models and datasets.
