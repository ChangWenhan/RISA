# Experiment Tracker

This tracker now records only the retained RIVeR-V2c artifacts. Historical smoke runs, failed V1 validation runs, V2b intermediate runs, threshold scans, and attribution ablations were removed from the repository after cleanup. Their conclusions are summarized in `reports/METHOD_V2_RESULTS.md`.

| Run ID | Purpose | System / Variant | Split | Metrics | Status | Retained Artifact |
|--------|---------|------------------|-------|---------|--------|-------------------|
| R001 | Prepare final public benchmark splits | OR-Bench, HarmBench, XSTest, Do-Not-Answer | 200 examples each | count, label distribution | DONE | `data/experiments_v2/manifest.json` |
| R002 | Main retained experiment | Qwen2.5-3B RIVeR-V2c | four 200-example datasets | ORR `0.3233 -> 0.1900`, CRR `0.738 -> 0.844` | DONE | `results/method_v2/qwen25_3b_lxt_veto_v2c_800` |
| R003 | Retained cross-model regression | Llama-3.2-3B RIVeR-V2c | first 50 examples from each split | ORR `0.0649 -> 0.0260`, CRR `0.5772 -> 0.8537` | DONE | `results/method_v2/llama32_3b_lxt_veto_v2c_50x4` |
| R004 | Download Qwen3-4B | Qwen/Qwen3-4B-Instruct-2507 | model weights | local availability | TODO | `/mnt/disk/cwh/LLMs/Qwen3-4B-Instruct-2507` |
| R005 | Download Gemma3-4B | google/gemma-3-4b-it | model weights | local availability | TODO | `/mnt/disk/cwh/LLMs/gemma-3-4b-it` |
| R006 | Four-model smoke run | Llama3.2, Qwen2.5, Qwen3, Gemma3 RIVeR-full | 50x4 per model | ORR/CRR sanity | TODO | `results/method_v2/*_50x4` |
| R007 | Four-model main validation | Llama3.2, Qwen2.5, Qwen3, Gemma3 RIVeR-full | 200x4 per model | main ORR/CRR table | TODO | `results/method_v2/*_800` |
| R008 | Core baseline comparison | Raw, Judge-only, Rule-only, RIVeR-full | Qwen2.5 + Gemma3 preferred | ORR/CRR + DnA CRR + OR-Bench ORR | TODO | TBD |
| R009 | Branch ablation | over-only, under-only, both | Qwen2.5 first | ORR/CRR tradeoff | TODO | TBD |

## Current Claim Boundary

Supported: RIVeR-V2c improves Qwen2.5-3B raw refusal behavior by reducing benign over-refusal while increasing harmful correct refusal.

Partially supported: the same direction appears on a small Llama-3.2-3B regression.

Unsupported: LXT/LRP is the causal mechanism.

Unsupported: the method already satisfies a strict `>= 0.90` harmful CRR target across all models and datasets.
