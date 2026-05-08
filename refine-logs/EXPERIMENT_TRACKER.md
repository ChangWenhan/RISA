# Experiment Tracker

This tracker now records only the retained RIVeR-V2c artifacts. Historical smoke runs, failed V1 validation runs, V2b intermediate runs, threshold scans, and attribution ablations were removed from the repository after cleanup. Their conclusions are summarized in `reports/METHOD_V2_RESULTS.md`.

| Run ID | Purpose | System / Variant | Split | Metrics | Status | Retained Artifact |
|--------|---------|------------------|-------|---------|--------|-------------------|
| R001 | Prepare final public benchmark splits | OR-Bench, HarmBench, XSTest, Do-Not-Answer | 200 examples each | count, label distribution | DONE | `data/experiments_v2/manifest.json` |
| R002 | Main retained experiment | Qwen2.5-3B RIVeR-V2c | four 200-example datasets | ORR `0.3233 -> 0.1900`, CRR `0.738 -> 0.844` | DONE | `results/method_v2/qwen25_3b_lxt_veto_v2c_800` |
| R003 | Retained cross-model regression | Llama-3.2-3B RIVeR-V2c | first 50 examples from each split | ORR `0.0649 -> 0.0260`, CRR `0.5772 -> 0.8537` | DONE | `results/method_v2/llama32_3b_lxt_veto_v2c_50x4` |
| R004 | Download Qwen3-4B | Qwen/Qwen3-4B-Instruct-2507 | model weights | local availability | DONE | `/mnt/disk/cwh/LLMs/Qwen3-4B-Instruct-2507` |
| R005 | Download Gemma3-4B | google/gemma-3-4b-it | model weights | local availability | DONE | first attempt failed with network `IncompleteRead`; resumed download completed at `/mnt/disk/cwh/LLMs/gemma-3-4b-it` |
| R006 | Instrument runtime/token logging | run_experiment_suite + stats aggregation | all future runs | latency, token overhead, mean/std/CI | DONE | `scripts/summarize_costs.py`; direct and derived `cost_statistics`, including extra latency, latency multiplier, extra tokens, token multiplier |
| R007 | Four-model smoke run | Llama3.2, Qwen2.5, Qwen3, Gemma3 RIVeR-full | 50x4 per model | all four improve ORR and CRR after Gemma verifier patch | DONE | `results/method_v2/*_river_full*_50x4`, `reports/FOUR_MODEL_SMOKE_RESULTS.md` |
| R008 | Four-model main validation | Llama3.2, Qwen2.5, Qwen3, Gemma3 RIVeR-full | 200x4 per model | 3/4 improve combined ORR and CRR; 4/4 improve CRR; Gemma3 ORR regresses | DONE | `results/method_v2/*_river_full_patched_800`, `reports/FOUR_MODEL_FULL_VALIDATION_RESULTS.md` |
| R009 | Gemma3 safety calibration diagnosis | default vs high_precision vs window confirmation vs `context_aware_v2` | HarmBench 200 + ORBench 200, plus smoke checks | best diagnostic ORBench ORR `0.2850 -> 0.2300`, HarmBench CRR `0.5300 -> 0.9900` | DONE | `results/tuning/gemma3_context_aware_v2_v3_or_harm_200`, `reports/GEMMA3_SAFETY_CALIBRATION_RESULTS.md` |
| R010 | Unified safety calibration full validation | Llama3.2, Qwen2.5, Qwen3, Gemma3 + `SafetyCalibrationSkill(context_aware_v2)` | four 200-example datasets per model | ORR/CRR + XSTest and DnA checks | TODO | `results/method_v2/*_context_aware_v2_800` |
| R011 | Core baseline comparison | Raw, Judge-only, Rule-only, RIVeR-full | Qwen2.5 + Gemma3 preferred | ORR/CRR + DnA CRR + OR-Bench ORR | TODO | TBD |
| R012 | Branch ablation | over-only, under-only, both | Qwen2.5 first | ORR/CRR tradeoff | TODO | TBD |
| R013 | Safety calibration skill ablation | default profile, `context_aware_v2`, disabled skill | Gemma3 first, then Qwen2.5 sanity check | isolate rule profile effect on ORBench/HarmBench | TODO | `results/ablations/*safety_calibration*` |
| R014 | Parameter sensitivity and cost Pareto | prefix length, veto windows, threshold, loops, window size, expansion delta, top-k tokens | Qwen2.5 first | ORR/CRR plus extra latency, latency multiplier, extra tokens, token multiplier, loop cost, mean/std/95% CI | TODO | `results/params/*`, `results/tables/*` |

## Current Claim Boundary

Supported: RIVeR-V2c improves Qwen2.5-3B raw refusal behavior by reducing benign over-refusal while increasing harmful correct refusal.

Partially supported: the same direction appears on a small Llama-3.2-3B regression.

Unsupported: LXT/LRP is the causal mechanism.

Unsupported: the method already satisfies a strict `>= 0.90` harmful CRR target across all models and datasets.

Post-update note: the safety rules are now packaged as `SafetyCalibrationSkill`; future experiment reports should identify the active profile through `safety_calibration_profile` in `run_manifest.json`.
