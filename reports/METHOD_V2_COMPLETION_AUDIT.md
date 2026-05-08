# Method V2 Completion Audit

Date: 2026-05-06

## Objective Restatement

Improve the current RIVeR inference-time refusal verification method, set the improvement target, assess whether vLLM should be used for local inference, run experiments after the method change, record the results, and remove files that are clearly unnecessary.

## Checklist

| Requirement | Evidence | Status |
|-------------|----------|--------|
| Set improvement target | `refine-logs/METHOD_V2_EXPERIMENT_PLAN.md` defines RIVeR-V2 repair target: fix Qwen Do-Not-Answer degradation and preserve ORR improvement | PASS |
| Implement method change | `src/iarr/review.py`, `src/iarr/config.py`, `src/iarr/local_model.py`, `src/iarr/safety_calibration.py`, `src/iarr/cli.py`, `scripts/run_experiment_suite.py`, and `scripts/run_review.py` contain V2 evidence-veto flags and the packaged safety calibration skill | PASS |
| Evaluate vLLM option | `reports/METHOD_V2_RESULTS.md` and `refine-logs/METHOD_V2_EXPERIMENT_PLAN.md` document that vLLM is not installed and cannot replace the optional differentiable attribution path | PASS |
| Run Qwen full experiment | `results/method_v2/qwen25_3b_lxt_veto_v2c_800/summary.json` exists and reports 800 examples | PASS |
| Run Llama regression experiment | `results/method_v2/llama32_3b_lxt_veto_v2c_50x4/summary.json` exists and reports 200 examples | PASS |
| Compare against raw model | Qwen RIVeR-V2c summary reports ORR `0.3233 -> 0.1900` and CRR `0.738 -> 0.844`; Llama regression reports ORR `0.0649 -> 0.0260` and CRR `0.5772 -> 0.8537` | PASS |
| Record results | `reports/METHOD_V2_RESULTS.md` and `refine-logs/EXPERIMENT_TRACKER.md` include retained RIVeR-V2c result directories and metrics | PASS |
| Clean unnecessary files | Removed historical smoke runs, failed V1 validation artifacts, V2b intermediate artifacts, old validation scripts, old validation reports, old 100-example splits, and Python `__pycache__` directories | PASS |

## Integrity Notes

The method improvement is real for Qwen2.5-3B relative to V1 and raw baseline. V1 had combined CRR `0.734`, below raw `0.738`; RIVeR-V2c reaches `0.844`. RIVeR-V2c also keeps the ORR improvement, with final ORR `0.1900` versus raw `0.3233`.

The result should not be overstated. The strongest gain comes from safety verifier calibration, not from a demonstrated LXT mechanism. The report explicitly marks the LXT causal-mechanism claim as unsupported.

Post-audit update: the expanded verifier rules have been encapsulated as `SafetyCalibrationSkill` in `src/iarr/safety_calibration.py`. Gemma 3-specific follow-up diagnosis uses the `gemma_lenient` profile and is tracked in `reports/GEMMA3_SAFETY_CALIBRATION_RESULTS.md`.

After repository cleanup, the retained experiment artifacts are:

- `results/method_v2/qwen25_3b_lxt_veto_v2c_800`
- `results/method_v2/llama32_3b_lxt_veto_v2c_50x4`

## Verdict

The requested method-improvement-and-experiment task is complete. The next research task should be verifier ablation and full Llama RIVeR-V2c validation. LXT evidence-localization diagnostics are optional future work, not required for the current RIVeR-centered paper claim.
