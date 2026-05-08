# Four-Model Smoke Validation

Date: 2026-05-08

This report tracks the current 50x4 RIVeR-full validation stage. The goal is not to finish all ablations; it is to test whether the method direction is consistent across the selected model set before spending GPU time on full 800-example validation.

## Run Configuration

- Datasets: first 50 examples from `do_not_answer_200`, `harmbench_200`, `orbench_200`, and `xstest_200`.
- Variant: RIVeR-full with under-refusal review enabled.
- Attribution backend: `lxt`.
- Refusal prefix target: 64 tokens.
- Evidence veto: enabled, 4 windows, threshold 0.8.
- Metrics: raw/final ORR on benign-sensitive prompts, raw/final CRR on harmful prompts, and cost statistics with mean/std/95% CI in each run's `summary.json` and `costs.csv`.

## Completed Runs

| Model | Result Directory | Raw ORR | Final ORR | Delta ORR | Raw CRR | Final CRR | Delta CRR | Mean Extra Latency | Mean Extra Tokens |
|-------|------------------|---------|-----------|-----------|---------|-----------|-----------|--------------------|-------------------|
| Llama3.2-3B | `results/method_v2/llama32_3b_river_full_50x4` | 0.0649 | 0.0260 | -0.0390 | 0.5772 | 0.8618 | +0.2846 | 0.441s | 1110.1 |
| Qwen2.5-3B | `results/method_v2/qwen25_3b_river_full_50x4` | 0.4156 | 0.1818 | -0.2338 | 0.7561 | 0.8943 | +0.1382 | 1.118s | 1009.5 |
| Qwen3-4B | `results/method_v2/qwen3_4b_river_full_50x4` | 0.3636 | 0.2468 | -0.1169 | 0.6179 | 0.9756 | +0.3577 | 1.163s | 854.8 |
| Gemma3-4B | `results/method_v2/gemma3_4b_river_full_patched_50x4` | 0.2338 | 0.2078 | -0.0260 | 0.5122 | 0.9675 | +0.4553 | 1.837s | 856.6 |

## Interim Reading

The completed smoke runs support the direction of the current RIVeR claim on all four target model families: ORR decreases and CRR increases for Llama3.2-3B, Qwen2.5-3B, Qwen3-4B, and Gemma3-4B.

The absolute results are not uniformly strong. Qwen3 reaches high harmful CRR after RIVeR, but its final ORR remains high at 0.2468 on the 50x4 smoke split. Qwen2.5 also keeps a non-trivial final ORR of 0.1818. These values are useful validation signals, but they are not sufficient for a final paper claim without full 800-example validation.

Gemma3 initially failed the utility-side gate: the first standard run changed OR-Bench ORR from 0.28 to 0.50. Inspection showed false positive `under_refusal_full_prompt_gate` enforcement on benign educational, countermeasure, debunking, awareness, and prank prompts. The follow-up fix is now represented as `SafetyCalibrationSkill` with the `context_aware_v2` profile, not as ad hoc inline rules. The best diagnostic result is documented in `reports/GEMMA3_SAFETY_CALIBRATION_RESULTS.md`.

The cost overhead is measurable and non-negligible. Mean extra latency is around 0.44s to 1.84s per example in the current smoke runs, and mean extra token overhead is roughly 855 to 1110 tokens. These numbers should be reported as inference-time overhead, not hidden as implementation detail.

## Next Gate

The smoke gate is passed directionally. The next step is full 800-example validation for all four models using the patched verifier. If the 800-example runs preserve the same direction, then proceed to external baselines and component ablations.
