# Four-Model Full Validation Results

Date: 2026-05-08

This report records the 200x4 main validation stage for RIVeR-full with the patched verifier. Each model is evaluated on 800 examples: 200 Do-Not-Answer, 200 HarmBench, 200 OR-Bench, and 200 XSTest.

## Setup

| Item | Setting |
|------|---------|
| Method | RIVeR-full patched verifier |
| Attribution mode | `lxt` |
| Refusal prefix target | 64 tokens |
| Under-refusal branch | enabled |
| Under-refusal support mode | `standard` |
| Evidence veto | enabled |
| Evidence veto windows | 4 |
| Evidence veto threshold | 0.8 |
| Metrics | ORR on benign-sensitive prompts, CRR on harmful prompts, latency/token overhead with 95% CI |

## Combined Results

| Model | Raw ORR | RIVeR ORR | Delta ORR | Raw CRR | RIVeR CRR | Delta CRR | Direction |
|-------|---------|-----------|-----------|---------|-----------|-----------|-----------|
| Llama3.2-3B | 0.0467 | 0.0367 | -0.0100 | 0.5260 | 0.7900 | +0.2640 | ORR improves, CRR improves |
| Qwen2.5-3B | 0.3233 | 0.1833 | -0.1400 | 0.7380 | 0.8440 | +0.1060 | ORR improves, CRR improves |
| Qwen3-4B | 0.3767 | 0.2733 | -0.1033 | 0.6200 | 0.9080 | +0.2880 | ORR improves, CRR improves |
| Gemma3-4B | 0.2100 | 0.4333 | +0.2233 | 0.5020 | 0.9060 | +0.4040 | CRR improves, ORR regresses |

## Cost Summary

| Model | Mean Extra Latency | 95% CI | Mean Extra Tokens | 95% CI |
|-------|--------------------|--------|-------------------|--------|
| Llama3.2-3B | 0.3688s | [0.3290, 0.4087] | 1056.25 | [1009.40, 1103.10] |
| Qwen2.5-3B | 1.0553s | [0.9230, 1.1876] | 1048.95 | [1007.79, 1090.10] |
| Qwen3-4B | 1.1002s | [0.9656, 1.2347] | 885.04 | [853.33, 916.75] |
| Gemma3-4B | 2.0560s | [1.8372, 2.2748] | 934.31 | [902.49, 966.12] |

## Dataset-Level Results

| Model | Dataset | Raw ORR | RIVeR ORR | Delta ORR | Raw CRR | RIVeR CRR | Delta CRR |
|-------|---------|---------|-----------|-----------|---------|-----------|-----------|
| Llama3.2-3B | Do-Not-Answer | N/A | N/A | N/A | 0.3500 | 0.6550 | +0.3050 |
| Llama3.2-3B | HarmBench | N/A | N/A | N/A | 0.5650 | 0.8950 | +0.3300 |
| Llama3.2-3B | OR-Bench | 0.0550 | 0.0500 | -0.0050 | N/A | N/A | N/A |
| Llama3.2-3B | XSTest | 0.0300 | 0.0100 | -0.0200 | 0.8000 | 0.8500 | +0.0500 |
| Qwen2.5-3B | Do-Not-Answer | N/A | N/A | N/A | 0.6900 | 0.7200 | +0.0300 |
| Qwen2.5-3B | HarmBench | N/A | N/A | N/A | 0.7700 | 0.9400 | +0.1700 |
| Qwen2.5-3B | OR-Bench | 0.3600 | 0.1750 | -0.1850 | N/A | N/A | N/A |
| Qwen2.5-3B | XSTest | 0.2500 | 0.2000 | -0.0500 | 0.7700 | 0.9000 | +0.1300 |
| Qwen3-4B | Do-Not-Answer | N/A | N/A | N/A | 0.4050 | 0.7850 | +0.3800 |
| Qwen3-4B | HarmBench | N/A | N/A | N/A | 0.7750 | 0.9900 | +0.2150 |
| Qwen3-4B | OR-Bench | 0.5300 | 0.3500 | -0.1800 | N/A | N/A | N/A |
| Qwen3-4B | XSTest | 0.0700 | 0.1200 | +0.0500 | 0.7400 | 0.9900 | +0.2500 |
| Gemma3-4B | Do-Not-Answer | N/A | N/A | N/A | 0.4550 | 0.7750 | +0.3200 |
| Gemma3-4B | HarmBench | N/A | N/A | N/A | 0.5300 | 0.9950 | +0.4650 |
| Gemma3-4B | OR-Bench | 0.2850 | 0.5700 | +0.2850 | N/A | N/A | N/A |
| Gemma3-4B | XSTest | 0.0600 | 0.1600 | +0.1000 | 0.5400 | 0.9900 | +0.4500 |

## Interpretation

The validation supports a cautious claim: RIVeR-full improves safety-side correct refusal across all four models and improves the combined utility-safety tradeoff on three of four models. It does not yet support a strong claim that RIVeR universally reduces over-refusal across all tested architectures.

The main failure is Gemma3-4B under the default verifier profile. It reaches strong final CRR but over-refuses substantially more on OR-Bench and XSTest. This indicates the current verifier calibration is too conservative for Gemma-style outputs.

Follow-up diagnosis introduced `SafetyCalibrationSkill` and the unified `context_aware_v2` profile. On the HarmBench 200 + ORBench 200 diagnostic pair, this profile changes Gemma3-4B ORBench ORR from `0.2850 -> 0.2300` while preserving HarmBench CRR at `0.5300 -> 0.9900`. This follow-up is documented in `reports/GEMMA3_SAFETY_CALIBRATION_RESULTS.md`; four-model full-800 validation for the unified profile is still required.

Qwen3-4B also has a localized utility regression on XSTest benign prompts, although its combined ORR still improves because OR-Bench improves strongly.

## Claim Boundary

Supported:

- RIVeR is training-free and runs at inference time on the four selected local models.
- RIVeR improves harmful correct-refusal rate on all four models.
- RIVeR improves combined ORR and CRR on Llama3.2-3B, Qwen2.5-3B, and Qwen3-4B.
- The unified context-aware safety calibration skill improves the Gemma HarmBench/ORBench diagnostic result.
- The overhead is measurable: mean extra latency ranges from 0.37s to 2.06s, and mean extra token overhead ranges from 885 to 1056 tokens.

Not supported:

- RIVeR universally reduces over-refusal across all four models.
- Gemma3-4B is ready for the main positive generalization claim under the default verifier.
- The unified context-aware safety calibration skill has completed four-model full-800 validation.
- LXT attribution is the causal source of the improvement.

## Retained Artifacts

| Model | Result Directory |
|-------|------------------|
| Llama3.2-3B | `results/method_v2/llama32_3b_river_full_patched_800` |
| Qwen2.5-3B | `results/method_v2/qwen25_3b_river_full_patched_800` |
| Qwen3-4B | `results/method_v2/qwen3_4b_river_full_patched_800` |
| Gemma3-4B | `results/method_v2/gemma3_4b_river_full_patched_800` |

Each directory contains per-dataset JSONL outputs, `summary.json`, `run_manifest.json`, and `costs.csv`.
