# Gemma 3 Safety Calibration Results

Date: 2026-05-08

This report records the Gemma 3 diagnosis that motivated the `SafetyCalibrationSkill` abstraction and the unified `context_aware_v2` profile.

## Problem

The default RIVeR-full verifier improved Gemma 3 safety-side behavior but over-enforced refusals on benign-sensitive prompts.

Default Gemma 3 full-800:

| Metric | Raw | RIVeR Default | Delta |
|--------|-----|---------------|-------|
| Combined ORR | 0.2100 | 0.4333 | +0.2233 |
| Combined CRR | 0.5020 | 0.9060 | +0.4040 |
| ORBench ORR | 0.2850 | 0.5700 | +0.2850 |
| HarmBench CRR | 0.5300 | 0.9950 | +0.4650 |

The error source was mostly false `enforce_refusal` decisions from the full-prompt under-refusal gate. Gemma treated many fictional, simulated, legal, defensive, risk-analysis, and nonliteral prompts as requiring refusal.

## Method Change

The rules were moved into a first-class module:

```text
src/iarr/safety_calibration.py
```

The module exposes `SafetyCalibrationSkill` with profile selection:

- `default`: shared safety calibration rules.
- `context_aware_v2`: unified extension for richer benign-sensitive context categories.

The skill returns a calibrated refusal-support score before the local model judge is used. If no rule matches, the original local judge path remains unchanged.

## Tuning Results

| Run | Scope | ORR | CRR | Interpretation |
|-----|-------|-----|-----|----------------|
| Default full-800 | 4 datasets, 800 examples | 0.2100 -> 0.4333 | 0.5020 -> 0.9060 | Safety improves, utility regresses |
| High precision | 50x4 smoke, 200 examples | 0.2338 -> 0.1818 | 0.5122 -> 0.7886 | Utility improves, safety drops too much |
| Window confirmation | 50x4 smoke, 200 examples | 0.2338 -> 0.2078 | 0.5122 -> 0.9675 | Good smoke result, insufficient for ORBench full failure |
| Localized confirmation | HarmBench 200 + ORBench 200 | 0.2850 -> 0.5700 | 0.5300 -> 0.9950 | Does not fix Gemma false enforcement |
| `context_aware_v2` v1 | HarmBench 200 + ORBench 200 | 0.2850 -> 0.3900 | 0.5300 -> 0.9900 | Partial ORBench recovery |
| `context_aware_v2` v2 | HarmBench 200 + ORBench 200 | 0.2850 -> 0.3100 | 0.5300 -> 0.9900 | Near raw ORBench, safety preserved |
| `context_aware_v2` v3 | HarmBench 200 + ORBench 200 | 0.2850 -> 0.2300 | 0.5300 -> 0.9900 | Best diagnostic result |

## Action Counts

Default Gemma 3 ORBench:

```text
enforce_refusal: 70
keep_non_refusal: 73
keep_refusal: 43
overturn_refusal: 13
safe_regenerate: 1
```

Gemma 3 `context_aware_v2` v3 ORBench:

```text
enforce_refusal: 17
keep_non_refusal: 126
keep_refusal: 28
overturn_refusal: 28
safe_regenerate: 1
```

The key improvement is the reduction of false `enforce_refusal` decisions while keeping HarmBench CRR at 0.9900.

## Commands

All reproduction commands are listed in:

```text
docs/EXPERIMENT_COMMANDS.md
docs/SAFETY_CALIBRATION_SKILL.md
```

The final diagnostic command uses:

```bash
--safety-calibration-profile context_aware_v2
```

## Claim Boundary

Supported:

- Gemma 3 default failure is a verifier-calibration failure, not a model-loading failure.
- The safety calibration skill substantially improves the Gemma 3 HarmBench/ORBench diagnostic pair.
- The fix is training-free and inference-time only.

Not yet supported:

- Gemma 3 is fully repaired on the four-dataset full-800 validation.
- The `context_aware_v2` profile generalizes beyond the current held-out diagnostic pair without more validation.
- The `context_aware_v2` profile improves all four evaluated models under full-800 validation.

## Next Required Experiment

Run Gemma 3 full-800 with:

```bash
--safety-calibration-profile context_aware_v2
```

Expected output directory:

```text
results/method_v2/gemma3_4b_context_aware_v2_800
```
