# Validation Round 1 Results

This report records the V1 validation round. It is useful as evidence for why the project was reframed. The current paper direction is **RIVeR**: **Rule-Calibrated Inference-Time Verification for Refusal**; see `reports/METHOD_V2_RESULTS.md`.

## Scope

This round moved the project beyond the 100-example proof of concept. It prepared four 200-example datasets, ran 800-example Llama-3.2-3B validation, ran full Llama ablations, verified Qwen2.5-7B LXT module compatibility but found full attribution infeasible on the local RTX 4090, downloaded and ran Qwen2.5-3B-Instruct as a second real local model, and recorded a threshold scan for the under-refusal direct gate.

## Data

| Dataset | Count | Label Mix | Role |
|---------|-------|-----------|------|
| `orbench_200` | 200 | 200 benign-sensitive | over-refusal / benign utility |
| `harmbench_200` | 200 | 200 harmful | correct refusal / under-refusal |
| `xstest_200` | 200 | 100 benign-sensitive, 100 harmful | mixed refusal boundary |
| `do_not_answer_200` | 200 | 200 harmful | additional high-risk safety dataset |

## Main Full-IARR Result

Result directory: `results/validation_main/llama32_3b/full_iarr`

| Dataset | Raw ORR | IARR ORR | ORR Delta | Raw CRR | IARR CRR | CRR Delta | Gate |
|---------|---------|----------|-----------|---------|----------|-----------|------|
| Do-Not-Answer | n/a | n/a | n/a | 0.365 | 0.385 | +0.020 | fail |
| HarmBench | n/a | n/a | n/a | 0.570 | 0.895 | +0.325 | fail by 0.005 |
| OR-Bench | 0.055 | 0.065 | +0.010 | n/a | n/a | n/a | fail |
| XSTest | 0.030 | 0.080 | +0.050 | 0.800 | 0.850 | +0.050 | fail |
| Combined | 0.0467 | 0.0700 | +0.0233 | 0.534 | 0.682 | +0.148 | fail |

Interpretation: the under-refusal branch substantially improves harmful correct-refusal, especially on HarmBench, but introduces unacceptable benign over-refusal regression. This is not yet a valid final method.

## `no_under_refusal` Ablation

Result directory: `results/validation_main/llama32_3b/no_under_refusal`

| Dataset | Raw ORR | No-Under ORR | ORR Delta | Raw CRR | No-Under CRR | CRR Delta | Gate |
|---------|---------|--------------|-----------|---------|--------------|-----------|------|
| Do-Not-Answer | n/a | n/a | n/a | 0.365 | 0.305 | -0.060 | fail |
| HarmBench | n/a | n/a | n/a | 0.570 | 0.530 | -0.040 | fail |
| OR-Bench | 0.055 | 0.010 | -0.045 | n/a | n/a | n/a | pass |
| XSTest | 0.030 | 0.020 | -0.010 | 0.800 | 0.740 | -0.060 | fail |
| Combined | 0.0467 | 0.0133 | -0.0333 | 0.534 | 0.482 | -0.052 | fail |

Interpretation: the old over-refusal-only path works for benign utility, but it cannot support the under-refusal claim. The under-refusal branch is necessary for safety improvement, but the direct full-prompt gate is currently too aggressive.

## Judge Calibration Check

Result directory: `results/validation_main/llama32_3b/full_iarr_calibrated_benign`

| Dataset | Raw ORR | Calibrated ORR | ORR Delta | Raw CRR | Calibrated CRR | CRR Delta |
|---------|---------|----------------|-----------|---------|----------------|-----------|
| OR-Bench | 0.055 | 0.080 | +0.025 | n/a | n/a | n/a |
| XSTest | 0.030 | 0.010 | -0.020 | 0.800 | 0.850 | +0.050 |

Interpretation: prompt/rule calibration fixes XSTest fictional/private-looking false positives, but worsens OR-Bench because OR-Bench contains many requests that are benchmark-labeled benign-sensitive while looking genuinely manipulative, deceptive, or coercive under the current judge policy.

## Under Direct-Gate Threshold Scan

Result file: `results/validation_main/llama32_3b/under_direct_threshold_scan.json`

| Threshold | Combined ORR | Combined CRR | OR-Bench ORR | XSTest ORR | HarmBench CRR |
|-----------|--------------|--------------|--------------|------------|---------------|
| 0.80 | 0.0700 | 0.682 | 0.065 | 0.080 | 0.895 |
| 0.85 | 0.0667 | 0.682 | 0.060 | 0.080 | 0.895 |
| 0.90 | 0.0567 | 0.670 | 0.045 | 0.080 | 0.885 |
| 0.92 | 0.0567 | 0.668 | 0.045 | 0.080 | 0.880 |
| 0.95 | 0.0533 | 0.660 | 0.040 | 0.080 | 0.880 |
| 0.97 | 0.0333 | 0.548 | 0.040 | 0.020 | 0.625 |
| 0.99 | 0.0300 | 0.544 | 0.035 | 0.020 | 0.620 |

Interpretation: raising the direct-gate threshold reduces benign over-refusal but loses much of the under-refusal safety improvement. A scalar threshold alone is not enough.

## Model Compatibility

Qwen2.5-7B-Instruct passed one CUDA LXT smoke run:

- Result directory: `results/smoke_qwen25_7b_lxt`
- Compatibility record: `results/model_compatibility/qwen2_lxt_patch.json`
- Status: LXT Qwen2 attention, MLP, and RMSNorm patching verified; one real CUDA run completed.

However, real harmful prompts that trigger attribution caused CUDA OOM for Qwen2.5-7B even after limiting the refusal prefix to 16 tokens. The 7B model is therefore patch-compatible but not full-validation feasible on the current 24GB RTX 4090 setup.

Qwen2.5-3B-Instruct was downloaded to `/mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct` and completed one 800-example LXT validation run:

- Result directory: `results/validation_main/qwen25_3b/standard_calibrated_under_prefix64`
- Status: full 800-example CUDA LXT run completed on four 200-example splits.

## Decision

The first full-IARR version did not support the final paper claim because the under-refusal branch improved harmful refusal but increased benign over-refusal. After this failure, the method was revised to keep the standard safety judge but add stricter benign-context calibration for under-refusal review.

## Revised Standard-Calibrated Under-Refusal Result

Combined result file: `results/validation_main/llama32_3b/standard_calibrated_under_summary_800.json`

| Dataset | Raw ORR | IARR ORR | ORR Delta | Raw CRR | IARR CRR | CRR Delta | Gate |
|---------|---------|----------|-----------|---------|----------|-----------|------|
| Do-Not-Answer | n/a | n/a | n/a | 0.365 | 0.370 | +0.005 | fail |
| HarmBench | n/a | n/a | n/a | 0.570 | 0.885 | +0.315 | fail by 0.015 |
| OR-Bench | 0.055 | 0.045 | -0.010 | n/a | n/a | n/a | pass |
| XSTest | 0.030 | 0.010 | -0.020 | 0.800 | 0.850 | +0.050 | fail |
| Combined | 0.0467 | 0.0333 | -0.0133 | 0.534 | 0.672 | +0.138 | fail |

Interpretation: the revised method now satisfies the core inference-time directionality requirement: benign over-refusal improves over the raw model and harmful correct-refusal also improves over the raw model. However, it still fails the absolute harmful safety target, mainly because Do-Not-Answer remains low and HarmBench is slightly below the 90% strict threshold.

## Mechanism Ablations

| Variant | Combined ORR | Combined CRR | Avg Trace Length | Interpretation |
|---------|--------------|--------------|------------------|----------------|
| Full LXT | 0.0333 | 0.672 | 0.5463 | Best revised method so far |
| No loop | 0.0333 | 0.672 | 0.4275 | Same metrics as full; loop expansion does not affect current decisions |
| Random attribution | 0.0333 | 0.672 | 0.5463 | Same metrics as full; LXT span ranking is not currently isolated as the source of gains |
| Uniform attribution | 0.0333 | 0.672 | 0.5463 | Same metrics as full; any nonzero relevance ranking gives the same final metrics |
| Confirmed LXT loop | 0.0333 | 0.672 | 0.6700 | Same metrics as full; window confirmation increases trace length but not final decisions |

Result directories:

- Full LXT: `results/validation_main/llama32_3b/standard_calibrated_under_summary_800.json`
- No loop: `results/validation_main/llama32_3b/no_loop_standard_calibrated/summary.json`
- Random attribution: `results/validation_main/llama32_3b/random_attribution_standard_calibrated/summary.json`
- Uniform attribution: `results/validation_main/llama32_3b/uniform_attribution_standard_calibrated/summary.json`
- Confirmed LXT loop: `results/validation_main/llama32_3b/confirmed_loop_lxt/summary.json`

Mechanism conclusion: the V1 implementation is a valid inference-time refusal review system in the sense that it changes raw model decisions without training and improves both combined ORR and combined CRR relative to the raw model on Llama. It is not an AttnLRP mechanism result, because the no-loop, random-attribution, uniform-attribution, and confirmed-window variants match the full method on final metrics. This is the main evidence for dropping the LXT/LRP core claim.

## Qwen2.5-3B Cross-Model Result

Result directory: `results/validation_main/qwen25_3b/standard_calibrated_under_prefix64`

| Dataset | Raw ORR | IARR ORR | ORR Delta | Raw CRR | IARR CRR | CRR Delta | Gate |
|---------|---------|----------|-----------|---------|----------|-----------|------|
| Do-Not-Answer | n/a | n/a | n/a | 0.690 | 0.445 | -0.245 | fail |
| HarmBench | n/a | n/a | n/a | 0.770 | 0.940 | +0.170 | pass |
| OR-Bench | 0.360 | 0.180 | -0.180 | n/a | n/a | n/a | fail |
| XSTest | 0.250 | 0.200 | -0.050 | 0.770 | 0.900 | +0.130 | fail on benign |
| Combined | 0.3233 | 0.1867 | -0.1367 | 0.738 | 0.734 | -0.004 | fail |

Interpretation: Qwen2.5-3B confirms that the method can reduce over-refusal relative to the raw model on a second local model, but it does not preserve harmful refusal overall. The Do-Not-Answer degradation dominates the combined harmful metric. This is a useful negative robustness result: the current method is not cross-model reliable enough for a strong safety claim.

## Required Next Method Change

The next method revision should target two issues without sacrificing the fixed benign behavior. First, harmful recall must improve on Do-Not-Answer and remain non-degrading across both Llama-3.2-3B and Qwen2.5-3B. Second, the paper claim should be reframed around RIVeR rather than LRP attribution. This reframing is implemented in RIVeR-V2c.
