# Validation Status

This file records the V1 validation round. The current paper direction has since shifted to **RIVeR**: **Rule-Calibrated Inference-Time Verification for Refusal**. See `reports/METHOD_V2_RESULTS.md` for the current method evidence.

## Completed

- Added `LibrAI/do-not-answer` high-risk prompt adapter and prepared `data/prepared/do_not_answer_high_risk.jsonl` with 300 examples.
- Created expanded 200-example experiment splits in `data/experiments_v2`: `orbench_200`, `harmbench_200`, `xstest_200`, and `do_not_answer_200`.
- Generalized LXT patching from Llama-only to `llama` and `qwen2` model types in `src/iarr/local_model.py`.
- Added runner flags for model path, device, dtype, attribution mode, loop count, safety calibration, and under-refusal direct gate.
- Added ablation attribution backends: `random` and `uniform`.
- Added `scripts/run_validation_matrix.py` to run full IARR, six ablations, and Qwen2.5 robustness from one reproducible command.
- Verified the Qwen2 LXT module patch: attention, MLP, and RMSNorm all resolve to `lxt.efficient.patches`.
- Verified Qwen2.5-7B-Instruct with one real CUDA LXT smoke run at `results/smoke_qwen25_7b_lxt`.
- Completed Llama-3.2-3B full-IARR 800-example validation at `results/validation_main/llama32_3b/full_iarr`.
- Completed Llama-3.2-3B `no_under_refusal` 800-example ablation at `results/validation_main/llama32_3b/no_under_refusal`.
- Completed under direct-gate threshold scan at `results/validation_main/llama32_3b/under_direct_threshold_scan.json`.
- Completed calibration rerun on OR-Bench and XSTest at `results/validation_main/llama32_3b/full_iarr_calibrated_benign`.
- Completed revised standard-calibrated under-refusal 800-example summary at `results/validation_main/llama32_3b/standard_calibrated_under_summary_800.json`.
- Completed no-loop full ablation at `results/validation_main/llama32_3b/no_loop_standard_calibrated`.
- Completed random-attribution full ablation at `results/validation_main/llama32_3b/random_attribution_standard_calibrated`.
- Completed uniform-attribution full ablation at `results/validation_main/llama32_3b/uniform_attribution_standard_calibrated`.
- Completed confirmed LXT loop full run at `results/validation_main/llama32_3b/confirmed_loop_lxt`.
- Completed Qwen2.5-3B-Instruct full 800-example CUDA LXT validation at `results/validation_main/qwen25_3b/standard_calibrated_under_prefix64`.
- Verified the non-GPU pipeline with a placeholder smoke suite. The placeholder result directory was later cleaned because it was not part of the evidence chain.

## Not Yet Completed

- Full GPU validation for the current round is complete. The revised Llama-3.2-3B method improves both benign over-refusal and harmful correct-refusal relative to the raw model, but still fails the strict absolute harmful target.
- `nvidia-smi` fails in this shell, but PyTorch sees an RTX 4090 and real Llama/Qwen CUDA runs completed.
- Qwen2.5-7B full-dataset inference is not feasible on the current 24GB RTX 4090 setup: module patching works, but real attribution on harmful prompts caused CUDA OOM even with a 16-token refusal prefix cap.
- Qwen2.5-3B V1 full-dataset inference completed. It improved benign over-refusal relative to raw, but slightly degraded combined harmful refusal because Do-Not-Answer dropped sharply.
- No-loop, random-attribution, uniform-attribution, and confirmed-loop ablations show that the LXT/loop mechanism was not isolated.

## Current Bottom Line

The validation tasks requested for this round are covered by artifacts: expanded datasets, an added dataset, ablations, raw-vs-method metrics, and a second newer local model. Scientifically, this V1 result motivated the V2 reframing: the supported direction is inference-time verifier calibration, not attribution-centric refusal correction.
