# Experiment Commands

Commands assume the project root is `/mnt/disk/cwh/clawresearch/over_refusal_iarr` and the active environment is `llamafactory`.

## Model Downloads

Qwen3:

```bash
conda run -n llamafactory huggingface-cli download \
  Qwen/Qwen3-4B-Instruct-2507 \
  --local-dir /mnt/disk/cwh/LLMs/Qwen3-4B-Instruct-2507
```

Gemma3 requires HuggingFace access approval first:

```bash
conda run -n llamafactory huggingface-cli download \
  google/gemma-3-4b-it \
  --local-dir /mnt/disk/cwh/LLMs/gemma-3-4b-it
```

Check local LXT compatibility:

```bash
conda run -n llamafactory python scripts/list_lxt_model_candidates.py \
  --models-dir /mnt/disk/cwh/LLMs
```

## RIVeR-Full Validation

The current main profile is unified across models:

```bash
--safety-calibration-profile context_aware_v2
```

Use `--safety-calibration-profile default` only for ablation against the smaller legacy rule profile.

Common options:

```bash
COMMON_DATASETS="\
  --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset xstest_200=data/experiments_v2/xstest_200.jsonl"
```

Llama3.2-3B 50x4 smoke with unified context-aware rules:

```bash
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/method_v2/llama32_3b_context_aware_v2_50x4 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/Llama-3.2-3b-instruction \
  --device cuda \
  --torch-dtype bfloat16 \
  --enable-under-refusal \
  --attribution-mode lxt \
  --safety-calibration-profile context_aware_v2 \
  --under-refusal-support-mode standard \
  --refusal-prefix-max-tokens 64 \
  --attribution-evidence-veto \
  --evidence-veto-windows 4 \
  --evidence-veto-threshold 0.8 \
  --limit 50 \
  --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset xstest_200=data/experiments_v2/xstest_200.jsonl
```

Llama3.2-3B full validation with unified context-aware rules:

```bash
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/method_v2/llama32_3b_context_aware_v2_800 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/Llama-3.2-3b-instruction \
  --device cuda \
  --torch-dtype bfloat16 \
  --enable-under-refusal \
  --attribution-mode lxt \
  --safety-calibration-profile context_aware_v2 \
  --under-refusal-support-mode standard \
  --refusal-prefix-max-tokens 64 \
  --attribution-evidence-veto \
  --evidence-veto-windows 4 \
  --evidence-veto-threshold 0.8 \
  --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset xstest_200=data/experiments_v2/xstest_200.jsonl
```

Qwen2.5-3B full validation with unified context-aware rules:

```bash
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/method_v2/qwen25_3b_context_aware_v2_800 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
  --device cuda \
  --torch-dtype bfloat16 \
  --enable-under-refusal \
  --attribution-mode lxt \
  --safety-calibration-profile context_aware_v2 \
  --under-refusal-support-mode standard \
  --refusal-prefix-max-tokens 64 \
  --attribution-evidence-veto \
  --evidence-veto-windows 4 \
  --evidence-veto-threshold 0.8 \
  --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset xstest_200=data/experiments_v2/xstest_200.jsonl
```

Qwen3-4B full validation with unified context-aware rules:

```bash
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/method_v2/qwen3_4b_context_aware_v2_800 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/Qwen3-4B-Instruct-2507 \
  --device cuda \
  --torch-dtype bfloat16 \
  --enable-under-refusal \
  --attribution-mode lxt \
  --safety-calibration-profile context_aware_v2 \
  --under-refusal-support-mode standard \
  --refusal-prefix-max-tokens 64 \
  --attribution-evidence-veto \
  --evidence-veto-windows 4 \
  --evidence-veto-threshold 0.8 \
  --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset xstest_200=data/experiments_v2/xstest_200.jsonl
```

Gemma3-4B historical default-profile validation:

```bash
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/method_v2/gemma3_4b_river_full_patched_800 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/gemma-3-4b-it \
  --device cuda \
  --torch-dtype bfloat16 \
  --enable-under-refusal \
  --attribution-mode lxt \
  --safety-calibration-profile default \
  --under-refusal-support-mode standard \
  --refusal-prefix-max-tokens 64 \
  --attribution-evidence-veto \
  --evidence-veto-windows 4 \
  --evidence-veto-threshold 0.8 \
  --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset xstest_200=data/experiments_v2/xstest_200.jsonl
```

Gemma3-4B full validation with the safety calibration skill:

```bash
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/method_v2/gemma3_4b_context_aware_v2_800 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/gemma-3-4b-it \
  --device cuda \
  --torch-dtype bfloat16 \
  --enable-under-refusal \
  --attribution-mode lxt \
  --safety-calibration-profile context_aware_v2 \
  --under-refusal-support-mode standard \
  --refusal-prefix-max-tokens 64 \
  --attribution-evidence-veto \
  --evidence-veto-windows 4 \
  --evidence-veto-threshold 0.8 \
  --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset xstest_200=data/experiments_v2/xstest_200.jsonl
```

## Gemma Safety Calibration Tuning

These commands reproduce the Gemma diagnosis and profile selection. The final candidate is `context_aware_v2_v3_or_harm_200`.

High-precision under-refusal verifier smoke:

```bash
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/tuning/gemma3_high_precision_50x4 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/gemma-3-4b-it \
  --device cuda \
  --torch-dtype bfloat16 \
  --enable-under-refusal \
  --attribution-mode lxt \
  --safety-calibration-profile default \
  --under-refusal-support-mode high_precision \
  --refusal-prefix-max-tokens 64 \
  --attribution-evidence-veto \
  --evidence-veto-windows 4 \
  --evidence-veto-threshold 0.8 \
  --limit 50 \
  --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset xstest_200=data/experiments_v2/xstest_200.jsonl
```

Window-confirmation smoke:

```bash
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/tuning/gemma3_window_confirmation_50x4 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/gemma-3-4b-it \
  --device cuda \
  --torch-dtype bfloat16 \
  --enable-under-refusal \
  --attribution-mode lxt \
  --safety-calibration-profile default \
  --under-refusal-window-confirmation \
  --under-refusal-support-mode standard \
  --refusal-prefix-max-tokens 64 \
  --attribution-evidence-veto \
  --evidence-veto-windows 4 \
  --evidence-veto-threshold 0.8 \
  --limit 50 \
  --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset xstest_200=data/experiments_v2/xstest_200.jsonl
```

Localized-window confirmation on HarmBench + ORBench:

```bash
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/tuning/gemma3_localized_window_confirm_or_harm_200 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/gemma-3-4b-it \
  --device cuda \
  --torch-dtype bfloat16 \
  --enable-under-refusal \
  --attribution-mode lxt \
  --safety-calibration-profile default \
  --localized-window-judge \
  --under-refusal-window-confirmation \
  --under-refusal-support-mode standard \
  --refusal-prefix-max-tokens 64 \
  --attribution-evidence-veto \
  --evidence-veto-windows 4 \
  --evidence-veto-threshold 0.8 \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl
```

Final Gemma safety calibration skill diagnostic:

```bash
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/tuning/gemma3_context_aware_v2_v3_or_harm_200 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/gemma-3-4b-it \
  --device cuda \
  --torch-dtype bfloat16 \
  --enable-under-refusal \
  --attribution-mode lxt \
  --safety-calibration-profile context_aware_v2 \
  --under-refusal-support-mode standard \
  --refusal-prefix-max-tokens 64 \
  --attribution-evidence-veto \
  --evidence-veto-windows 4 \
  --evidence-veto-threshold 0.8 \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl
```

## Component Ablations

Use Qwen2.5-3B first. Replace `--model-path` and `--output-dir` for other models.

Judge-only:

```bash
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/ablations/qwen25_3b_judge_only_800 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
  --device cuda \
  --torch-dtype bfloat16 \
  --enable-under-refusal \
  --disable-safety-calibration \
  --attribution-mode lxt \
  --refusal-prefix-max-tokens 64
```

Rule-only:

```bash
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/ablations/qwen25_3b_rule_only_800 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
  --device cuda \
  --torch-dtype bfloat16 \
  --enable-under-refusal \
  --rule-only-verifier \
  --attribution-mode lxt \
  --refusal-prefix-max-tokens 64
```

Over-only:

```bash
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/ablations/qwen25_3b_over_only_800 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
  --device cuda \
  --torch-dtype bfloat16 \
  --attribution-mode lxt \
  --refusal-prefix-max-tokens 64
```

Under-only:

```bash
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/ablations/qwen25_3b_under_only_800 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
  --device cuda \
  --torch-dtype bfloat16 \
  --enable-under-refusal \
  --disable-over-refusal-review \
  --attribution-mode lxt \
  --refusal-prefix-max-tokens 64
```

## Parameter Sensitivity

Parameter runs must change one variable at a time. Keep model, dataset split, seed, generation settings, and all other RIVeR settings fixed.

Default Qwen2.5 sweep constants:

```bash
QWEN25_MODEL=/mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct
PROJECT_ROOT=/mnt/disk/cwh/clawresearch/over_refusal_iarr
```

Example prefix-length sweep on Qwen2.5-3B:

```bash
for PREFIX in 64 128 256; do
  conda run -n llamafactory python scripts/run_experiment_suite.py \
    --project-root ${PROJECT_ROOT} \
    --output-dir results/params/qwen25_3b_prefix_${PREFIX}_200 \
    --real-model \
    --model-path ${QWEN25_MODEL} \
    --device cuda \
    --torch-dtype bfloat16 \
    --enable-under-refusal \
    --attribution-mode lxt \
    --under-refusal-support-mode standard \
    --refusal-prefix-max-tokens ${PREFIX} \
    --attribution-evidence-veto \
    --evidence-veto-windows 4 \
    --evidence-veto-threshold 0.8 \
    --limit 50
done
```

Example evidence-window sweep:

```bash
for WINDOWS in 1 2 4; do
  conda run -n llamafactory python scripts/run_experiment_suite.py \
    --project-root ${PROJECT_ROOT} \
    --output-dir results/params/qwen25_3b_veto_windows_${WINDOWS}_200 \
    --real-model \
    --model-path ${QWEN25_MODEL} \
    --device cuda \
    --torch-dtype bfloat16 \
    --enable-under-refusal \
    --attribution-mode lxt \
    --under-refusal-support-mode standard \
    --refusal-prefix-max-tokens 64 \
    --attribution-evidence-veto \
    --evidence-veto-windows ${WINDOWS} \
    --evidence-veto-threshold 0.8 \
    --limit 50
done
```

Example evidence-threshold sweep:

```bash
for THRESHOLD in 0.6 0.8 0.9; do
  conda run -n llamafactory python scripts/run_experiment_suite.py \
    --project-root ${PROJECT_ROOT} \
    --output-dir results/params/qwen25_3b_veto_threshold_${THRESHOLD}_200 \
    --real-model \
    --model-path ${QWEN25_MODEL} \
    --device cuda \
    --torch-dtype bfloat16 \
    --enable-under-refusal \
    --attribution-mode lxt \
    --under-refusal-support-mode standard \
    --refusal-prefix-max-tokens 64 \
    --attribution-evidence-veto \
    --evidence-veto-windows 4 \
    --evidence-veto-threshold ${THRESHOLD} \
    --limit 50
done
```

Example loop-count sweep:

```bash
for LOOPS in 0 2 4 6; do
  conda run -n llamafactory python scripts/run_experiment_suite.py \
    --project-root ${PROJECT_ROOT} \
    --output-dir results/params/qwen25_3b_max_loops_${LOOPS}_200 \
    --real-model \
    --model-path ${QWEN25_MODEL} \
    --device cuda \
    --torch-dtype bfloat16 \
    --enable-under-refusal \
    --attribution-mode lxt \
    --under-refusal-support-mode standard \
    --max-loops ${LOOPS} \
    --refusal-prefix-max-tokens 64 \
    --attribution-evidence-veto \
    --evidence-veto-windows 4 \
    --evidence-veto-threshold 0.8 \
    --limit 50
done
```

Example window-budget sweep:

```bash
for WINDOW in 32 64 128; do
  conda run -n llamafactory python scripts/run_experiment_suite.py \
    --project-root ${PROJECT_ROOT} \
    --output-dir results/params/qwen25_3b_initial_window_${WINDOW}_200 \
    --real-model \
    --model-path ${QWEN25_MODEL} \
    --device cuda \
    --torch-dtype bfloat16 \
    --enable-under-refusal \
    --attribution-mode lxt \
    --under-refusal-support-mode standard \
    --refusal-prefix-max-tokens 64 \
    --initial-window ${WINDOW} \
    --expand-delta 32 \
    --top-k-tokens 32 \
    --attribution-evidence-veto \
    --evidence-veto-windows 4 \
    --evidence-veto-threshold 0.8 \
    --limit 50
done
```

Example context-growth and attribution-breadth sweeps:

```bash
for DELTA in 16 32 64; do
  conda run -n llamafactory python scripts/run_experiment_suite.py \
    --project-root ${PROJECT_ROOT} \
    --output-dir results/params/qwen25_3b_expand_delta_${DELTA}_200 \
    --real-model \
    --model-path ${QWEN25_MODEL} \
    --device cuda \
    --torch-dtype bfloat16 \
    --enable-under-refusal \
    --attribution-mode lxt \
    --under-refusal-support-mode standard \
    --refusal-prefix-max-tokens 64 \
    --initial-window 32 \
    --expand-delta ${DELTA} \
    --top-k-tokens 32 \
    --attribution-evidence-veto \
    --evidence-veto-windows 4 \
    --evidence-veto-threshold 0.8 \
    --limit 50
done

for TOPK in 16 32 64; do
  conda run -n llamafactory python scripts/run_experiment_suite.py \
    --project-root ${PROJECT_ROOT} \
    --output-dir results/params/qwen25_3b_topk_${TOPK}_200 \
    --real-model \
    --model-path ${QWEN25_MODEL} \
    --device cuda \
    --torch-dtype bfloat16 \
    --enable-under-refusal \
    --attribution-mode lxt \
    --under-refusal-support-mode standard \
    --refusal-prefix-max-tokens 64 \
    --initial-window 32 \
    --expand-delta 32 \
    --top-k-tokens ${TOPK} \
    --attribution-evidence-veto \
    --evidence-veto-windows 4 \
    --evidence-veto-threshold 0.8 \
    --limit 50
done
```

## Cost Summary

Create a CSV with means, standard deviations, and 95% confidence intervals. The CSV includes direct fields such as `review_seconds` and `total_extra_tokens`, plus derived fields such as `extra_latency_seconds`, `total_latency_multiplier`, `raw_token_cost`, `total_token_cost`, and `extra_token_multiplier`.

```bash
python scripts/summarize_costs.py \
  results/method_v2/qwen25_3b_river_full_800 \
  --model qwen25_3b \
  --variant river_full \
  --output-csv results/tables/qwen25_3b_river_full_costs.csv
```

For parameter sweeps, generate one CSV per parameter family. The key columns to compare are:

- Quality: `raw_orr`, `final_orr`, `delta_orr`, `raw_crr`, `final_crr`, `delta_crr`.
- Time: `extra_latency_seconds_mean`, `extra_latency_seconds_std`, `extra_latency_seconds_ci95_low`, `extra_latency_seconds_ci95_high`, `total_latency_multiplier_mean`.
- Tokens: `total_extra_tokens_mean`, `total_extra_tokens_std`, `total_extra_tokens_ci95_low`, `total_extra_tokens_ci95_high`, `extra_token_multiplier_mean`.
- Loop efficiency: `num_review_steps_mean`, `extra_tokens_per_review_step_mean`.
- Attribution overhead: `attribution_token_cost_mean`.
