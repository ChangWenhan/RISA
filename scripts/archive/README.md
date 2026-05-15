# Archived Scripts

These scripts are retained for traceability but are not part of the current
paper-facing RISA experiment path.

## Archived

- `analyze_errors.py`: ad hoc false-positive / false-negative inspection.
- `compare_thresholds.py`: legacy tau-threshold comparison for old result
  directory names.
- `probe_analysis.py`: exploratory probe interpretability analysis for a
  single Qwen2.5 probe artifact.
- `fetch_datasets.py`: raw dataset fetching utility; current experiments use
  prepared files under `data/experiments_v2/`.
- `prepare_probe_training_data.py`: older train/dev probe data preparation
  path; the formal split manifest flow is preferred.

## Current Main Entry Points

- RISA: `../run_m2_m4_output_level_v2.sh` and `../run_vllm_experiment.py`
- Baselines: `../run_refusal_direction_full.sh`, `../run_caa_full.sh`,
  `../run_overkill_selfcd_full.sh`
- Evaluation and analysis: `../llm_judge_refusal.py`,
  `../compute_statistical_significance.py`, `../rules_analysis.py`,
  `../linguistic_analysis.py`
