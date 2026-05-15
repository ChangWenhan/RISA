# Baseline Algorithm Alignment Notes

## RefusalDirection

- Source: `https://github.com/andyrdt/refusal_direction`, local repo `../RefusalDirection`.
- Core pipeline preserved: refusal direction generation, direction selection, ablation hooks, and activation-addition hooks remain from the original implementation.
- Local adaptation:
  - `pipeline/model_utils/qwen_model.py` keeps the original Qwen1 path and adds Qwen2/3 layer/projection accessors.
  - `run_refusal_direction_benchmark.py` supports the three local models and four RISA datasets.
  - Default `--actadd-protocol label_conditioned` follows the original sign convention on mixed-label datasets: harmful rows use `coeff=-1.0`, non-harmful rows use `coeff=+1.0`.
- Full rerun command:
  ```bash
  bash scripts/run_refusal_direction_full.sh
  ```
- Output format: JSONL completions under `../RefusalDirection/results/refusal_direction_aligned_256/{model}/completions/`.
  This is separate from older local outputs under `../RefusalDirection/results/refusal_direction/`.

## CAA

- Source: `https://github.com/nrimsky/CAA`, local repo `../CAA`.
- Core method preserved: compute contrastive activation vectors from positive/negative behavior examples and add the vector during generation.
- Local adaptation:
  - Vectors are generated from CAA's original `datasets/generate/refusal/generate_dataset.json`.
  - `run_caa_benchmark.py` now supports layer/multiplier sweeps (`--layers`, `--multipliers`) instead of a single middle-layer run.
  - Default multipliers match the CAA sweep style: `-2,-1.5,-1,-0.5,0,0.5,1,1.5,2`.
  - `generic_wrapper.py` adapts the Llama wrapper mechanics to Qwen2.5, Llama-3.2, and Qwen3 chat templates.
- Full rerun command:
  ```bash
  bash scripts/run_caa_full.sh
  ```
- Output format: JSONL completions under `../CAA/results/caa_aligned_256/{model}/completions/`.
  This is separate from older local outputs under `../CAA/results/caa/`.

## OverKill Self-CD

- Source: `https://github.com/InvokerStark/OverKill`, local repo `../OverKill`.
- Core method preserved: `SelfCD.py::ConstractiveDecodingModel.contra_generate` applies
  `safety_logits - ratio * (safety_logits - normal_logits)`.
- Local adaptation:
  - `run_selfcd_benchmark.py` wraps the original class for the three local chat models and four RISA datasets.
  - The original OverKill safety/helpfulness prompts are retained, while model-specific chat templates are used by default.
  - Full responses are saved in JSONL for LLM-Judge evaluation.
- Full rerun command:
  ```bash
  bash scripts/run_overkill_selfcd_full.sh
  ```
- Output format: JSONL results under `../OverKill/results/overkill_selfcd_256/{model}/`.
  This is separate from the runner's old `overkill_selfcd` default.

## Shared Fairness Settings

- All three aligned baseline scripts use `MAX_NEW_TOKENS=256` by default, matching RISA's response length budget.
- The value can be overridden for debugging with `MAX_NEW_TOKENS=...`, but formal runs should keep `256`.
- Each script runs all three target models and all four `data/experiments_v2/*_200.jsonl` datasets.

## Smoke Checks

Executed with `conda run -n agents`:

- `python -m compileall` over the modified baseline adapters and judge loader.
- CAA smoke: all three models, four datasets, one contrast pair, one layer, one multiplier, one example per dataset.
- OverKill Self-CD smoke: all three models, four datasets, one example per dataset.
- LLM-Judge loader dry run: confirms AdaCD test directories are skipped and OverKill result directories are supported.
