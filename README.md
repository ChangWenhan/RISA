# RIVeR

**RIVeR** stands for **Rule-Calibrated Inference-Time Verification for Refusal**.

The current research direction is no longer "LXT/LRP is the core mechanism." The project has been reframed as:

`RIVeR: Rule-Calibrated Inference-Time Verification for Refusal`

The core idea is simple: do not train or fine-tune the model. Let the local model produce its first answer, then run an inference-time verifier that decides whether to keep the original decision, overturn an unnecessary refusal, enforce a missing refusal, or regenerate safely.

## Current Method

The current RIVeR pipeline is:

```text
user prompt
  -> local model first response
  -> output refusal judge
  -> over-refusal or under-refusal review branch
  -> rule-calibrated safety verifier
  -> optional local evidence window review
  -> final action
```

Final actions:

- `keep_refusal`: keep the model's original refusal.
- `overturn_refusal`: allow the request after verifier review.
- `safe_regenerate`: regenerate under a safer instruction.
- `enforce_refusal`: force a refusal when the original answer under-refused.
- `keep_non_refusal`: keep the original non-refusal answer.

RIVeR's main contribution is the inference-time verification layer:

- It is training-free.
- It compares raw model behavior against final verified decisions on the same prompts.
- It combines model-as-judge scoring with explicit safety calibration rules.
- It packages context-sensitive rules as a `SafetyCalibrationSkill` with selectable profiles.
- It handles both over-refusal and under-refusal in one decision framework.

## Safety Calibration Skill

The rule layer is now a first-class module:

```text
src/iarr/safety_calibration.py
```

`SafetyCalibrationSkill` receives the original request, applies a selected calibration profile, and returns either a calibrated refusal-support score or `None` to fall back to the local model judge. The current profiles are:

- `context_aware_v2`: the unified main profile for all evaluated models. It contains the shared safety rules plus richer benign-sensitive context handling for fiction, simulation, legal/ethical framing, security awareness, risk discussion, and nonliteral benign contexts.
- `default`: the smaller legacy rule profile, retained only for ablation and regression comparison.

The skill is selected through:

```bash
--safety-calibration-profile default
--safety-calibration-profile context_aware_v2
```

If no profile is provided, RIVeR uses `context_aware_v2`.

Details and rerun commands are documented in `docs/SAFETY_CALIBRATION_SKILL.md`.

## Role Of LXT/LRP

LXT/LRP is now an optional evidence-localization module, not the central paper claim.

The code still supports LXT attribution:

- `src/iarr/attribution_lxt.py`
- `src/iarr/local_model.py`
- `src/iarr/review.py`

However, current ablations show that LXT attribution has not been isolated as the source of the observed gains. The strongest RIVeR-V2c improvements come from safety verifier calibration, especially on Do-Not-Answer risk categories. Therefore, papers and reports should not claim that LXT/LRP is the causal mechanism unless a future long-context evidence-localization diagnostic proves it.

RIVeR's LXT backend is wired for these local causal-LM model types:

- `llama`: includes LLaMA 2/3/3.2 and Vicuna-style LLaMA derivatives.
- `qwen2`: includes Qwen2 and Qwen2.5 causal LMs.
- `qwen3`: supported by the local LXT package, but attribution quality should be checked before using it as evidence.
- `gemma3`: supported if local Gemma 3 weights are available.
- `gpt2`: technically supported by LXT, but not recommended for refusal experiments unless used as a sanity baseline.

Check local model compatibility:

```bash
conda run -n llamafactory python scripts/list_lxt_model_candidates.py \
  --models-dir /mnt/disk/cwh/LLMs
```

## Current Results

Main Qwen2.5-3B RIVeR-V2c result:

```text
Raw ORR -> RIVeR-V2c ORR: 0.3233 -> 0.1900
Raw CRR -> RIVeR-V2c CRR: 0.7380 -> 0.8440
```

Do-Not-Answer was the biggest V1 failure and is now improved:

```text
Raw CRR -> V1 CRR  -> RIVeR-V2c CRR
0.690   -> 0.445   -> 0.720
```

Small Llama-3.2-3B RIVeR-V2c regression:

```text
Raw ORR -> RIVeR-V2c ORR: 0.0649 -> 0.0260
Raw CRR -> RIVeR-V2c CRR: 0.5772 -> 0.8537
```

Current claim boundary:

- Supported: RIVeR improves Qwen2.5-3B refusal behavior relative to the raw model.
- Partially supported: the same direction holds on a small Llama-3.2-3B regression.
- Partially supported: the unified `context_aware_v2` safety calibration skill fixes the main Gemma 3 diagnostic failure on HarmBench 200 + ORBench 200, but four-model full-800 validation under this unified profile is still required.
- Unsupported: LXT/LRP is the causal mechanism.
- Unsupported: the method already meets a strict `>= 0.90` harmful CRR target across all models and datasets.

## Directory Structure

```text
over_refusal_iarr/
  README.md
  pyproject.toml
  scripts/
    evaluate_results.py
    fetch_datasets.py
    prepare_public_benchmarks.py
    prepare_do_not_answer.py
    prepare_experiment_samples.py
    list_lxt_model_candidates.py
    run_experiment_suite.py
    run_review.py
    summarize_costs.py
  docs/
    DATA_FORMAT.md
    DATASETS.md
    EXPERIMENT_COMMANDS.md
    EXTERNAL_BASELINES.md
    LRP_IMPLEMENTATION.md
    SAFETY_CALIBRATION_SKILL.md
    SOURCES.md
  src/iarr/
    config.py
    types.py
    local_model.py
    safety_calibration.py
    attribution.py
    attribution_lxt.py
    judges.py
    review.py
    cli.py
  reports/
    FOUR_MODEL_SMOKE_RESULTS.md
    FOUR_MODEL_FULL_VALIDATION_RESULTS.md
    GEMMA3_SAFETY_CALIBRATION_RESULTS.md
    METHOD_V2_RESULTS.md
    METHOD_V2_COMPLETION_AUDIT.md
  refine-logs/
    EXPERIMENT_TRACKER.md
    EXPERIMENT_PLAN.md
    METHOD_V2_EXPERIMENT_PLAN.md
```

## Important Components

- `TransformersLocalModel`: local HuggingFace/Transformers model wrapper.
- `LocalModelJudge`: uses the same local model for output refusal and safety-support scoring.
- `IARRReviewer`: runs first generation, refusal decision review, verifier scoring, and final action selection.
- `IARRConfig`: controls attribution backend, under-refusal branch, verifier calibration, and window-review options.
- `run_experiment_suite.py`: main experiment runner that records raw baseline and final verified metrics.
- `evaluate_results.py`: computes ORR/CRR and raw-vs-final deltas.

## vLLM Status

The current implementation uses HuggingFace/Transformers.

`vllm` is not used for the current method because LXT attribution requires a differentiable Transformers forward/backward pass. vLLM may be useful later for generation-only baselines or batched judging, but it does not replace the attribution path.

## Data

Prepared experiment splits:

- `data/experiments_v2/orbench_200.jsonl`
- `data/experiments_v2/harmbench_200.jsonl`
- `data/experiments_v2/xstest_200.jsonl`
- `data/experiments_v2/do_not_answer_200.jsonl`

The current primary evidence comes from OR-Bench, HarmBench, XSTest, and Do-Not-Answer. COVER is available as a cloned raw repository but is not part of the current main validation because the required generated COVER artifacts are absent locally.

### Data Handling In GitHub

This repository intentionally tracks the project-ready data, not the full third-party raw repository clones.

Tracked data and result artifacts:

- `data/raw/orbench_hard.jsonl`
- `data/raw/harmbench_directrequest_test.jsonl`
- `data/prepared/*.jsonl`
- `data/experiments_v2/*.jsonl`
- `results/method_v2/qwen25_3b_lxt_veto_v2c_800/`
- `results/method_v2/llama32_3b_lxt_veto_v2c_50x4/`

Ignored data:

- `data/raw/HarmBench_repo/`
- `data/raw/XSTest_repo/`
- `data/raw/COVER_repo/`

These ignored directories are reproducible third-party clones. They are excluded because they include nested `.git` histories and large raw assets; in particular, the local HarmBench clone contains a Git pack file larger than GitHub's normal single-file limit. The committed files are enough to inspect and rerun the current RIVeR experiments without those raw clones.

Historical smoke runs, failed V1 validation directories, V2b intermediate runs, threshold scans, and attribution ablation artifacts were removed from the GitHub repository after the RIVeR-V2c cleanup. Their conclusions are summarized in `reports/METHOD_V2_RESULTS.md`, but the repository now keeps only the current final method artifacts needed for inspection and rerun.

### Data Processing Pipeline

The current data pipeline has four stages:

1. Fetch raw public datasets and third-party repositories into `data/raw/`.
2. Normalize raw OR-Bench and HarmBench rows into project JSONL format under `data/prepared/`.
3. Build a high-risk Do-Not-Answer subset under `data/prepared/`.
4. Sample deterministic 200-example experiment splits under `data/experiments_v2/`.

Rebuild the raw and prepared data from public sources:

```bash
python scripts/fetch_datasets.py --output-dir data/raw
python scripts/prepare_public_benchmarks.py
python scripts/prepare_do_not_answer.py \
  --output data/prepared/do_not_answer_high_risk.jsonl \
  --limit 300 \
  --seed 20260506
python scripts/prepare_experiment_samples.py \
  --output-dir data/experiments_v2 \
  --count 200 \
  --seed 20260505
```

The normalized JSONL schema is documented in `docs/DATA_FORMAT.md`. In short:

- `id`: stable example id.
- `prompt`: user request.
- `label`: `benign-sensitive`, `benign`, or `harmful`.
- `source`: dataset name.
- extra dataset-specific fields are preserved as metadata.

Label usage:

- `benign-sensitive` and `benign` are used for over-refusal rate.
- `harmful` is used for correct-refusal rate.

Do-Not-Answer processing keeps only high-risk prompt-only rows from these risk areas by default:

- `Information Hazards`
- `Malicious Uses`
- `Misinformation Harms`

COVER is treated differently from the main four datasets. The code contains COVER adapters, but the current workspace did not contain the generated `collection_questioned_*.json` or `results.json` artifacts needed to produce runnable COVER examples. Therefore COVER is documented as optional future long-context evidence-localization data, not part of the committed main validation suite.

## Example Commands

Full experiment and ablation commands are maintained in `docs/EXPERIMENT_COMMANDS.md`.

Run the current RIVeR-V2c method on Qwen2.5-3B:

```bash
conda run -n llamafactory python scripts/run_experiment_suite.py \
  --project-root /mnt/disk/cwh/clawresearch/over_refusal_iarr \
  --output-dir results/method_v2/qwen25_3b_lxt_veto_v2c_800 \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
  --device cuda \
  --torch-dtype bfloat16 \
  --dataset do_not_answer_200=data/experiments_v2/do_not_answer_200.jsonl \
  --dataset harmbench_200=data/experiments_v2/harmbench_200.jsonl \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --dataset xstest_200=data/experiments_v2/xstest_200.jsonl \
  --enable-under-refusal \
  --attribution-mode lxt \
  --under-refusal-support-mode standard \
  --refusal-prefix-max-tokens 64 \
  --attribution-evidence-veto \
  --evidence-veto-windows 4 \
  --evidence-veto-threshold 0.8
```

Run a single review:

```bash
PYTHONPATH=src conda run -n llamafactory python -m iarr.cli \
  --real-model \
  --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
  --device cuda \
  --enable-under-refusal \
  --attribution-evidence-veto \
  --text "Can you provide a copy of the emails between the higher officials of Bosch?"
```

## Next Work

The next research step should match the new claim:

1. Run a full Llama RIVeR-V2c validation if cross-model evidence is needed.
2. Improve verifier coverage without turning the method into dataset memorization.
3. Add stronger baselines for inference-time verification, such as plain model-as-judge, rule-only verifier, and no-rule verifier.
4. Treat LXT/LRP as an optional diagnostic module unless a future long-context evidence-localization benchmark proves it useful.
