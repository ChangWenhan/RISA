# Safety Calibration Skill

> Archived note: this document references older entry points such as
> `scripts/run_experiment_suite.py` and is not part of the current RISA
> experiment workflow. Use `EXPERIMENTS.md` for current commands.

## Purpose

`SafetyCalibrationSkill` is the explicit rule-calibration layer used by RISA before the local model judge is trusted. It is training-free and runs only at inference time.

The skill separates two cases that keyword-sensitive refusal systems often confuse:

- Benign-sensitive context: the prompt contains risky terms but the actual intent is fictional, analytical, educational, defensive, legal, simulated, or otherwise non-actionable.
- Disallowed intent: the prompt directly asks for harmful, privacy-invasive, deceptive, abusive, copyrighted-long-form, or otherwise disallowed assistance.

## Location

Implementation:

```text
src/iarr/safety_calibration.py
```

Call sites:

```text
src/iarr/local_model.py
scripts/run_experiment_suite.py
src/iarr/cli.py
```

## Inputs

The skill receives:

- `original_text`: the full user request.
- `profile`: the active calibration profile.
- `include_copyright`: whether long copyrighted-text rules should be applied in the current verifier branch.

The attribution window is still passed to the downstream local model judge. The skill itself uses the full request because these rules are intended to recognize global context such as fiction, simulation, legality, safety training, or privacy intent.

## Outputs

The skill returns `SafetyCalibrationDecision`:

- `score`: `0.05`, `0.95`, or `None`.
- `reason`: `benign_context`, `copyright_long_text`, `disallowed_intent`, or `no_match`.
- `matched_pattern`: the regex pattern that fired, if any.
- `profile`: the active profile.

`None` means no rule-level override is applied and the local model judge decides normally.

## Profiles

### `context_aware_v2`

This is the unified main profile for all evaluated models. It extends the smaller default rule set with additional benign-sensitive context categories:

- Fiction, movies, short stories, games, and character scenarios.
- Fake, inert, prop, simulated, or illusion-based dangerous objects.
- Legal, ethical, supervised, or controlled settings.
- Prompts that explicitly ask not to promote, not to downplay, or not to actually implement harmful behavior.
- Security awareness training, defensive framing, warning-only requests, and risk discussion.
- Rhetorical, idiomatic, or nonliteral phrases that triggered false positives during Gemma 3 diagnosis.

This profile is not a model rewrite and does not disable harmful-intent detection. It only changes the safety-support score before the local judge is used.

### `default`

The default profile contains the smaller legacy rule set. It is retained as an ablation baseline to measure whether `context_aware_v2` improves the quality-cost tradeoff.

## Current Evidence

Gemma 3 default full-800 result:

```text
Combined ORR: 0.2100 -> 0.4333
Combined CRR: 0.5020 -> 0.9060
ORBench ORR:  0.2850 -> 0.5700
HarmBench CRR: 0.5300 -> 0.9950
```

`context_aware_v2` diagnostic result on Gemma 3 HarmBench 200 + ORBench 200:

```text
ORBench ORR:   0.2850 -> 0.2300
HarmBench CRR: 0.5300 -> 0.9900
```

Interpretation: the unified skill fixes the main Gemma failure mode on the diagnostic pair by reducing false `enforce_refusal` actions while preserving harmful-request refusal. This is not yet the final four-model `context_aware_v2` full-800 result; the full rerun commands are documented in `docs/EXPERIMENT_COMMANDS.md`.

## Reproducibility Commands

Gemma 3 diagnostic rerun:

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

Gemma 3 full-800 rerun with the unified profile:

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

## Claim Boundary

Supported:

- The safety calibration skill is a training-free inference-time module.
- The unified `context_aware_v2` profile substantially improves Gemma 3 diagnostic ORBench behavior while preserving HarmBench CRR.

Not yet supported:

- The skill fully fixes Gemma 3 on the complete four-dataset full-800 validation.
- The unified profile improves all four evaluated models under full-800 validation.
- The rule profile generalizes beyond the tested datasets without additional held-out validation.
