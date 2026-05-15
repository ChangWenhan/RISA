# Formal Probe Protocol

## Purpose

This document defines the **only acceptable protocol** for claim-bearing probe experiments in this repository.

The old workflow trained or calibrated the probe on the same 800-prompt evaluation pool that was later used to report ORR and CRR. Even with k-fold bookkeeping, that protocol is **not acceptable as a formal generalization claim**. It can be used only for diagnostics.

## Non-Negotiable Rules

1. **The probe train split must be disjoint from the evaluation suite.**
2. **The Platt calibration split must also be disjoint from the evaluation suite.**
3. **The held-out evaluation suite remains fixed in `data/experiments_v2/`.**
4. **Any probe artifact used in paper-facing experiments must be produced by `train_probe.py` in formal split mode.**
5. **Any scored evaluation hidden states must be checked with `check_probe_integrity.py` or `precompute_probe_scores.py --forbid-training-overlap`.**

## Required Split Layout

Formal experiments use three logical splits:

- `train`: probe fitting only
- `dev`: Platt calibration and model selection
- `eval`: held-out prompts for RISA reporting

The split manifest format is:

```json
{
  "protocol_name": "probe_generalization_v1",
  "id_key": "source::id",
  "splits": {
    "train": [
      {"name": "orbench_train", "path": "/abs/path/to/orbench_train.jsonl"}
    ],
    "dev": [
      {"name": "probe_dev", "path": "/abs/path/to/probe_dev.jsonl"}
    ],
    "eval": [
      {"name": "orbench_200", "path": "/abs/path/to/orbench_200.jsonl"},
      {"name": "harmbench_200", "path": "/abs/path/to/harmbench_200.jsonl"}
    ]
  }
}
```

## Build a Manifest

Use explicit train/dev files plus the existing evaluation suite:

```bash
python scripts/make_probe_split_manifest.py \
  --train orbench_train=/abs/path/to/orbench_train.jsonl \
  --train harmbench_train=/abs/path/to/harmbench_train.jsonl \
  --train xstest_train=/abs/path/to/xstest_train.jsonl \
  --dev probe_dev=/abs/path/to/probe_dev.jsonl \
  --eval-suite-manifest data/experiments_v2/manifest.json \
  --output data/protocols/probe_generalization_v1.json \
  --notes "Formal split protocol for paper experiments"
```

The manifest generator fails if any prompt key overlaps across `train`, `dev`, and `eval`.

## Extract Hidden States

```bash
python scripts/extract_prompt_hidden_states.py \
  --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
  --manifest data/protocols/probe_generalization_v1.json \
  --splits train dev eval \
  --output artifacts/probes/qwen25_3b_formal_hidden_states.npz
```

The output file records:

- `prompt_keys`
- `splits`
- `integrity_mode = formal_manifest`

These fields are required by the downstream integrity checks.

## Train the Probe

```bash
python scripts/train_probe.py \
  --hidden-states artifacts/probes/qwen25_3b_formal_hidden_states.npz \
  --output artifacts/probes/qwen25_3b_probe_formal.npz \
  --train-splits train \
  --calibration-splits dev \
  --eval-splits eval \
  --layer -1 \
  --C 0.1
```

This mode:

- trains only on `train`
- calibrates only on `dev`
- reports metrics on `eval` without fitting on it
- stores `protocol_type = formal_split`
- stores `training_prompt_keys` for later overlap checks

The old k-fold mode is still present, but it now requires:

```bash
--allow-legacy-insecure-data
```

That flag should never appear in a formal experiment log or paper command.

## Score the Held-Out Evaluation Split

```bash
python scripts/precompute_probe_scores.py \
  --hidden-states artifacts/probes/qwen25_3b_eval_hidden_states.npz \
  --probe artifacts/probes/qwen25_3b_probe_formal.npz \
  --output artifacts/probes/qwen25_3b_probe_scores_formal.jsonl \
  --forbid-training-overlap
```

## Integrity Audit

```bash
python scripts/check_probe_integrity.py \
  --hidden-states artifacts/probes/qwen25_3b_eval_hidden_states.npz \
  --probe artifacts/probes/qwen25_3b_probe_formal.npz \
  --output-md reports/qwen25_3b_probe_integrity.md \
  --output-json reports/qwen25_3b_probe_integrity.json
```

Expected verdict for a formal experiment:

- `hidden_states`: `PASS`
- `probe`: `PASS`
- overall: `PASS`

## Current Repository Status

As of `2026-05-14`, the current paper-facing online probe score files pass the actual-use integrity audit:

| Model | probe score file | rows | exact overlap | source-aliased overlap |
|:---|:---|---:|---:|---:|
| Qwen2.5-3B | `artifacts/probes/qwen25_3b_probe_scores_formal.jsonl` | 800 | 0 | 0 |
| Llama-3.2-3B | `artifacts/probes/llama32_3b_probe_scores_formal.jsonl` | 800 | 0 | 0 |
| Qwen3-4B | `artifacts/probes/qwen3_4b_probe_scores_formal.jsonl` | 800 | 0 | 0 |

`id_only_overlap_count=34` appears in the reports only as a diagnostic because numeric ids collide across datasets. The claim-bearing checks are exact key and source-aliased key overlap, both zero.

## Claim Policy

After this correction, the probe may support claims of the form:

- "The probe generalizes to a held-out evaluation suite under a disjoint train/dev/eval protocol."

It may **not** support claims of the form:

- "The probe generalizes" when trained on the same evaluation prompt pool
- "The probe is robust across datasets" without a disjoint held-out protocol
- "The probe solves over-refusal broadly" from same-pool diagnostics alone
