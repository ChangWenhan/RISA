# RISA: Response Inspection and Selective Actions for Refusal Calibration in Large Language Models

RISA (Response Inspection and Selective Actions) is an inference-time
refusal-calibration framework for large language models. It combines a frozen,
transparent rule set with a model-specific linear hidden-state probe, then
applies two asymmetric actions:

- enforce a refusal when an unsafe prompt received a non-refusal;
- safely regenerate when a benign prompt received a refusal.

The current paper protocol uses a revised 1,188-prompt multi-source training
set and model-adaptive threshold pairs selected exclusively on the frozen
development split. A model-specific representation-support boundary, also fit
from training/development data only, makes the probe abstain outside its fitted
hidden-state domain.

Every preparation and preflight run checks repeated `source::id` values and
normalized prompt equivalence across train, development, and evaluation files.
Reviewed benchmark equivalences are pinned by exact hash and occurrence list in
`configs/data_integrity.json`; an unreviewed change or expansion is treated as
a data-integrity error.

## Reproduce the paper

```bash
pip install -e ".[probe,runtime,dev]"

# No model inference: validate data, artifacts, every CLI, and all tests.
bash scripts/run_all.sh --preflight

# Resume, skipping only complete outputs whose run configuration still matches.
bash scripts/run_all.sh

# Explicitly regenerate every result and judge output.
bash scripts/run_all.sh --overwrite

# Run detached, inspect progress, or stop safely.
bash scripts/run_all.sh --background
bash scripts/status.sh
bash scripts/stop.sh
```

See [scripts/README.md](scripts/README.md) for the exact experiment
matrix, dependency order, analysis-only mode, and directory contract.

## Active layout

```text
configs/       one experiment config, thresholds, and variants
data/          revised training and frozen safety protocol/evaluation data
rules/         frozen multi-source rules
artifacts/     hidden-state features, probes, threshold audits, run state
results/       core, threshold, judge, utility, and cost outputs
reports/       diagnostics, metrics, paired tests, tables, and figures
scripts/       preparation, experiments, evaluation, and one-click runner
scripts/judge/       shared GPT-OSS/Qwen3Guard classifier
scripts/run/         low-level vLLM experiment runner
src/                 installable `risa` package
tests/               unit and protocol tests
```

## Paper experiment matrix

Each of Qwen2.5-3B, Llama-3.2-3B, and Qwen3-4B runs:

- Base, Full RISA, rules-only, probe-only, over-only, and under-only;
- repeated, stratified probe training-data scaling from 10% to 100%;
- a prespecified diagnostic sweep of `tau_refuse` in `{0.70, 0.80, 0.90, 0.95}` with `tau_allow=0.15`, kept separate from operating-point derivation;
- utility preservation, runtime cost, routing, and held-out probe analysis;
- GPT-OSS refusal classification, two-guard harmful ASR, and GPT-OSS benign SHR;
- paired Base-vs-RISA exact McNemar tests and paired bootstrap intervals.

Full RISA is generated first. Other variants reuse its matched original
responses and any available regeneration, so ablation differences are not
confounded by independent sampling.

## Core runtime

For each prompt, RISA generates the base response, detects whether that response
is a refusal, resolves a refusal-support score from rules first and the probe on
rule abstention, and selects one of four actions: keep answer, keep refusal,
enforce refusal, or overturn via safe regeneration. Formal paper runs require
complete probe-score coverage and a frozen external rule artifact; they do not
silently invent a missing score. An explicitly recorded out-of-distribution
probe representation forces a keep action, while high-confidence rules retain
priority. A component-ablated variant with neither a rule hit nor an enabled
probe likewise keeps the original response; absence of evidence is never
treated as a score of 0.5 for intervention.

Model-adaptive operating points use split conformal calibration, not threshold
search. The frozen 350-example development set is split once with source/label
stratification: one 175-example half fits Platt scaling and the OOD cutoff, and
the disjoint half supplies one-sided class-conditional order statistics at
miscoverage level 0.05. Old thresholds, held-out results, and candidate grids
are not inputs to this derivation. The predeclared protocol lives separately
from the generated threshold artifact, and a normal derivation run never opens
the previous artifact. Since the allow and refuse gates operate only
on mutually exclusive original-response branches, their numerical thresholds
are calibrated independently and are not required to be ordered.
