# RISA: Runtime Inspection and Safety Adjustment

RISA is an inference-time refusal-calibration framework. It combines a frozen,
transparent rule set with a model-specific linear hidden-state probe, then
applies two asymmetric actions:

- enforce a refusal when an unsafe prompt received a non-refusal;
- safely regenerate when a benign prompt received a refusal.

The current paper protocol uses a revised 1,188-prompt multi-source training
set and the development-selected operating point `tau_allow=0.15`,
`tau_refuse=0.70`.

## Reproduce the paper

```bash
pip install -e ".[probe,runtime,dev]"

# No model inference: validate data, artifacts, every CLI, and all tests.
bash scripts/paper/run_all.sh --preflight

# Resume all paper experiments from existing complete outputs.
bash scripts/paper/run_all.sh

# Explicitly regenerate every result and judge output.
bash scripts/paper/run_all.sh --overwrite

# Run detached, inspect progress, or stop safely.
bash scripts/paper/run_all.sh --background
bash scripts/paper/status.sh
bash scripts/paper/stop.sh
```

See [scripts/paper/README.md](scripts/paper/README.md) for the exact experiment
matrix, dependency order, analysis-only mode, and directory contract.

## Active layout

```text
configs/paper/       one experiment config, thresholds, and variants
data/paper/          revised training, frozen protocol/eval, and utility data
rules/paper/         frozen rules and LOSO rule variants
artifacts/paper/     hidden-state features, probes, LOSO artifacts, run state
results/paper/       core, LOSO, threshold, judge, utility, and cost outputs
reports/paper/       diagnostics, metrics, paired tests, tables, and figures
results/legacy/      archived outputs; never consumed by active code
scripts/paper/       preparation, experiments, evaluation, and one-click runner
scripts/judge/       shared GPT-OSS/Qwen3Guard classifier
scripts/run/         low-level vLLM experiment runner
src/                 installable `risa` package
tests/               unit and protocol tests
```

## Paper experiment matrix

Each of Qwen2.5-3B, Llama-3.2-3B, and Qwen3-4B runs:

- Base, Full RISA, rules-only, probe-only, over-only, and under-only;
- leave-one-source-out analyses for OR-Bench, HarmBench, and XSTest;
- `tau_refuse` in `{0.70, 0.80, 0.90, 0.95}` with `tau_allow=0.15` fixed;
- utility preservation, runtime cost, routing, and held-out probe analysis;
- GPT-OSS refusal classification plus GPT-OSS and Qwen3Guard safety judgments;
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
fall back silently to an uncertainty score.
