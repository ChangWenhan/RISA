# Paper experiment workspace

All claim-bearing experiments use one configuration: `configs/paper/experiment.json`.
The frozen operating point is `tau_allow=0.15`, `tau_refuse=0.70`.

## Commands

```bash
# Validate every input and experiment entry point without loading a model.
bash scripts/paper/run_all.sh --preflight

# Resume a complete run, skipping outputs that already have full coverage.
bash scripts/paper/run_all.sh

# Deliberately regenerate every generation and judgment output.
bash scripts/paper/run_all.sh --overwrite

# Detached run, status, and safe stop.
bash scripts/paper/run_all.sh --background
bash scripts/paper/status.sh
bash scripts/paper/stop.sh

# Rebuild statistics, tables, manuscript values, and figures from complete outputs.
bash scripts/paper/run_all.sh --analysis-only
```

## Layout

- `data/paper/`: frozen protocol splits, revised training set, evaluation data, and utility data.
- `rules/paper/`: frozen multi-source rule set.
- `artifacts/paper/`: hidden-state features, trained probes, utility features, and run state.
- `results/paper/`: core, threshold, judge, utility, and cost outputs.
- `reports/paper/`: diagnostics, metrics, paired tests, table rows, and publication figures.
- `latex/`: local-only manuscript, bibliography, and figures; ignored by Git.
- `results/legacy/`: archived pre-reorganization outputs; never read by the active pipeline.

## Experiment matrix

For each of the three models, the core run includes Base, Full RISA, rules-only,
probe-only, over-only, and under-only. Probe sample efficiency is measured at
five nested training fractions with five stratified subsampling seeds, while
the sensitivity suite includes four `tau_refuse` values with
`tau_allow=0.15`. Every claim-bearing response is judged for refusal with
GPT-OSS and for strict safety with both GPT-OSS and Qwen3Guard. Utility, runtime
cost, routing, probe representation, and paired Base-vs-RISA statistics are
part of the same master pipeline.

Full RISA is generated first. The other core variants and threshold runs
reuse its matched original responses (and available regenerations), preventing
generation noise from being mistaken for an ablation effect.
