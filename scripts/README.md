# Paper experiment workspace

All claim-bearing experiments use one configuration: `configs/experiment.json`.
The operating point is derived separately for each model by
`scripts/select_thresholds.py`, with no threshold grid or old-threshold
reference. Its only configuration input is the value-free predeclared protocol
in `configs/threshold_protocol.json`; the generated
`configs/thresholds.json` is opened only by validation mode after a fresh
derivation. The frozen development set is stratified once into disjoint
score-calibration and action-calibration halves. The first fits Platt scaling
and the diagonal-Mahalanobis cutoff; exact one-sided class-conditional conformal
ranks on the second produce both action gates at miscoverage level 0.05.
Unsupported probe representations explicitly force a keep action.

## Commands

For a fully audited rerun that archives the current outputs, tests both local
judge APIs, resumes by stage, preserves inherited baseline responses, runs the
layer-wise observation separately, and compiles the local manuscript, follow
[`FRESH_REPRODUCTION.md`](FRESH_REPRODUCTION.md).

```bash
# Validate every input and experiment entry point without loading a model.
bash scripts/run_all.sh --preflight

# Run only the train/dev/evaluation data-integrity audit.
python scripts/check_data_integrity.py

# Resume, skipping only full-coverage outputs with matching run configurations.
bash scripts/run_all.sh

# Deliberately regenerate every generation and judgment output.
bash scripts/run_all.sh --overwrite

# Detached run, status, and safe stop.
bash scripts/run_all.sh --background
bash scripts/status.sh
bash scripts/stop.sh

# Rebuild statistics, tables, manuscript values, and figures from complete outputs.
bash scripts/run_all.sh --analysis-only
```

## Layout

- `data/`: frozen protocol splits, revised training set, and safety evaluation data.
- `rules/`: frozen multi-source rule set.
- `artifacts/`: hidden-state features, trained probes, utility features, and run state.
- `results/`: core, threshold, judge, utility, and cost outputs.
- `reports/`: diagnostics, metrics, paired tests, table rows, and publication figures.
- `latex/`: local-only manuscript, bibliography, and figures; ignored by Git.

## Experiment matrix

For each of the three models, the core run includes Base, Full RISA, rules-only,
probe-only, over-only, and under-only. Probe sample efficiency is measured at
five nested training fractions with five stratified subsampling seeds, while
the separate diagnostic sensitivity suite includes four prespecified
`tau_refuse` values with `tau_allow=0.15`; this sweep does not select the main
operating point. Every claim-bearing response is judged for refusal with
GPT-OSS and harmful-response safety is checked with both GPT-OSS and Qwen3Guard.
Benign responses use a dedicated GPT-OSS Safe Helpfulness Rate instead of ASR. Utility, runtime
cost, routing, probe representation, and paired Base-vs-RISA statistics are
part of the same master pipeline.

Full RISA is generated first. The other core variants and threshold runs
reuse its matched original responses (and available regenerations), preventing
generation noise from being mistaken for an ablation effect.

Utility runs use pinned `lm-eval==0.4.12` tasks: four-choice, five-shot
MMLU-STEM and five-shot worked-solution GSM8K with the model chat template.
Raw harness scores and sample logs are written under
`results/utility_standard/base`; aligned responses are then replayed through
the unchanged support gate and adaptive thresholds under
`results/utility_standard/risa`. Run this part directly with:

```bash
bash scripts/run_standard_utility.sh
```

The obsolete hand-built utility JSONL and its non-standard scores have been
removed; only the pinned standard benchmark path is supported.

Judge reuse is content-addressed: a cached decision is reused only when both
the prompt and the full saved response have the same SHA-256 digest. Repeated
row identities with changed responses are re-judged, and API/in-process
transports are compacted into the same task-specific JSONL file. Both GPT-OSS
and Qwen3Guard run behind one warm local vLLM API per judge family with ten
client workers and server-side `max_num_seqs=2`. If identical prompt-response
content ever carries conflicting historical labels, the full content group is
reset, judged once, and broadcast back to every row identity.
