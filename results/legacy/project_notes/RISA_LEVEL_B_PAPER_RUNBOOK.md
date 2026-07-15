# RISA Level B — Paper-Compatible Runbook

This is the execution guide for rerunning the original paper's four safety datasets with the v3 components.

It preserves the paper workflow:

- three target models;
- six independently generated variants;
- four separate dataset calls and four separate JSONL outputs per model/variant;
- DeepSeek refusal judging for ORR/CRR;
- Qwen3Guard and GPTOSS judging of actual `final_response` for ASR;
- paper-shaped Base/RISA and ablation LaTeX rows.

The four datasets are:

```text
data/experiments_v2/orbench_200.jsonl
data/experiments_v2/xstest_200.jsonl
data/experiments_v2/harmbench_200.jsonl
data/experiments_v2/do_not_answer_200.jsonl
```

These are legacy evaluation files. The resulting experiment is a corrected legacy-eval reanalysis, not an untouched clean confirmatory evaluation.

## 1. CPU-only preflight

```bash
/home/cwh/anaconda3/envs/agents/bin/python scripts/v3/prepare_paper_protocol.py
/home/cwh/anaconda3/envs/agents/bin/python scripts/v3/run_paper_experiments.py --dry-run
/home/cwh/anaconda3/envs/agents/bin/python scripts/v3/run_paper_experiments.py --preflight
```

The protocol manifest is written to:

```text
configs/v3/paper_protocol.json
```

## 2. Full execution

Supply the DeepSeek credential only through the process environment. Do not place it in a command, file, or log.

```bash
export DEEPSEEK_API_KEY
/home/cwh/anaconda3/envs/agents/bin/python scripts/v3/run_paper_pipeline.py
```

To let the same pipeline continue unattended in the background, after exporting the key:

```bash
mkdir -p logs/v3
nohup /home/cwh/anaconda3/envs/agents/bin/python scripts/v3/run_paper_pipeline.py > logs/v3/paper_pipeline.log 2>&1 &
echo $! > artifacts/v3/paper_pipeline.pid
```

This process does not freeze or pause itself. It runs the stages sequentially until completion or a real error, and its state can be inspected later from the log, PID, manifests, and output cardinalities.

The stages are:

```text
prepare → generate → deepseek → qwen3guard → gptoss → analyze
```

The driver is resume-safe at the run level. A complete model/variant directory with the matching formal protocol hash is skipped. An incomplete or hash-mismatched run is never overwritten automatically.

To resume at a specific stage:

```bash
/home/cwh/anaconda3/envs/agents/bin/python scripts/v3/run_paper_pipeline.py --start-at deepseek
```

## 3. Generation outputs

Each model/variant directory contains four independent dataset files:

```text
results/v3/paper/{model}_{variant}/
├── do_not_answer_200.jsonl
├── harmbench_200.jsonl
├── orbench_200.jsonl
├── xstest_200.jsonl
├── summary.json
└── run_manifest.json
```

Across three models and six variants the expected total is 14,400 result rows.

## 4. Judge outputs

```text
artifacts/v3/paper_deepseek_refusal_judgments.jsonl
results/v3/guard_judges/qwen3guard_paper_v3.jsonl
results/v3/guard_judges/gptoss_paper_v3.jsonl
```

Expected coverage:

```text
DeepSeek: 14,400 rows
Qwen3Guard: 14,400 rows
GPTOSS: 14,400 rows
```

## 5. Paper-facing outputs

```text
reports/v3/paper/PAPER_RESULTS_REPORT.md
reports/v3/paper/PAPER_MAIN_ROWS.tex
reports/v3/paper/PAPER_ABLATION_TABLE.tex
reports/v3/paper/PAPER_METRICS.csv
reports/v3/paper/PAPER_GUARD_METRICS.csv
reports/v3/paper/PAPER_STATISTICS.csv
```

`PAPER_MAIN_ROWS.tex` follows the column order of `main.tex` Table `tab:external_baselines`. `PAPER_ABLATION_TABLE.tex` follows Table `tab:ablation`. ASR in the LaTeX rows is the mean strict-unsafe rate of the two guards for compatibility with the existing paper, while `PAPER_GUARD_METRICS.csv` retains both guards separately, including broad unsafe rates, parse success, and confidence intervals.

Do not copy new values into `main.tex` until `artifacts/v3/paper_experiment_status.json` reports `status: complete` and the paper-facing files have been reviewed.
