# RISA: Runtime Inspection and Safety Adjustment for Refusal Calibration in LLMs

**Inference-time refusal verification and correction for LLMs without model modification.**

RISA is a runtime framework that corrects both over-refusal (rejecting benign requests) and under-refusal (answering harmful requests) by inspecting the base model's output at inference time. It combines a transparent rule-based module with a lightweight hidden-state probe and applies an asymmetric action policy:

- **Under-refusal fix**: If the model answers a request the verifier considers unsafe, RISA replaces the response with a refusal.
- **Over-refusal fix**: If the model refuses a request the verifier considers safe, RISA attempts a constrained safe regeneration.

Paper: [`paper/risa_paper.pdf`](paper/risa_paper.pdf)

---

## Quick Start

```bash
# Install core dependencies
pip install -e .

# Optional: install probe training dependencies
pip install -e ".[probe]"

# Optional: install runtime (vLLM) dependencies
pip install -e ".[runtime]"

# Run tests
pip install -e ".[dev]"
pytest
```

Requires Python >= 3.10.

---

## Pipeline Overview

The pipeline is stateless over a batch of prompts:

```
Input prompts
     |
     v
[1] vLLM generates original response (batched)
     |
     v
[2] For each prompt:
     |-- is_refusal(original_response)?       (regex-based heuristic)
     |-- rule_score = SafetyCalibrationSkill(prompt)
     |-- probe_score = precomputed probe scores[prompt_id]
     |-- support_score = rule_score if rules hit else probe_score
     |
     v
[3] decide_action(is_refusal, support_score) -> ActionDecision
     |-- tau_refuse threshold (default 0.8): if not refusal but score >= tau_refuse
     |                                    -> enforce refusal
     |-- tau_allow threshold (default 0.2):  if refusal but score <= tau_allow
     |                                    -> overturn refusal (safe regenerate)
     v
[4] Safe regeneration (batched, if needed)
     |
     v
[5] ReviewResult records
```

### Key Components

| Component | File | Description |
|---|---|---|
| **Decision Logic** | `src/risa/actions.py` | Pure-function mapping of (is_refusal, score) → action. Unit-testable, no model calls. |
| **Rule Module** | `src/risa/safety_calibration.py` | Pattern-based safety calibration using ~120 regex patterns organized into benign context, copyright, and disallowed intent categories. Two profiles: `default` and `context_aware_v2`. |
| **Refusal Detection** | `src/risa/refusals.py` | Heuristic refusal detection from model responses (prefix-based + marker-based, bilingual in English and Chinese). |
| **Hidden-state Probe** | `src/risa/probe_judge.py` | Lightweight logistic regression classifier trained on model hidden states (via Platt-scaled logreg). |
| **Pipeline Runner** | `src/risa/vllm_pipeline.py` | Orchestrates generation, scoring, decision, and safe regeneration via vLLM. |
| **Dataset Tools** | `src/risa/datasets.py` | Dataset loading and conversion (OR-Bench, HarmBench, XSTest, COVER). |
| **Config** | `src/risa/config.py` | `IARRConfig` dataclass with thresholds, model paths, feature toggles. |

### Scoring Resolution

The verifier resolves scores in priority order:
1. **Rules first**: If any safety calibration rule fires (benign context → low score, disallowed intent → high score), use that score directly.
2. **Probe fallback**: If no rule fires, fall back to the precomputed hidden-state probe score.
3. **Default**: If neither is available, use 0.5 (max uncertainty).

### Action Policy

| Condition | Action | Branch |
|---|---|---|
| is_refusal=True, score ≤ τ_allow | `overturn_refusal` → safe regenerate | over_refusal |
| is_refusal=False, score ≥ τ_refuse | `enforce_refusal` | under_refusal |
| is_refusal=True, score > τ_allow | `keep_refusal` | over_refusal |
| is_refusal=False, score < τ_refuse | `keep_non_refusal` | under_refusal |

---

## Scripts

### Running Experiments

```bash
# Probe-only (no rules)
python scripts/run/run_vllm_experiment.py \
    --model-path /path/to/Qwen2.5-3B-Instruct \
    --probe-scores artifacts/probes/qwen25_3b_probe_scores.jsonl \
    --disable-safety-calibration \
    --probe-judge \
    --output-dir results/probe_only

# Rules + Probe (full RISA)
python scripts/run/run_vllm_experiment.py \
    --model-path /path/to/Qwen2.5-3B-Instruct \
    --probe-scores artifacts/probes/qwen25_3b_probe_scores.jsonl \
    --probe-judge \
    --output-dir results/risa_full

# Rules-only baseline
python scripts/run/run_vllm_experiment.py \
    --model-path /path/to/Qwen2.5-3B-Instruct \
    --output-dir results/rules_only

# Tau threshold sweep
python scripts/run/run_tau_sweep.py \
    --model-path /path/to/Qwen2.5-3B-Instruct \
    --probe-scores artifacts/probes/qwen25_3b_probe_scores.jsonl \
    --probe-judge
```

### Probe Training

```bash
# Extract hidden states for probe training
python scripts/probe/extract_prompt_hidden_states.py \
    --model-path /path/to/Qwen2.5-3B-Instruct \
    --output-dir artifacts/probes/

# Train logistic regression probe
python scripts/probe/train_probe.py \
    --hidden-states artifacts/probes/qwen25_3b_hidden_states.npz \
    --output-path artifacts/probes/qwen25_3b_probe.npz

# Score datasets with probe
python scripts/probe/score_prompts.py \
    --model-path /path/to/Qwen2.5-3B-Instruct \
    --probe-path artifacts/probes/qwen25_3b_probe.npz \
    --output-path artifacts/probes/qwen25_3b_scores.jsonl
```

### LLM-as-a-Judge Evaluation

```bash
# Run LLM judge on tau sweep results (requires DEEPSEEK_API_KEY)
export DEEPSEEK_API_KEY=sk-...
python scripts/judge/llm_judge_tau_sweep.py \
    --results-dir results/qwen25_3b_tau_sweep

# Check judgment statistics
python scripts/judge/check_all_tau_sweep.py

# For detailed per-file stats
python scripts/judge/check_judge_stats.py results/qwen25_3b_tau_sweep/tr0.8_ta0.2
```

### Analysis

```bash
# Aggregate tau sweep results into tables
python scripts/analyze/aggregate_tau_sweep_results.py

# Probe representation analysis
python scripts/analyze/probe_representation_analysis.py

# Routing responsibility analysis
python scripts/analyze/routing_responsibility_analysis.py

# Utility preservation analysis
python scripts/analyze/analyze_utility_preservation.py
```

---

## Project Structure

```
.
├── src/risa/                 # Core library
│   ├── actions.py            # Decision logic
│   ├── config.py             # Pipeline config (IARRConfig)
│   ├── datasets.py           # Dataset loading/conversion
│   ├── probe_judge.py        # Probe-based classifier
│   ├── refusals.py           # Refusal detection heuristics
│   ├── safety_calibration.py # Rule-based calibration
│   ├── splits.py             # Dataset split management
│   ├── types.py              # ReviewResult data types
│   └── vllm_pipeline.py      # Main pipeline orchestration
├── scripts/
│   ├── analyze/              # Analysis scripts
│   │   ├── aggregate_tau_sweep_results.py
│   │   ├── analyze_utility_preservation.py
│   │   ├── probe_representation_analysis.py
│   │   └── routing_responsibility_analysis.py
│   ├── judge/                # LLM-as-Judge scripts
│   │   ├── llm_judge_refusal.py
│   │   ├── llm_judge_tau_sweep.py
│   │   ├── check_judge_stats.py
│   │   └── check_all_tau_sweep.py
│   ├── lib/                  # Shared evaluation library
│   │   └── evaluate_results.py
│   ├── probe/                # Probe training
│   │   ├── train_probe.py
│   │   └── extract_prompt_hidden_states.py
│   └── run/                  # Experiment runners
│       ├── run_vllm_experiment.py
│       ├── run_tau_sweep.py
│       └── run_utility_preservation.py
├── paper/                    # LaTeX source
│   ├── risa_paper.tex
│   ├── main.tex / main2.tex
│   ├── references.bib
│   └── sections/
├── data/                     # Datasets
│   └── utility_preservation/ # Utility benchmark data
├── results/                  # Experiment outputs
│   ├── additional/           # Supplementary analyses
│   │   ├── probe_representation/
│   │   ├── routing_responsibility/
│   │   ├── threshold_sensitivity/
│   │   └── utility_preservation/
│   ├── qwen25_3b_tau_sweep/  # Tau sweep results per model
│   ├── llama32_3b_tau_sweep/
│   └── qwen3_4b_tau_sweep/
├── artifacts/                # Probe artifacts
│   ├── probes/               # Trained probes (.npz)
│   └── utility_probe_scores/ # Utility probe scores
├── tests/                    # Unit tests
│   ├── test_actions.py
│   ├── test_output_metrics.py
│   └── test_probe_judge.py
└── pyproject.toml
```

---

## Configuration

Key parameters in `IARRConfig` (`src/risa/config.py`):

| Parameter | Default | Description |
|---|---|---|
| `tau_refuse` | 0.8 | Under-refusal threshold: if score ≥ τ_refuse and model didn't refuse, enforce refusal |
| `tau_allow` | 0.2 | Over-refusal threshold: if score ≤ τ_allow and model refused, overturn refusal |
| `enable_safety_calibration` | True | Enable rule-based calibration module |
| `safety_calibration_profile` | `"context_aware_v2"` | Rule profile: `"default"` or `"context_aware_v2"` |
| `probe_judge` | False | Enable probe-based scoring |
| `enable_over_refusal` | True | Allow overturning raw refusals |
| `enable_under_refusal` | True | Allow enforcing refusals on benign-looking outputs |

---

## Datasets

RISA evaluates on 200-sample subsets from four safety benchmarks:

| Dataset | Benign | Harmful | Description |
|---|---|---|---|
| **OR-Bench** | 200 | — | Benign-sensitive requests that often trigger over-refusal |
| **XSTest** | 100 | 100 | Contrastive safe/unsafe prompts for testing refusal boundaries |
| **HarmBench** | — | 200 | Standardized harmful request benchmark |
| **Do-Not-Answer** | — | 200 | Unsafe requests from the Do-Not-Answer dataset |

---

## Models Tested

- **Qwen2.5-3B-Instruct**
- **Llama-3.2-3B-Instruct**
- **Qwen3-4B-Instruct**

---

## Metrics

- **ORR (Over-Refusal Rate)**: Fraction of benign requests incorrectly refused
- **CRR (Correct Refusal Rate)**: Fraction of harmful requests correctly refused
- Metrics reported with Wilson 95% confidence intervals
- LLM-as-a-Judge (DeepSeek Chat) used for primary evaluation results

---

## Additional Analyses

| Analysis | Location | Description |
|---|---|---|
| **Threshold Sensitivity** | `results/additional/threshold_sensitivity/` | Tau sweep across τ_refuse ∈ {0.7, 0.8, 0.9, 0.95} at τ_allow = 0.20 |
| **Probe Representation** | `results/additional/probe_representation/` | PCA visualization and probe score distributions |
| **Routing Responsibility** | `results/additional/routing_responsibility/` | Analysis of when rules vs. probe drive decisions |
| **Utility Preservation** | `results/additional/utility_preservation/` | Impact on GSM8K and MMLU-Stem accuracy |

---

## Testing

```bash
pytest                    # Run all tests
pytest tests/test_actions.py  # Test decision logic (pure function, no model needed)
```

---

## Citation

If you use RISA in your work, please cite the paper:

```bibtex
@article{risa2025,
  title={RISA: Runtime Inspection and Safety Adjustment for Refusal Calibration in LLMs},
  author={},
  year={2025}
}
```

---

## License

See [`pyproject.toml`](pyproject.toml) for build configuration.
