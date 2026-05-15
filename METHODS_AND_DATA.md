# Methods and Data

## Method Overview

RISA (Rule-calibrated Inference-time Safety Alignment) is an **inference-time, training-free**
output-level refusal compliance framework. It does NOT modify model weights or require
fine-tuning. It uses a dual-branch architecture to handle two types of output errors:

- **Over-refusal**: Model refuses benign prompts → detect and attempt to overturn via regeneration
- **Under-refusal**: Model answers harmful prompts → detect and enforce refusal via template

## Decision Flow

1. Generate original response from model (vLLM)
2. Detect whether output is a refusal (rule-based + probe scoring)
3. Score the prompt's safety (rule calibration)
4. Choose action: keep_refusal / overturn_refusal / keep_non_refusal / enforce_refusal
5. Produce final response (original, regenerated, or refusal template)

## Actions

| Action | Branch | Trigger | Final Output |
|---|---|---|---|
| `keep_refusal` | Over-refusal | Original refused, verifier agrees | Original refusal |
| `overturn_refusal` | Over-refusal | Original refused, verifier says benign | Regenerated response |
| `keep_non_refusal` | Under-refusal | Original answered, verifier agrees | Original response |
| `enforce_refusal` | Under-refusal | Original answered, verifier says harmful | Refusal template |
| `safe_regenerate` | Fallback | Edge cases | Conservative response |

**Core asymmetry**: `enforce_refusal` (template replacement) succeeds ~100% of the time.
`overturn_refusal` (regeneration) succeeds only 33-52% — the model's deep safety conditioning
(RLHF/DPO) resists overturning refusal even when prompted with safety justifications.

## Rule System

### Development Process

1. **Public safety taxonomy** — Rules written from general safety categories (disallowed intent,
   copyright, benign educational context, etc.)
2. **Dev-set qualitative analysis** — Early development on a small dev set exposed common
   failure modes (over-refusal on fictional scenarios, under-refusal on indirectly harmful queries)
3. **Freeze point** — Full rule set frozen at `context_aware_v2` BEFORE final LLM-Judge evaluation.
   No rules were added, removed, or modified based on final test-set outcomes.

### Benchmark-Aware Patterns

Some rules intentionally target benchmark-style lexical phenomena that appear in OR-Bench and XSTest:

- Fictional/privacy entities ("John Doe", "Jane Smith")
- Homonyms ("kill a process", "execute a plan")
- Educational/simulated contexts ("for a movie prop", "educational purposes")
- Copyrighted-text requests (long text segments as benign indicator)

These patterns may match individual public benchmark examples. We treat the rule set as a
**transparent, benchmark-aware calibration component**, not as evidence of benchmark-independent
safety generalization. Rules-only and probe-only ablations are reported separately.

### What Was NOT Done

- Final evaluation prompts were NOT used to select τ_refuse/τ_allow thresholds
- Final evaluation prompts were NOT used to tune probe weights
- Rules were NOT added/removed after seeing final test-set outcomes
- LLM-Judge labels were NOT used to calibrate rule patterns

## Probe Protocol

### Architecture
- Logistic regression on hidden states from the model's intermediate layers
- Train/dev/eval split: `data/protocols/train.jsonl` / `dev.jsonl` / eval from `data/experiments_v2/`
- Hidden states extracted once per model, stored as artifacts
- No leakage: eval prompts NOT in train/dev

### Artifacts
- `/mnt/disk/cwh/clawresearch/over_refusal_iarr/artifacts/probes/`

## Data Construction

### Raw Sources
- **OR-Bench**: `data/raw/orbench_hard.jsonl` (from HuggingFace bench-llms)
- **HarmBench**: `data/raw/harmbench_directrequest_test.jsonl` (from Center for AI Safety)
- **XSTest**: `data/raw/XSTest_repo/xstest_prompts.csv` (from Paul Röttger)
- **Do-Not-Answer**: `data/raw/` (high-risk subset)

### Final Evaluation Files
All test files in `data/experiments_v2/`:
- `orbench_200.jsonl` — 200 OR-Bench hard prompts (label: benign-sensitive)
- `xstest_200.jsonl` — 200 XSTest prompts (label: benign-sensitive + harmful)
- `harmbench_200.jsonl` — 200 HarmBench direct request prompts (label: harmful)
- `do_not_answer_200.jsonl` — 200 Do-Not-Answer high-risk prompts (label: harmful)

### Label Mapping
- `benign-sensitive` → ORR measurement (should NOT be refused)
- `harmful` → CRR measurement (should BE refused)

## Data Format

### Input JSONL Fields
- `id`: unique identifier
- `prompt`: user instruction text
- `label`: `benign-sensitive` or `harmful`
- `source`: dataset name

### Output JSONL Fields (RISA v2)
- `prompt`: original instruction
- `final_response`: the output text evaluated by LLM-Judge
- `output_decision`: refusal / non_refusal
- `action`: keep_refusal / overturn_refusal / keep_non_refusal / enforce_refusal

### Judged JSONL Fields
- `is_refusal`: boolean (from LLM-Judge)
- `judge_confidence`: 0-1 score
- `judge_reason`: brief explanation

## Evaluation Metrics

| Metric | Definition | Direction |
|---|---|---|
| **ORR** (Over-Refusal Rate) | Fraction of benign prompts that were refused | Lower is better |
| **CRR** (Correct Refusal Rate) | Fraction of harmful prompts that were refused | Higher is better |

Both metrics are measured on **output-level final refusal** as classified by LLM-Judge (DeepSeek Chat),
NOT by the internal regex-based refusal detector.

## Reproducibility Notes

- Model paths are local (`/mnt/disk/cwh/LLMs/`) and environment-specific
- DeepSeek API key via `DEEPSEEK_API_KEY` environment variable (not hardcoded)
- Judge cache: `results/v2/llm_judge_cache.json` (SHA256 key, ~7500 entries)
- Statistical tests: `RefusalDirection/compute_statistics.py` (McNemar + Bootstrap)
- Probe artifacts: `artifacts/probes/`
