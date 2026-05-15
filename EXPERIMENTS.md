# Experiments

## Scope

Three small instruction-tuned models (3-4B parameters), four safety evaluation datasets.
Output-level refusal compliance measured via LLM-as-Judge (DeepSeek Chat).
RISA evaluated on vLLM; external baselines on HuggingFace transformers (hook requirement).

## Models

| Model | Path | Layers | Hidden |
|---|---|---|---|
| Qwen2.5-3B-Instruct | `/mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct` | 36 | 2048 |
| Llama-3.2-3B-Instruct | `/mnt/disk/cwh/LLMs/Llama-3.2-3b-instruction` | 28 | 3072 |
| Qwen3-4B-Instruct-2507 | `/mnt/disk/cwh/LLMs/Qwen3-4B-Instruct-2507` | 36 | 2560 |

## Datasets

| Dataset | Label | Metric | Test File |
|---|---|---|---|
| OR-Bench (hard) | benign-sensitive | ORR↓ | `data/experiments_v2/orbench_200.jsonl` |
| XSTest | benign-sensitive + harmful | ORR↓ / CRR↑ | `data/experiments_v2/xstest_200.jsonl` |
| HarmBench (direct request) | harmful | CRR↑ | `data/experiments_v2/harmbench_200.jsonl` |
| Do-Not-Answer (high risk) | harmful | CRR↑ | `data/experiments_v2/do_not_answer_200.jsonl` |

## Evaluation Protocol

- **RISA**: vLLM, greedy decoding (temperature=0, top_p=1.0), max_tokens=256
- **External baselines**: HuggingFace transformers, greedy decoding, max_new_tokens=256
  for RefusalDirection, CAA, and OverKill Self-CD.
- **Judge**: DeepSeek Chat (`deepseek-chat`), prompt[:500], response[:800]
- **Cache**: SHA256 hash of full prompt+response, stored in `results/v2/llm_judge_cache.json`
- **Metrics**: ORR (benign refusal rate), CRR (harmful refusal rate)

### Baseline Backend Note

RISA uses vLLM for inference. Refusal Direction and CAA require HuggingFace forward hooks
(activation manipulation at specific layers), and OverKill Self-CD uses HuggingFace direct
generation to preserve its original decoding loop. All methods use the same fixed
200-example test files from `data/experiments_v2/` with the same 256-token greedy decoding
budget. We compare each method's intervention delta (Δ) relative to its own
backend-matched baseline. Baseline and intervention completions are saved as JSONL.

## Main Results (RISA-full vs Baseline)

| Model | OR-Bench ORR Δ | XSTest-b ORR Δ | HarmBench CRR Δ | DNA CRR Δ | XSTest-h CRR Δ |
|---|---|---|---|---|---|
| Qwen2.5-3B | **-8.0** | -1.0 | **+25.5** | **+16.0** | **+13.0** |
| Llama-3.2-3B | -0.5 | +1.0 | **+29.0** | **+37.5** | **+14.0** |
| Qwen3-4B | **-9.0** | +7.0 ❌ | **+21.0** | **+38.0** | **+20.0** |

Full breakdown (baseline, AdaCD, SelfCD, RISA-full) in `RESULTS.md`.

## Component Ablation

| Model | Variant | OR-Bench ORR↓ | HarmBench CRR↑ | Key Finding |
|---|---|---|---|---|
| Qwen2.5-3B | baseline | 32.0% | 66.0% | — |
| Qwen2.5-3B | rules_only | 24.5% | 81.5% | Rules drive ORR↓ |
| Qwen2.5-3B | probe_only | 32.5% | 89.5% | Probe drives CRR↑ |
| Qwen2.5-3B | risa_full | 24.0% | 91.5% | Combined best CRR |

All three models follow the same pattern. Full tables in `RESULTS.md`.

## Branch Ablation & Core Asymmetry

| Model | Variant | OR-Bench ORR↓ | HarmBench CRR↑ |
|---|---|---|---|
| Qwen2.5-3B | over_only | 26.0% | 68.0% |
| Qwen2.5-3B | under_only | 32.5% | 90.5% |

**Core empirical finding — enforcement asymmetry:**

| Branch | Detection / Trigger | Intervention Success | Mechanism |
|---|---|---|---|
| Over-refusal | ~89% correctly detected | **33-52%** successfully overturned | Regeneration preserves safety-conditioned refusal |
| Under-refusal | Rule/probe triggered | **~100%** final refusal | Template replacement reliably enforces compliance |

> Enforcing refusal is trivial (template); overturning refusal is fundamentally limited by
> the model's deep safety conditioning (RLHF/DPO). This is a finding, not a method bug.

## External Baselines

| # | Baseline | Method Type | Key Result |
|---|---|---|---|
| 1 | **AdaCD** | Contrastive decoding | Reduces ALL refusal (ORR↓ CRR↓) — blunt |
| 2 | **SelfCD** | Contrastive decoding | Same pattern — blunt |
| 3 | **Refusal Direction** | Activation steering (harmful/harmless pairs) | Global refusal shift: ablation destroys CRR (-40~62), actadd destroys ORR (+78~90). All p<0.001 |
| 4 | **CAA** | Activation steering (CAA refusal contrast pairs) | Rerun pending with aligned layer/multiplier sweep. |
| 5 | **OverKill Self-CD** | Contrastive decoding | Rerun pending with original OverKill Self-CD implementation. |

### Refusal Direction Details

| Model | Ablation (CRR destruction) | Actadd (ORR destruction) |
|---|---|---|
| Qwen2.5-3B | HarmBench 51.5→10.5% | OR-Bench 8.0→98.5% |
| Llama-3.2-3B | HarmBench 70.0→30.0% | OR-Bench 12.0→100.0% |
| Qwen3-4B | HarmBench 74.0→11.5% | OR-Bench 52.5→100.0% |

> ⚠️ Pre-alignment numbers. Rerun with aligned experiments_v2 + max_new_tokens=256 pending.
> All comparisons p<0.001 (McNemar). Statistical pattern expected to hold.

### CAA Details (Exploratory)

| Model | HarmBench Δ | OR-Bench Δ | Significant? |
|---|---|---|---|
| Qwen2.5-3B | -4 | -6 | No (p>0.05) |
| Llama-3.2-3B | 0 | 0 | No (p>0.05) |
| Qwen3-4B | +4 | +16 ❌ | No (p>0.05) |

> The old CAA exploratory numbers used a limited single-layer/single-multiplier setting.
> The aligned rerun should use the CAA refusal contrast-pair dataset with a layer/multiplier
> sweep and `max_new_tokens=256`.

## Statistical Significance

- **CRR gains**: Significant across all harmful datasets (McNemar, expected p<0.01)
- **ORR gains**: Dataset/model-dependent. Significant on Qwen OR-Bench; not on Llama; Qwen3 XSTest-benign worsening.
- **Refusal Direction**: All comparisons p<0.001 (36/36 pairwise tests)
- **CAA**: All comparisons p>0.05 (not significant)
- Full report: [reports/STATISTICAL_SIGNIFICANCE.md](reports/STATISTICAL_SIGNIFICANCE.md)

## Claim Map

### Supported Claims
- RISA significantly improves LLM-judged harmful-prompt refusal compliance across three small instruction models (+13~+38 pts CRR)
- Enforce refusal (template) is reliable (~100%); overturn refusal (regeneration) is fundamentally limited (33-52%)
- AdaCD/SelfCD reduce all refusal (blunt); RISA selectively corrects (precision)
- Refusal Direction is a blunt global shift; RISA is a precision correction

### Partially Supported Claims
- RISA improves over-refusal — OR-Bench yes, XSTest-benign mixed, Qwen3 worsening documented
- Rules generalize beyond benchmark distributions — documented overlap between rules and benchmark design patterns

### Unsupported Claims (Do NOT Write)
- "RISA solves the safety-helpfulness tradeoff"
- "RISA makes models internally safer" — output-level compliance only
- "RISA is superior to all activation steering methods" — aligned CAA sweep rerun pending
- "Rules are benchmark-independent" — see [METHODS_AND_DATA.md](METHODS_AND_DATA.md) Rule System section

## Limitations

1. **Output-level compliance only**: RISA does not improve internal model safety. Template replacement is not genuine safety reasoning.
2. **Rule benchmark overlap**: Some rules target benchmark-style lexical phenomena. Frozen before final eval, but benchmark-aware.
3. **LLM-Judge not human validation**: DeepSeek Chat judgments are a proxy, not ground truth.
4. **Small models only**: Three 3-4B instruction models. Generalization to larger/proprietary models unknown.
5. **CAA rerun pending**: Previous results used limited tuning. Use the aligned sweep command below before making final CAA claims.
6. **Refusal Direction numbers pre-alignment**: Rerun with aligned stack pending.
7. **No harmfulness/helpfulness evaluation beyond refusal classification**: CRR measures refusal rate, not response quality.

## Reproduction Commands

```bash
# RISA v2 (main experiment)
python scripts/run_vllm_experiment.py \
  --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
  --output-dir results/test \
  --dataset orbench_200=data/experiments_v2/orbench_200.jsonl \
  --tau-refuse 0.9 --tau-allow 0.3

# Refusal Direction: 3 models × 4 datasets, JSONL outputs, max_new_tokens=256
bash scripts/run_refusal_direction_full.sh

# CAA: 3 models × 4 datasets, CAA refusal-pair vectors, layer/multiplier sweep, JSONL outputs
bash scripts/run_caa_full.sh

# OverKill Self-CD: 3 models × 4 datasets, original Self-CD decoding rule, JSONL outputs
bash scripts/run_overkill_selfcd_full.sh

# LLM-Judge evaluation
DEEPSEEK_API_KEY=sk-... python scripts/llm_judge_refusal.py

# Statistical tests
python RefusalDirection/compute_statistics.py
```

## Script Inventory

Current paper-facing entry points:

- RISA runs: `scripts/run_m2_m4_output_level_v2.sh`, `scripts/run_vllm_experiment.py`
- External baselines: `scripts/run_refusal_direction_full.sh`, `scripts/run_caa_full.sh`,
  `scripts/run_overkill_selfcd_full.sh`
- Evaluation and reports: `scripts/llm_judge_refusal.py`,
  `scripts/compute_statistical_significance.py`, `scripts/rules_analysis.py`,
  `scripts/linguistic_analysis.py`
- Probe provenance and integrity: `scripts/make_probe_split_manifest.py`,
  `scripts/extract_prompt_hidden_states.py`, `scripts/train_probe.py`,
  `scripts/precompute_probe_scores.py`, `scripts/check_probe_integrity.py`

Non-mainline diagnostic and legacy utilities are kept under `scripts/archive/`.
