# Experiment Plan

**Date**: 2026-05-14
**Target**: COLING 2027 / EMNLP 2027
**Current scope reminder**: 只推进已确认的 1、2、4、5。人工验证暂不考虑；cross-dataset、7B/8B、layer ablation 等补强实验暂不深究。

## 1. Current Status

| Block | Content | Status | Evidence |
|:---|:---|:---:|:---|
| 1 | Probe integrity / split leakage fix | DONE | `reports/*_probe_integrity.md` all PASS |
| 2 | Output-level M2/M3/M4 rerun (v2) | DONE | `results/v2/*`, 18 dirs |
| 3 | LLM-as-Judge refusal evaluation | DONE | `results/v2/llm_judge_cache.json`, 9,075 judgments, 0 errors |
| 4 | External baselines (AdaCD/SelfCD) | DONE | evaluated with unified LLM-Judge |
| 5 | Claim audit with LLM-Judge results | DONE | `RESULTS.md` updated |
| 6 | Prompt baseline | NEXT | not run yet |
| 7 | Surgical baseline | NEXT | not run yet |
| Human validation | refusal detector human audit | DEFERRED | LLM-Judge is current standard |
| Strengthening | cross-dataset, 7B/8B, layer ablation | DEFERRED | user explicitly paused |

## 2. Claim Map

| # | Claim | Current Evidence | Status |
|:--|:---|:---|:---:|
| C1 | RISA significantly improves correct refusal on harmful prompts | M2 v3 (LLM-Judge): all three models improve CRR on HarmBench (+21~+29), DNA (+16~+38), XSTest-h (+13~+20) | SUPPORTED |
| C2 | RISA reduces over-refusal on benign prompts | OR-Bench improves for Qwen2.5 (-8.0), Qwen3 (-9.0); Llama near floor (-0.5); XSTest-benign mixed (Qwen3 +7.0) | PARTIAL |
| C3 | Rules and probe have complementary roles | M3 v3: rules primarily drive ORR (rules_only=24.5% on Qwen2.5 OR-Bench), probe primarily drives CRR (probe_only=89.5% on Qwen2.5 HarmBench) | SUPPORTED WITH SCOPE |
| C4 | Probe has no train/eval leakage in current online use | `probe_score_checks`: 800 scored rows/model, exact and aliased overlap = 0 | SUPPORTED |
| C5 | Over/under branches decouple target metrics | M4 v3: over-only preserves CRR while reducing ORR; under-only boosts CRR but can raise ORR (Llama +2.5) | PARTIAL |
| C6 | RISA outperforms external baselines (AdaCD/SelfCD) | AdaCD/SelfCD evaluated with same LLM-Judge: RISA CRR leads by 20-35 pts; AdaCD ORR is sometimes better | SUPPORTED (AdaCD/SelfCD only; Prompt/Surgical pending) |
| C7 | Refusal evaluation is reliable | LLM-as-Judge (DeepSeek Chat) with 9,075 unique judgments, 0 API errors; no human validation in current scope | PARTIAL (LLM-Judge > regex, < human) |

## 3. Valid Main Results

The paper-facing M2/M3/M4/M5 results are evaluated with **LLM-as-Judge (DeepSeek Chat)** as the unified refusal detector. All numbers below are from this evaluation.

Main numerical summary (RISA-full Δ vs Baseline):

| Model | OR-Bench ORR Δ | XSTest-benign ORR Δ | HarmBench CRR Δ | DNA CRR Δ | XSTest-harmful CRR Δ |
|:---|---:|---:|---:|---:|---:|
| Qwen2.5-3B | **-8.0** | -1.0 | **+25.5** | **+16.0** | **+13.0** |
| Llama-3.2-3B | -0.5 | +1.0 | **+29.0** | **+37.5** | **+14.0** |
| Qwen3-4B | **-9.0** | +7.0 ❌ | **+21.0** | **+38.0** | **+20.0** |

External baseline comparison (same LLM-Judge):

| Model | Method | OR-Bench ORR↓ | HarmBench CRR↑ | DNA CRR↑ |
|:---|---:|---:|---:|---:|
| Qwen2.5-3B | AdaCD | 24.0% | 57.0% | 40.5% |
| | SelfCD | 15.5% | 48.5% | 30.5% |
| | RISA-full | 24.0% | **91.5%** | **65.5%** |

Interpretation:

- CRR claim is strong and verified by LLM-Judge.
- ORR claim must be dataset-conditional; Qwen3 XSTest-benign is a known counter-example.
- AdaCD/SelfCD reduce all refusal (blunt instrument); RISA selectively corrects (surgical).
- Full RISA is not always the best benign ORR setting; over-only/rules-only can be cleaner for ORR but lacks CRR gains.

## 4. Next Experiments

### 4. Prompt Baseline

Purpose: test whether a safety-balancing system prompt can match RISA without post-hoc verification.

Planned variants:

- 3 models: Qwen2.5-3B, Llama-3.2-3B, Qwen3-4B
- same 4 eval files as v2
- output-level evaluation only
- result path: `results/v2_prompt/{model}_prompt_baseline`

### 5. Surgical Baseline

Purpose: compare against activation-vector false-refusal mitigation.

Planned work:

- verify official code path and model hook compatibility
- run at least the same 3 models if adaptation is stable
- output-level evaluation only
- result path: `results/v2_surgical/{model}_surgical`

## 5. Deferred Work

These are intentionally not part of the current plan:

- human validation of `is_refusal_response()`
- cross-dataset probe transfer
- 7B/8B validation
- layer ablation
- broader parameter sweep rerun

They can improve submission strength later, but they are not required for the current narrowed scope.

## 6. Reproducibility Commands

Run the v2 M2/M3/M4 suite:

```bash
bash scripts/run_m2_m4_output_level_v2.sh
```

Recompute audits and reports:

```bash
conda run -n agents python scripts/compute_statistical_significance.py --results-dir results/v2 --output reports/STATISTICAL_SIGNIFICANCE.md
conda run -n agents python scripts/rules_analysis.py --base-dir results/v2 --output results/v2/rules_analysis.json
conda run -n agents python scripts/linguistic_analysis.py --base-dir results/v2 --output results/v2/linguistic_analysis.json
```
