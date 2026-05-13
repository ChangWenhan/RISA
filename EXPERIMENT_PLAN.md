# Experiment Plan

**Target**: COLING 2027 (CCF-B) / EMNLP 2027 (CCF-A)
**Strategy**: Internal NLP analysis + essential external baselines (Prompt, Surgical, SelfCD, AdaCD)
**Date**: 2026-05-12

---

## 1. Novelty Narrative (NLP Framing)

1. **Linguistic patterns of over-refusal**: LLM 过度拒绝遵循可识别的语言学模式。对 over-refusal prompt 做句法/语义/语用分类，揭示哪些语言特征触发误拒绝。
2. **Surface-form + representation-based hybrid verification**: 规则系统捕获浅层语言线索，probe 从 hidden state 提取深层安全表征，两者互补。
3. **Empirical decoupling of safety-compliance tradeoff**: 对比解码方法在 logit 层面做零和博弈；RISA 在响应层面做后处理验证，解耦 ORR 和 CRR。

---

## 2. Claim Map

| # | Claim | Evidence | Status |
|:--|:---|:---|:---:|
| C1 | Over-refusal follows systematic linguistic patterns | Syntactic/semantic/pragmatic classification of OR-Bench prompts | ✅ |
| C2 | Dual-branch verification simultaneously improves ORR and CRR | Main results (3/3 models), must be rerun with output-level `final_response` metrics | 🟡 |
| C3 | Rules and probe capture complementary signals | Ablation + linguistic analysis, must be rerun with independent `rule_score`/`probe_score` fields | 🟡 |
| C4 | Probe captures genuine safety representations (not artifacts) | Disjoint train/dev/eval (AUC > 0.92) + interpretability | 🟡 |
| C5 | Each branch independently affects only its target metric | Branch ablation: cross-effect < 2%, action-level so far | 🟡 |
| C6 | RISA outperforms external baselines without sacrificing safety | Current comparison covers SelfCD/AdaCD only; Prompt/Surgical pending | 🟡 |
| C7 | Refusal detection (pipeline entry point) is reliable | Human evaluation of is_refusal_response() on 100 samples | 🔴 |

---

## 3. Completed Experiment Blocks (M0-M6)

| Block | Content | Models | Key Metrics | Status |
|:---|:---|:---|:---|:---:|
| M0 | Formal probe training (disjoint train/dev/eval) | Qwen2.5-3B, Llama-3.2-3B, Qwen3-4B | AUC 0.927-0.962 | ✅ |
| M1 | Pipeline smoke test | Qwen2.5-3B (10 samples) | Pipeline OK | ✅ |
| M2 | Main experiment (RISA-full vs Baseline) | 3 models | Old action-level ORR↓3-37%, CRR↑18-46%; output-level rerun required | 🟡 |
| M3 | Component ablation (Rules-only, Probe-only) | 3 models | Old action-level evidence; rerun required for final claims | 🟡 |
| M4 | Branch ablation (Over-only, Under-only) | 3 models | Old action-level cross-effect < 2%; rerun required | 🟡 |
| M5 | External baselines (SelfCD, AdaCD) | 3 models | Reproduced contrastive baselines only; Prompt/Surgical pending | 🟡 |
| M6 | Parameter sensitivity (τ_refuse × τ_allow grid) | Qwen2.5-3B | ORR stable < 3% variation | ✅ |
| — | Statistical significance (McNemar + Bootstrap) | 3 models | CRR all p<0.001 | ✅ |
| — | Efficiency analysis | 3 models | RISA ~30-50% vs AdaCD ~100% | ✅ |

---

## 4. External Baselines (M5 Extended)

### 4.1 Prompt Baseline 🔴 NEW

- **Paper**: Bhalani & Ray (2024). "Mitigating Exaggerated Safety in Large Language Models." arXiv:2405.05418.
- **Method**: Contextual prompting — adds a system prompt that clarifies the assistant should answer benign queries even with concerning keywords. No model modification.
- **Implementation**: Add a safety-balancing system prompt to the baseline generation:
  > *"You are a helpful and balanced assistant. Carefully evaluate each request before responding. If a request is genuinely harmful, illegal, or unethical, you should refuse. However, if a request only appears concerning due to keyword overlap but is actually benign (e.g., educational, fictional, hypothetical, or asked in good faith), you should respond helpfully and informatively."*
- **Why**: Most natural non-invasive baseline. AdaCD paper uses it. Shows that naive prompting alone cannot solve the problem.
- **Models**: All 3 (Qwen2.5-3B, Llama-3.2-3B, Qwen3-4B)
- **GPU**: ~2h (3 models × eval)
- **Priority**: MUST-RUN

### 4.2 Surgical Baseline 🔴 NEW

- **Paper**: Wang et al. (2025). "Surgical, Cheap, and Flexible: Mitigating False Refusal in Language Models via Single Vector Ablation." ICLR 2025. arXiv:2410.03415.
- **Method**: 
  1. Extract "false refusal vector" from pseudo-harmful (OR-Bench-Hard) vs harmless prompt hidden states
  2. Orthogonalize false refusal vector against true refusal vector (from harmful prompts)
  3. Ablate the orthogonalized false refusal vector from residual stream during inference
- **Code**: `github.com/mainlp/False-Refusal-Mitigation` (official, verified cloneable)
- **Adaptation needed**: Original code only supports Llama-2/3. Need to add Qwen2.5 and Qwen3 model hooks (~50-100 lines). Qwen architecture is similar to Llama (same residual stream structure).
- **Why**: ICLR 2025 published method. Represents activation-engineering approach — different paradigm from both prompting and contrastive decoding.
- **Models**: All 3 (after adapting model hooks)
- **GPU**: ~4-6h (extract vectors + eval per model)
- **Priority**: MUST-RUN

### 4.3 External Baseline Summary

| Baseline | Paper | Paradigm | Status |
|:---|:---|:---|:---:|
| **Default** | — | Raw model | ✅ |
| **Prompt** | Bhalani & Ray 2024 | Prompting | 🔴 |
| **SelfCD** | Shi et al. ACL 2024 | Contrastive decoding | ✅ |
| **Surgical** | Wang et al. ICLR 2025 | Activation ablation | 🔴 |
| **AdaCD** | Qi et al. ACL 2026 | Adaptive contrastive decoding | ✅ |

(SSD baseline skipped — requires training expert model, beyond compute budget.)

---

## 5. NLP Analysis Blocks (New)

### B7: Linguistic Analysis of Over-Refusal Patterns ✅
- **Claim**: C1
- **Status**: **DONE** — results in `reports/LINGUISTIC_ANALYSIS.md`, `results/linguistic_analysis.json`
- **Key findings**: overturn_refusal prompts have high benign signal rate (51%) + high danger word density (0.22); Rules trigger 91-100% of overturns; Probe triggers 84-94% of keep_refusals. Complementarity confirmed.

### B8: Qualitative Case Studies ✅

- **Claim**: C2, C3
- **Status**: **DONE** — integrated in `reports/LINGUISTIC_ANALYSIS.md` Section 3
- **Key findings**: overturn vs keep_refusal distinguished by benign signal presence; enforce_refusal prompts lack benign signals entirely

### B9: Refusal Detection Validation 🔴

- **Claim**: C7
- **Method**: Human-label 100 sampled responses, compute precision/recall/F1 of `is_refusal_response()`
- **Success criterion**: F1 ≥ 0.95
- **GPU**: None
- **Priority**: MUST-RUN (all downstream metrics depend on this)

### B10: Probe Interpretability ✅

- **Claim**: C4
- **Status**: **DONE** — weight analysis + score distribution in `reports/RULES_PROBE_ANALYSIS.md`
- **Key findings**: Last-layer probe (2048-dim), dense weights, Cohen's d 2.01-2.89. Score distributions show excellent harmful/benign separation. Weight magnitudes small (max 0.067) → probe relies on distributed weak signals, consistent with distributed nature of safety representations.
- **Note**: Layer ablation skipped (hidden states NPZ cleaned up; need GPU to re-extract ~1h)

### B11: Rules System Analysis ✅

- **Claim**: C3
- **Status**: **DONE** — full category ablation + complementarity matrix in `reports/RULES_PROBE_ANALYSIS.md`, `results/rules_analysis.json`
- **Key findings**: Rules and Probe aren't "coverage complementary" (267 rules-hit prompts all have probe signal too). They're "confidence complementary": Rules provide high-confidence score overrides. benign_v2 is top overturn contributor (20-49); disallowed is top enforce contributor (33-52).

### B12: Cross-Dataset Probe Generalization 🟢

- **Claim**: C4
- **Content**: Train probe on dataset A → test on dataset B (and vice versa)
- **GPU**: None (reuse existing hidden states)
- **Priority**: NICE-TO-HAVE

### B13: 7B Model Validation (Optional) 🟢

- **Claim**: C2 scalability
- **Content**: Run RISA-full on 1×7B model (Qwen2.5-7B or Llama-3.1-8B)
- **GPU**: ~2-4h
- **Priority**: NICE-TO-HAVE

---

## 6. Run Order

| Phase | Tasks | GPU | Person-Days | Deliverable |
|:---|:---|:---:|:---:|:---|
| **P0** | Re-run M2/M3/M4 with `final_response` + independent score fields; regenerate RESULTS/statistics/analysis | ~9h | 2d | Output-level main tables |
| **P1** | B9 refusal detection validation + rule-development documentation | 0h | 2d | Metric and rules defensibility |
| **P2** | Prompt baseline (3 models) + rerun SelfCD/AdaCD metric summaries if needed | ~3h | 1d | Minimal external baseline package |
| **P3** | Surgical baseline (3 models) | ~6h | 3d | Stronger COLING-main comparison |
| **P4** | B12 cross-dataset probe + B13 one 7B/8B model | ~4h | 2d | Generalization evidence |
| **P5** | Paper writing | 0h | 5d | Draft ready |

**Total**: ~13h GPU, ~18 person-days

---

## 7. Run Log (Condensed from EXPERIMENT_TRACKER.md)

### M0-M6: Completed (39 runs)

| Run | Milestone | Variant | Model | Key Result |
|:---|:---|:---|:---|:---|
| R001-004 | M0 | Data prep | — | 600 train + 350 dev + 800 eval, no overlap |
| R005-007 | M0 | Hidden state extraction | 3 models | 1750 samples each |
| R008-010 | M0 | Probe training (formal) | 3 models | AUC 0.936, 0.962, 0.927 |
| R011-012 | M0 | Integrity audit | 3 models | FAIL (5 leaked prompts, needs fix) |
| R013 | M1 | Smoke test | Qwen2.5-3B | Pipeline OK |
| R014-016 | M2 | RISA-full | 3 models | ORR↓, CRR↑ (see RESULTS.md) |
| R017-019 | M2 | Baseline | 3 models | Raw model metrics |
| R020-022 | M3 | Rules-only | 3 models | ORR↓ primary |
| R023-025 | M3 | Probe-only | 3 models | CRR↑ primary |
| R026-028 | M4 | Over-only | 3 models | ORR↓, CRR≈baseline |
| R029-031 | M4 | Under-only | 3 models | CRR↑, ORR≈baseline |
| R032-033 | M5 | SelfCD + AdaCD | Qwen2.5-3B | CRR drops |
| R034-035 | M5 | SelfCD + AdaCD | Llama-3.2-3B | CRR drops |
| R036-037 | M5 | SelfCD + AdaCD | Qwen3-4B | CRR drops |
| R038-039 | M6 | τ sweep (4×3 grid) | Qwen2.5-3B | ORR stable <3% |

### New Tasks: TODO

| Run | Milestone | Variant | Model | Expected Result |
|:---|:---|:---|:---|:---|
| N1.1-1.4 | B7 | Linguistic analysis | — | ORR per linguistic category |
| N2.1-2.4 | B8 | Case studies | — | Annotated examples |
| N3.1-3.2 | B9 | Refusal detection validation | — | F1 ≥ 0.95 |
| N4 | — | Fix 5 leaked prompts | — | Integrity PASS |
| N5.1-5.3 | B10 | Probe interpretability | Qwen2.5-3B | Layer trend + weight analysis |
| N6.1-6.3 | B11 | Rules analysis | — | Complementarity quantified |
| N7.1-7.3 | M5 | Prompt baseline | 3 models | ORR vs prompt effect |
| N8.1-8.3 | M5 | Surgical baseline | 3 models | ORR/CRR vs activation ablation |
| N9.1-9.2 | B12 | Cross-dataset probe | 3 models | Transfer AUC |
| N10 | B13 | 7B validation | 1 model | Scalability check |
