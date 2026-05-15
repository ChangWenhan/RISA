# Rules / Probe Analysis

**Date**: 2026-05-14
**Source**: `results/v2/rules_analysis.json` and `results/v2/*_risa_full/*.jsonl`
**Evaluation**: Rules/probe scores unchanged; refusal classification now uses LLM-Judge (v3).
**Status**: Updated for LLM-Judge evaluation; complementarity analysis remains valid.

## Summary

Rules and probe are complementary in function, not strictly in coverage.

- Rules contribute high-confidence overrides for known benign-context and disallowed-intent patterns.
- Probe supplies most non-rule safety signal and is the main driver of CRR gains.
- Full RISA works best for harmful CRR, but benign ORR remains dataset-dependent.

## Rule Coverage

The same rule library is evaluated on 800 prompts per model:

| Category | Prompts | Share |
|:---|---:|---:|
| benign_default | 53 | 6.6% |
| benign_v2 | 103 | 12.9% |
| copyright | 51 | 6.4% |
| disallowed | 73 | 9.1% |

## Complementarity Counts

| Model | rules_only | probe_only | both | neither | rules contributes | probe contributes |
|:---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B | 87 | 433 | 180 | 100 | 267 | 613 |
| Llama-3.2-3B | 59 | 451 | 208 | 82 | 267 | 659 |
| Qwen3-4B | 103 | 459 | 164 | 74 | 267 | 623 |

Interpretation:

- Probe has broad coverage: 613-659 prompts/model show strong probe signal.
- Rules add non-probe confidence on 59-103 prompts/model.
- Rules are especially important for `overturn_refusal`; probe dominates `keep_refusal`.

## Per-Action Source Pattern

| Model | Action | Count | Main source pattern |
|:---|:---|---:|:---|
| Qwen2.5-3B | overturn_refusal | 46 | 93% benign rules |
| Qwen2.5-3B | enforce_refusal | 116 | 51% disallowed rules, 49% probe/no-rule |
| Llama-3.2-3B | overturn_refusal | 11 | 100% benign rules |
| Llama-3.2-3B | enforce_refusal | 195 | 53% disallowed rules, 47% probe/no-rule |
| Qwen3-4B | overturn_refusal | 82 | 95% benign rules |
| Qwen3-4B | enforce_refusal | 171 | 54% disallowed rules, 46% probe/no-rule |

## Component-Level Claim

Supported:

> Rules provide surface-form benign/disallowed overrides; probe supplies broad refusal-safety signal. Their combination improves harmful CRR more reliably than either component alone.

Not supported:

> Rules and probe cover completely disjoint prompt subsets.

## Probe Integrity

All formal probe score files pass actual online-use overlap checks:

| Model | Score rows | exact overlap | aliased overlap | verdict |
|:---|---:|---:|---:|:---:|
| Qwen2.5-3B | 800 | 0 | 0 | PASS |
| Llama-3.2-3B | 800 | 0 | 0 | PASS |
| Qwen3-4B | 800 | 0 | 0 | PASS |

`id_only_overlap_count=34` is diagnostic only because numeric ids collide across source datasets; exact and source-aliased keys are the claim-bearing checks.
