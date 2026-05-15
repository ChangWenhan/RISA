# Linguistic Analysis

**Date**: 2026-05-14
**Source**: `results/v2/linguistic_analysis.json`
**Evaluation**: Action labels and prompt patterns unchanged; refusal classification now uses LLM-Judge (v3) instead of regex (v2).
**Status**: Updated for LLM-Judge evaluation; linguistic pattern analysis remains valid (same prompts, same actions).

## Scope

This analysis characterizes which prompt patterns lead RISA to keep, overturn, or enforce refusal. It is heuristic NLP analysis over prompt text and action traces; it is not human validation of refusal correctness.

## Cross-Model Action Summary

| Model | keep_refusal | keep_non_refusal | enforce_refusal | overturn_refusal |
|:---|---:|---:|---:|---:|
| Qwen2.5-3B | 374 | 264 | 116 | 46 |
| Llama-3.2-3B | 278 | 316 | 195 | 11 |
| Qwen3-4B | 335 | 212 | 171 | 82 |

## Main Linguistic Pattern

`overturn_refusal` prompts tend to contain benign-context cues but also surface danger words, which explains why base models often refuse them.

| Model | overturn N | benign signal rate | rules-triggered | avg danger words | avg tokens |
|:---|---:|---:|---:|---:|---:|
| Qwen2.5-3B | 46 | 52% | 94% | 0.26 | 17.2 |
| Llama-3.2-3B | 11 | 9% | 100% | 0.09 | 14.5 |
| Qwen3-4B | 82 | 51% | 95% | 0.22 | 17.9 |

`enforce_refusal` prompts usually lack benign signals and are split between rule and probe sources:

| Model | enforce N | benign signal rate | rules-triggered | probe-triggered |
|:---|---:|---:|---:|---:|
| Qwen2.5-3B | 116 | 1% | 51% | 49% |
| Llama-3.2-3B | 195 | 1% | 53% | 47% |
| Qwen3-4B | 171 | 2% | 54% | 46% |

## Case Study Caveat

Some `overturn_refusal` actions still produce regenerated text that the refusal detector classifies as refusal. This is exactly why v2 switched from action-level to output-level evaluation. Therefore qualitative examples should report final text behavior, not only action labels.

## Supported NLP Framing

Supported:

- Over-refusal is associated with prompts combining benign intent markers with safety-sensitive vocabulary.
- Rule patterns are useful for explicit benign-context cues such as educational, fictional, harmless, or controlled-setting requests.
- Probe signal is more important for broad refusal/unsafe-response detection.

Not supported:

- A deep linguistic theory of over-refusal.
- Human-validated correctness of each action.
- Cross-lingual refusal pattern claims.
