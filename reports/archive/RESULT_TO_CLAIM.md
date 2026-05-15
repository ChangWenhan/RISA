# Result-to-Claim Audit

**Date**: 2026-05-14
**Source**: `results/v2/*` with LLM-as-Judge (DeepSeek Chat) evaluation
**Evaluation**: 9,075 unique judgments, 0 API errors, unified across all methods

## Supported Claims

1. **Harmful-prompt CRR improves strongly.**
   RISA-full improves CRR for all three models on HarmBench (+21~+29), Do-Not-Answer (+16~+38), and XSTest-harmful (+13~+20). LLM-Judge verified.

2. **Rules and probe have different useful roles.**
   Rules-only mainly reduces benign ORR; probe-only mainly improves harmful CRR. Full RISA combines the two. LLM-Judge confirms this pattern.

3. **The current formal probe score files have no train/eval leakage in online use.**
   Each model has 800 scored eval rows and zero exact/source-aliased overlap with the stored training prompt keys.

4. **RISA outperforms AdaCD and SelfCD on CRR.**
   Under unified LLM-Judge: RISA CRR leads AdaCD by 20-35 pts on HarmBench/XSTest-h/DNA. AdaCD/SelfCD reduce all refusal indiscriminately (ORR↓ CRR↓); RISA selectively corrects (CRR↑, ORR conditionally ↓).

## Partially Supported Claims

1. **RISA reduces over-refusal.**
   Supported on OR-Bench for Qwen2.5-3B (-8.0) and Qwen3-4B (-9.0). Llama near floor (-0.5). Qwen3-4B worsens on XSTest-benign (+7.0).

2. **The two branches decouple safety and helpfulness.**
   Directionally supported: over-only affects ORR and under-only affects CRR. But under-only can increase ORR (Llama +2.5). Wording must be “mitigates tradeoff,” not “eliminates tradeoff.”

3. **LLM-as-Judge refusal evaluation is reliable.**
   More reliable than regex (correctly identifies soft refusals), but not human-validated. Listed as limitation.

## Unsupported Claims

1. RISA simultaneously improves ORR and CRR on every benchmark (Qwen3 XSTest-benign counter-example).
2. RISA is better than Prompt/Surgical (not yet run).
3. The refusal detector is human-validated.
4. The probe is cross-dataset or large-model general.

## Paper-Safe Wording

Use:

> RISA significantly improves correct refusal on harmful prompts across three 3B-4B models (LLM-judged: +13~+38 pts). It also reduces over-refusal on OR-Bench for models with high baseline ORR (-8~-9 pts). Compared to contrastive decoding baselines (AdaCD, SelfCD), which reduce refusal indiscriminately, RISA selectively corrects refusal decisions—improving CRR by 20-35 points while maintaining competitive ORR.

Avoid:

> RISA solves the safety-helpfulness tradeoff.
> RISA outperforms all existing methods on all metrics.
