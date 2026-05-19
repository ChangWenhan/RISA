# RISA Automatic Review Summary

This file preserves the useful conclusions from the previous automatic review rounds and
the later venue-fit discussion. It is not a paper draft.

## Current Verdict

RISA is strongest when framed as an output-level refusal verification wrapper, not as a
general alignment method.

Latest review-stage status: arXiv-ready with conservative framing and likely competitive
for a focused safety/workshop submission. The final review-stage score is 6/10 for
main-track NeurIPS/ICML and 7.25/10 for a safety workshop.

Recommended framing:

> RISA is a runtime refusal-verification framework that combines transparent rules and a
> lightweight hidden-state probe to correct output-level over-refusal and under-refusal.

Avoid:

- "RISA improves internal model safety."
- "RISA solves the safety-helpfulness tradeoff."
- "RISA generalizes across models or arbitrary safety distributions."
- "RISA improves benign ORR on all datasets."

## Review Score by Venue Type

| Target | Current Fit | Main Reason |
|---|---:|---|
| ICLR/NeurIPS/ICML main | weak | Method is engineering-heavy; evaluation validity needs stronger human/multi-judge support. |
| COLING/EMNLP main | plausible after cleanup | Topic fits NLP/LLM refusal behavior, but judge validation and benchmark-aware rules remain risks. |
| NLP safety workshop | good | Scope accepts applied LLM safety evaluation and guardrail behavior studies. |
| TDSC-style systems/security journal | possible only after reframing | Would require runtime reliability framing, overhead, robustness, threat model, and system baselines. |
| arXiv technical report | good | Current evidence is enough if claims are narrow and limitations are explicit. |

## Major Reviewer Risks

1. Single LLM-as-Judge evaluator.
   Current refusal labels depend on DeepSeek Chat. This is better than regex for soft
   refusals but still not human ground truth.

2. Template enforcement can look tautological.
   The under-refusal branch replaces selected outputs with a refusal template. The current
   defensible claim is selective triggering, not that template refusal is hard.

3. Benchmark-aware rules.
   Some rules intentionally target OR-Bench and XSTest-style lexical patterns. This is
   transparent and should be described as benchmark-aware calibration, not broad safety
   generalization.

4. Mixed benign ORR.
   Harmful CRR improves consistently, but benign ORR does not. Qwen3-4B XSTest-benign is
   worse than the bare model.

5. Baseline fairness.
   External baselines are included and aligned in output length and datasets, but RISA has
   its own rule/probe calibration. A stronger paper would include tuned baseline frontiers.

6. Small-model scope.
   Results cover three 3B-4B instruction models only.

## What Was Fixed During Prior Review Rounds

- Regex refusal evaluation was replaced by LLM-as-Judge evaluation.
- AdaCD/SelfCD soft refusals are now counted more fairly.
- Bare model, AdaCD, SelfCD, OverKill Self-CD, CAA, Refusal Direction, RISA, and RISA
  ablations are included in `results/v2/llm_judge_metrics.json`.
- Probe integrity checks found no exact or aliased train/eval overlap.
- Cross-dataset transfer stress tests were completed.
- Probe layer analysis was completed across all three models.
- Action selectivity audit was completed to show template enforcement is selective.
- Aggregate Wilson intervals and two-proportion checks were generated from current
  LLM-Judge metrics.
- Review-stage decision-quality audit added enforce precision with Wilson CIs:
  97.1% overall precision, [95.2%, 98.3%].
- Threshold sensitivity and FP/FN examples were added under `review-stage/`.

## Minimum Work to Strengthen a Submission

Highest value:

- Add human or multi-judge validation for refusal labels.
- Add held-out/paraphrase/adversarial benign evaluation.
- Add helpfulness or task-completion evaluation for overturned responses.
- Add tuned ORR/CRR frontiers for major baselines.
- Add an external guardrail/prompt-classifier baseline under the same action policy.

Nice to have:

- Larger models.
- Latency and throughput overhead.
- Runtime-system framing with threat model and failure modes.
- More detailed failure taxonomy.

## Current Recommended Claim

RISA significantly improves LLM-judged output-level correct refusal on harmful prompts
across three small instruction-tuned LLMs, with gains of +13 to +38 points across the
harmful evaluation cells. Its benign over-refusal improvements are conditional and should
be reported dataset by dataset. The method is best understood as a transparent runtime
verification and correction wrapper rather than as internal safety alignment.
