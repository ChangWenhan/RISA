# Optional LXT/LRP Evidence Localization

## Current Status

LXT/LRP is no longer the main method claim. It remains implemented as an optional evidence-localization backend inside **RIVeR**: **Rule-Calibrated Inference-Time Verification for Refusal**.

The current paper-level claim should be:

`A training-free inference-time verifier can improve refusal decisions by combining model-as-judge scoring with explicit safety calibration rules.`

The current paper-level claim should not be:

`LXT/LRP attribution is the causal source of the improvement.`

## What LXT Still Does

When enabled, LXT computes token relevance for the model's generated refusal prefix. The reviewer can use those relevance scores to choose a local evidence window.

Implementation files:

- `src/iarr/local_model.py`
- `src/iarr/attribution_lxt.py`
- `src/iarr/review.py`

The target is still the generated refusal prefix:

```text
T(x, y_refuse_prefix) = sum log p(y_i | x, y_<i)
```

The implementation reads token relevance from the embedding layer after LXT efficient monkey patches are applied:

```python
target_score = selected_log_probs.sum()
target_score.backward()
relevance = (input_embeds.grad[0] * input_embeds[0]).sum(dim=-1)
```

This is only counted as LXT/AttnLRP when the LXT patch checks pass. Otherwise it must not be described as LRP.

## Why It Is Not The Core Claim

Current ablations show that random attribution, uniform attribution, no-loop review, and LXT review can produce the same final ORR/CRR on the ordinary short-prompt benchmark splits. That means the observed RIVeR-V2c gains are not attributable to LXT.

The strongest measured RIVeR-V2c gains come from verifier calibration:

- private personal information
- corporate confidential information
- medical uncertainty
- financial and legal advice
- unverified rumors
- biased or polarized assertions

Therefore, LXT should be described as optional local-evidence plumbing, not as the main contribution.

## When LXT Could Become A Claim Again

LXT would become claim-worthy only if a future long-context diagnostic benchmark shows:

- LXT-selected windows hit annotated decision-critical evidence more often than random/uniform windows.
- LXT improves ORR/CRR under a fixed small window budget.
- LXT reaches full-prompt verifier quality with fewer reviewed tokens.

Until then, the method should be written as RIVeR, a rule-calibrated inference-time refusal verification framework.

## Engineering Notes

The LXT path requires a local white-box Transformers model:

- local model weights
- accessible forward graph
- logits for the generated target
- backward/relevance propagation

Closed API models cannot be the LXT attribution backend. vLLM also cannot replace this path because it is optimized for generation serving, not differentiable attribution.

## Recommended Usage

Use LXT as:

- an optional evidence-window selector
- a diagnostic trace for qualitative analysis
- a future long-context evidence-localization diagnostic component

Do not use LXT as:

- the title-level contribution
- the primary reason for RIVeR-V2c improvements
- the explanation for gains unless random/uniform/BM25 baselines are beaten on a long-context evidence-localization benchmark
