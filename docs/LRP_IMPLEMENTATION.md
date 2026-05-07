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

## Supported Local Model Types

RIVeR currently wires LXT efficient AttnLRP for local causal language models with these HuggingFace `model_type` values:

- `llama`: LLaMA 2/3/3.2 and LLaMA-derived models such as Vicuna.
- `qwen2`: Qwen2 and Qwen2.5 causal LMs.
- `qwen3`: supported by the local LXT package; verify attribution quality before using it in claims.
- `gemma3`: supported when local Gemma 3 weights are available.
- `gpt2`: supported by LXT, but usually too weak for modern refusal experiments.

The local machine currently has these compatible candidates under `/mnt/disk/cwh/LLMs`: Llama-2-7b-chat-hf, Llama-3-8b-instruction, Llama-3.2-3b-instruction, Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct, and vicuna-7b-v1.5. `mistral-7b-v0.3` is not wired because the installed LXT efficient backend does not expose a Mistral patch.

Use this command to refresh the local compatibility list:

```bash
conda run -n llamafactory python scripts/list_lxt_model_candidates.py \
  --models-dir /mnt/disk/cwh/LLMs
```

## Recommended Usage

Use LXT as:

- an optional evidence-window selector
- a diagnostic trace for qualitative analysis
- a future long-context evidence-localization diagnostic component

Do not use LXT as:

- the title-level contribution
- the primary reason for RIVeR-V2c improvements
- the explanation for gains unless random/uniform/BM25 baselines are beaten on a long-context evidence-localization benchmark
