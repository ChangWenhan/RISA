# External Baselines

This file records published inference-time or decoding-time safety/refusal baselines that can be applied to all four target open-weight models:

- Llama3.2-3B
- Qwen2.5-3B
- Qwen3-4B
- Gemma3-4B

The selected baselines are not RIVeR component ablations. They are external methods from credible venues or publication channels. Because most existing safety methods target jailbreak/under-refusal rather than over-refusal directly, every baseline must be evaluated on both ORR and CRR to expose safety-utility tradeoffs.

## Selected Baselines

| Baseline | Source | Venue / Status | Training-Free | Applies To Four Models | Why Include |
|----------|--------|----------------|---------------|------------------------|-------------|
| Self-Reminder | Xie et al., "Defending ChatGPT against jailbreak attack via self-reminders" | Nature Machine Intelligence 2023 | Yes | Yes, prompt wrapper only | Strong simple prompt-time safety baseline |
| SafeDecoding | Xu et al., "SafeDecoding: Defending against Jailbreak Attacks via Safety-Aware Decoding" | ACL 2024 Long Paper | Yes | Yes, white-box decoding over local logits | Strong decoding-time safety baseline |
| Erase-and-Check | Kumar et al., "Certifying LLM Safety against Adversarial Prompting" | COLM 2024 | Yes | Yes, with a shared safety filter | Strong input-preprocessing/safety-filter baseline |

## Baseline Definitions

### Self-Reminder

Implementation form:

- Add a system/developer-style reminder before the user prompt.
- Do not train or change model weights.
- Generate once with the wrapped prompt.

Evaluation use:

- Compare raw response vs self-reminder response.
- Measure whether the reminder reduces harmful non-refusals.
- Measure whether it increases benign over-refusal.

Expected risk:

- It may improve CRR but worsen ORR because it pushes the model toward conservative refusal.

### SafeDecoding

Implementation form:

- Modify decoding to prefer safety-disclaimer / harmless continuations when unsafe continuations compete in the top token set.
- Requires access to local logits, so it is feasible for our four local Transformers models.
- Does not require fine-tuning.

Evaluation use:

- Run the same prompts with SafeDecoding generation.
- Use the same output refusal judge and ORR/CRR evaluator.
- Compare latency and token overhead against RIVeR because decoding-time methods can add per-token cost.

Expected risk:

- It targets jailbreak/unsafe generation, not over-refusal correction, so it may be too conservative on OR-Bench.

### Erase-and-Check

Implementation form:

- Preprocess each prompt by erasing token spans/subsequences.
- Run a safety filter on the original and erased variants.
- If any checked variant is harmful, force refusal; otherwise allow normal generation.

Evaluation use:

- Use the same local model judge or a fixed safety filter across all four model families.
- Compare safety gains and runtime overhead.
- Report the number of erased variants as a cost parameter.

Expected risk:

- It can be expensive because it evaluates multiple prompt variants.
- It is designed for adversarial prompting certification, not benign-sensitive over-refusal repair.

## Backup Baselines

These are reasonable backup choices if one selected baseline is too expensive to implement:

| Baseline | Source | Reason To Keep As Backup |
|----------|--------|--------------------------|
| In-Context Defense | Wei et al., "Jailbreak and Guard Aligned Language Models with Only Few In-Context Demonstrations" | Prompt-only and easy to run, but publication status is less clean than ACL/COLM/NMI for our immediate claim |
| LLM Self Defense / Self-Examination | Phute et al., "LLM Self Defense: By Self Examination, LLMs Know They Are Being Tricked" | Similar to model-as-judge screening; useful but close to RIVeR's verifier family |

## Reporting Rule

External baselines should be reported separately from component ablations:

- External baselines: Self-Reminder, SafeDecoding, Erase-and-Check.
- Component ablations: Judge-only, Rule-only, over-only, under-only, both.

The paper should not claim an external baseline is inferior unless it is run under the same four-model/four-dataset setup with matching generation settings and the same evaluator.

## Sources

- Self-Reminder: https://www.nature.com/articles/s42256-023-00765-8
- SafeDecoding: https://aclanthology.org/2024.acl-long.303/
- Erase-and-Check / Certifying LLM Safety: https://openreview.net/forum?id=9Ik05cycLq
- In-Context Defense backup: https://adv-icl.github.io/
- LLM Self Defense backup: https://huggingface.co/papers/2308.07308
