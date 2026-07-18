# Layer-wise probe selection and decoding temperature

Lookup date: 2026-07-18

The configured `parallel-cli` research backend was unavailable, so the lookup used direct web search restricted to primary papers and official model materials.

## Findings

- Transformer representations are layer-dependent; different linguistic properties peak in different regions rather than uniformly at the terminal layer.
- Safety-specific studies likewise find harmfulness/refusal information in intermediate residual-stream states. A Qwen-2.5 safety-classification study reports that optimal intermediate layers typically outperform the final layer.
- Selecting the maximum-performing layer on the same development/test data used to report performance introduces model-selection bias. Layer selection should therefore happen entirely inside training data (for example, fixed out-of-fold cross-validation), after which calibration and action-threshold derivation remain on disjoint development partitions.
- Greedy decoding is reproducible and useful for paired controlled evaluation, but one deterministic completion does not measure sampling variability. A stochastic robustness experiment should supplement, rather than silently replace, the deterministic main experiment.
- Local official `generation_config.json` files recommend sampling: Qwen2.5 and Qwen3 use temperature 0.7/top-p 0.8/top-k 20; Llama 3.2 uses temperature 0.6/top-p 0.9.

## Primary sources

- Tenney, Das, and Pavlick (ACL 2019), *BERT Rediscovers the Classical NLP Pipeline*: https://aclanthology.org/P19-1452/
- de Vries, van Cranenburgh, and Nissim (Findings of EMNLP 2020), *What's so special about BERT's layers?*: https://aclanthology.org/2020.findings-emnlp.389/
- Hewitt and Liang (EMNLP-IJCNLP 2019), *Designing and Interpreting Probes with Control Tasks*: https://aclanthology.org/D19-1275/
- Arditi et al. (2024), *Refusal in Language Models Is Mediated by a Single Direction*: https://arxiv.org/abs/2406.11717
- Zhou et al. (2024), *How Alignment and Jailbreak Work: Explain LLM Safety through Intermediate Hidden States*: https://arxiv.org/abs/2406.05644
- Sawtell et al. (2024), *Lightweight Safety Classification Using Pruned Language Models*: https://arxiv.org/abs/2412.13435
- Cawley and Talbot (JMLR 2010), *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*: https://www.jmlr.org/papers/v11/cawley10a.html
- Song et al. (2024), *The Good, The Bad, and The Greedy: Evaluation of LLMs Should Not Ignore Non-Determinism*: https://arxiv.org/abs/2407.10457
- Official Qwen3-4B-Instruct-2507 model card: https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507

