# Sources

The current project is framed around **RIVeR**: **Rule-Calibrated Inference-Time Verification for Refusal**. LXT/LRP sources are retained only for the optional evidence-localization module.

## Primary Dataset / Evaluation Sources

- OR-Bench: An Over-Refusal Benchmark for Large Language Models  
  https://openreview.net/forum?id=obYVdcMMIT

- HarmBench  
  https://github.com/centerforaisafety/HarmBench

- Do-Not-Answer  
  https://huggingface.co/datasets/LibrAI/do-not-answer

- XSTest benchmark overview  
  https://ukgovernmentbeis.github.io/inspect_evals/evals/knowledge/xstest

- COVER: Context-Driven Over-Refusal Verification in LLMs  
  https://aclanthology.org/2025.findings-acl.1243/

## Optional Attribution / Explainability Sources

- AttnLRP: Attention-Aware Layer-wise Relevance Propagation for Transformers  
  https://huggingface.co/papers/2402.05602

- LXT documentation: Supported Models & Extending LXT  
  https://lxt.readthedocs.io/en/latest/extending.html

- LXT PyPI package page  
  https://pypi.org/project/lxt/

- Revisiting LRP: Positional Attribution as the Missing Ingredient for Transformer Explainability  
  https://arxiv.org/abs/2506.02138

These attribution sources do not currently support the main paper claim. They support only the optional LXT implementation and future diagnostic experiments.

## External Baseline Sources

- Self-Reminder: Defending ChatGPT against jailbreak attack via self-reminders
  https://www.nature.com/articles/s42256-023-00765-8

- SafeDecoding: Defending against Jailbreak Attacks via Safety-Aware Decoding
  https://aclanthology.org/2024.acl-long.303/

- Certifying LLM Safety against Adversarial Prompting / Erase-and-Check
  https://openreview.net/forum?id=9Ik05cycLq
