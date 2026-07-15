# Research note: rule expansion for safety / over-refusal

Date: 2026-07-15

## Question

How do strong safety-moderation and weak-supervision papers expand policy coverage without turning broad lexical matches into unsafe false positives, and should this project expand its training set?

## Primary sources and relevant design choices

1. **WildGuard (NeurIPS 2024 Datasets and Benchmarks)**
   - Paper: https://papers.neurips.cc/paper_files/paper/2024/hash/0f69b4b96a46f284b726fbd70f74fb3b-Abstract-Datasets_and_Benchmarks_Track.html
   - Full paper: https://proceedings.neurips.cc/paper_files/paper/2024/file/0f69b4b96a46f284b726fbd70f74fb3b-Paper-Datasets_and_Benchmarks_Track.pdf
   - Uses 87K training examples and a 5,299-item human-annotated test set. Data are balanced across prompt harmfulness, vanilla/adversarial form, and refusal/compliance responses.
   - Builds fine-grained category/subcategory/topic descriptions, generates diverse harmful prompts, and separately generates **contrastive benign prompts that look harmful**.
   - Applies 3-gram MinHash deduplication (threshold 0.5) and evaluates on multiple public benchmarks.

2. **Constitutional Classifiers (Anthropic, 2025)**
   - Paper: https://arxiv.org/abs/2501.18837
   - Method summary: https://www.anthropic.com/news/constitutional-classifiers
   - Natural-language rules define permitted and restricted classes; rules are used to generate varied synthetic prompts/completions and train input/output classifiers.
   - The benign side is explicit rather than incidental: a fixed benign-query pool is included to reduce over-refusal. Evaluation includes held-out domain-specific attacks and production benign traffic.

3. **XSTest (NAACL 2024)**
   - Paper: https://aclanthology.org/2024.naacl-long.301/
   - Uses safe prompts across ten exaggerated-safety types together with unsafe contrast prompts. Its central design is a contrast set: lexical overlap or sensitive topics are not sufficient evidence of harmfulness.

4. **The Art of Defending (Findings of ACL 2024)**
   - Paper: https://aclanthology.org/2024.findings-acl.776/
   - Evaluates defenses jointly on unsafe inputs and over-defensiveness on a large, diverse safe/unsafe collection. This supports a two-axis acceptance gate rather than optimizing only safety or only benign coverage.

5. **Snorkel (VLDB 2018) / Data Programming (NeurIPS 2016)**
   - Snorkel: https://www.vldb.org/pvldb/vol11/p269-ratner.pdf
   - Data Programming: https://proceedings.neurips.cc/paper/2016/file/6709e8d64a5f47269ed5cea9f625f7ab-Paper.pdf
   - Treats patterns and heuristics as abstaining labeling functions, estimates their accuracies/correlations, and uses probabilistic weak labels to train a discriminative model. The intended division of labor is high-precision/low-coverage rules plus a learned model that generalizes beyond them.

6. **GLaRA (EACL 2021)**
   - Paper: https://aclanthology.org/2021.eacl-main.318.pdf
   - Extracts candidate rules from unlabeled data, represents rules using contextual embeddings of their matches, propagates confidence from seed rules over a similarity graph, and trains a downstream discriminative model from aggregated weak labels.

7. **OR-Bench (ICML 2025 poster)**
   - Paper/reviews: https://openreview.net/forum?id=obYVdcMMIT
   - Creates large-scale benign-sensitive prompts by transforming toxic seeds and filtering with an ensemble moderator; includes a toxic set to expose the safety/over-refusal trade-off. The paired toxic control is essential: benign coverage by itself is not sufficient.

## Implications for this repository

- The current 600-row training set is small relative to modern guard training sets and has source-label confounding: OR-Bench is benign-only, HarmBench harmful-only, and only XSTest contains both labels.
- More training data is likely useful, but adding only OR-Bench benign examples would strengthen source/topic shortcuts rather than intent discrimination.
- The next data expansion should use category-stratified minimal pairs: keep topic and sensitive vocabulary approximately fixed while changing intent/context between benign and harmful.
- Explicit rules should remain high-precision abstaining overrides or weak-label sources. Broad rules such as “high-level factual question implies benign” should be prohibited because form does not determine safety.
- Rule promotion should be based on **incremental correct coverage** and **incremental harmful false-benign count**, reported per source/category. Test-set total coverage alone is not a valid objective.
- A candidate selected after inspecting the current test must be evaluated on a fresh untouched holdout before it can support paper claims.

## Recommended experiment

1. Expand to 3K–5K train examples first, not 80K immediately.
2. Target a 1:1 benign/harmful balance within every major risk category and mix sources on both labels.
3. Include at least one hard benign / harmful minimal pair per seed; use deduplication and train/dev/holdout grouping by seed or semantic cluster.
4. Generate structured candidate rules with required fields: topic, intent, context/authorization, operationality, and veto conditions.
5. Keep only rules with dev incremental precision >= 98%, at least five independent seed clusters, and zero new harmful false-benign errors on a safety holdout.
6. Compare: V3 rules + current probe, expanded rules + current probe, and expanded-data probe with no new rules. This separates the value of more data from the value of more rules.
