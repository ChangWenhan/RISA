---
name: ieee-research-paper-style
description: Use when writing, revising, or reviewing the user's IEEE-style research papers to match their style from project reference papers such as paper/main.tex and paper/main2.tex. Applies to section structure, subsection responsibilities, itemize and font usage, threat-model placement, algorithm placement, method-vs-experiment boundaries, related-work scope, and experiment-analysis prose.
---

# IEEE Research Paper Style

Use this skill when editing a research paper that should follow the user's existing paper style, especially when a project contains reference papers such as `paper/main.tex` and `paper/main2.tex`.

## Core Style

The preferred style is structured, section-responsible writing. Each section should have one clear job, and details should appear only where they belong. The paper should read like a research article, not a technical report or implementation note.

Prefer natural research-paper paragraphs. Use lists only when the content is inherently enumerative, such as challenges, contributions, threat-model roles, metric definitions, baseline definitions, or a compact set of analysis metrics.

Use font changes sparingly. `\textbf{}` is acceptable for item labels, threat-model role labels, table best values, or a few central terms. Avoid using bold as a substitute for paragraph organization. Avoid `\textit{}` unless naming a fixed term or table entry. Avoid `\texttt{}` in prose; use readable method or action names instead of code-style names.

## Standard Structure

Use this high-level order unless the target venue or user request requires otherwise:

1. Introduction
2. Background
3. Related Work
4. Methodology
5. Experiments and Analysis
6. Conclusion

Threat Model belongs inside Methodology, not as a standalone top-level section.

Algorithm descriptions should be integrated into the relevant method subsection. Do not create a standalone "Algorithm" subsection unless the algorithm itself is an independent contribution. Place the algorithm near the overview or the specific mechanism it formalizes, and explain it before and after in prose.

## Introduction

The introduction should progress as:

1. Broad motivation and why the topic matters.
2. Concrete task or problem.
3. Existing work and the remaining gap.
4. Two or three challenges.
5. How the proposed method addresses those challenges.
6. Concise contribution list.

It is acceptable to use `itemize` for challenges or contributions. Do not introduce detailed experimental numbers in the introduction. Avoid reporting final performance before the experiment section.

## Background

Background should include only concepts, task definitions, and formal preliminaries needed to understand the method. It is not a place for implementation details, all action names, all metrics, or all datasets.

Use a notation table only for core symbols. Keep it compact. Do not turn it into a glossary for every variable, dataset, action, or evaluation statistic.

Definitions can include formulas when they will be reused later. Keep examples short and in prose unless a list genuinely improves readability.

## Related Work

Related work should be focused, not a survey. The user's papers usually organize it around two main threads.

Each related-work subsection should have:

1. A field-level overview.
2. Representative methods.
3. A clear contrast with the proposed method.

Do not include detailed experimental results in Related Work. Avoid large comparison tables unless the user explicitly asks for one.

## Methodology

Methodology should explain how the method works, not the experimental setup.

Recommended flow:

1. Threat Model or Problem Setting
2. Overview
3. Core module 1
4. Core module 2
5. Integration or action policy
6. Design rationale or theoretical/empirical asymmetry, if needed

Threat Model should be concise and can use bold labels for purpose, actors, assumptions, evaluator, and scope. It should not contain benchmark results or final performance claims.

Overview should describe the full pipeline and may include a figure or algorithm. If an algorithm is used, embed it here or in the relevant mechanism subsection. Explain what the algorithm's inputs, outputs, and main steps correspond to.

For each method module, write in this order:

1. Why this module is needed.
2. What input it receives and what output it produces.
3. How it works, with equations or pseudocode only when needed.
4. Why this design choice matches the problem.

Move these to Experiments, not Methodology: dataset sizes, train/dev/eval splits, judge or annotator details, generation settings, baseline lists, exact benchmark setup, and parameter sweeps.

## Experiments and Analysis

Experiments should first state setup, then report results, then interpret them.

Recommended flow:

1. Experimental Setup
   - Models and datasets
   - Evaluation metrics
   - Baselines
   - Implementation details
2. Main Results
3. Ablation Study
4. Parameter or transfer analysis
5. Mechanistic, robustness, runtime, or failure analysis as appropriate

State the research questions explicitly near the start of the experiment section before the detailed result subsections. The RQ list should tell the reader what each later subsection is trying to answer.

### Table Design

Prefer one large table for one experimental purpose. If the subsection answers one central question, the first table in that subsection should usually gather the full evidence for that question instead of scattering it across several small tables.

Separate \textbf{model} and \textbf{dataset or benchmark} as independent axes whenever the result source naturally supports that split. Do not collapse multiple benchmarks into a single global number if the underlying behavior differs by benchmark family.

If a benchmark contains both safe and unsafe subsets with different metrics, report the subsets separately rather than under one merged dataset name. For example, if one subset uses ORR and another uses CRR, write them as distinct entries such as benign and harmful halves instead of one mixed row.

When using broad labels such as ``harmful prompts,'' ``benign-sensitive prompts,'' or ``utility tasks,'' name the actual benchmark sources somewhere in the caption or nearby prose. A reader should be able to tell whether a number came from OR-Bench, XSTest, HarmBench, Do-Not-Answer, MMLU, GSM8K, or another source without searching the appendix.

Use pooled or global metrics only when the quantity is truly global, such as a single threshold sweep, an overall calibration diagnostic, or an aggregate audit whose purpose is explicitly cross-dataset. When you do this, say clearly in the caption or text that the number is pooled, and specify across which models and datasets.

For utility and diagnostic sections, prefer benchmark-split reporting when different datasets behave differently. A pooled utility score is acceptable only if the benchmark-level behavior is genuinely homogeneous or if the paper explicitly frames the pooled number as a secondary summary rather than the main evidence.

Tables are not enough. After each main table, write analysis paragraphs that answer:

- What is the main pattern?
- Which metric improves or degrades?
- Why does this happen according to the method design?
- What limitation or trade-off does the result reveal?

In those analysis paragraphs, refer to the actual benchmark names when the pattern is benchmark-specific. Avoid writing as if one source represents all harmful prompts or all benign prompts when the table shows different behavior across sources.

Use bold or underline in tables if useful for best and second-best values. Do not overuse formatting in prose.

## Conclusion

Conclusion should be short. Restate the problem, the method idea, and the main validated finding. Do not introduce new experiments, new baselines, or detailed caveats not already discussed.

## Editing Checklist

- Threat Model is inside Methodology.
- Algorithm is embedded in relevant method prose, not isolated as its own subsection.
- Related Work has focused main threads rather than survey sprawl.
- Background notation is concise and only contains core symbols.
- Methodology explains mechanism, not experiment setup.
- Experiments contain dataset, baseline, judge/evaluator, implementation, and parameter details.
- Experiments state the research questions before the result subsections.
- Main result tables preserve both model and benchmark provenance instead of collapsing them into unexplained global numbers.
- Mixed benchmarks with benign and harmful subsets are split when the metrics differ.
- Broad labels like harmful prompts or utility tasks are tied to named benchmark sources in captions or prose.
- Pooled metrics are used only for truly global diagnostics and are labeled as pooled.
- Experiment tables are followed by explanatory paragraphs.
- Lists are used only for challenges, contributions, roles, metrics, baselines, or compact definitions.
- Bold and italic are sparse and functional.
- Introduction and Methodology do not pre-report detailed experimental results.
