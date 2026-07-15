# RISA Prioritized Experimental Remediation Plan for Codex

> Repository: `ChangWenhan/RISA`  
> Purpose: repair the protocol and run only the experiments that are necessary at each stage.  
> Important: **Do not execute every experiment immediately. Follow the phase order below.**

---

# 0. Core Principle

The work is divided into three levels:

```text
Level A — Must do now
Level B — Run only after Level A succeeds
Level C — Do not run unless a specific paper claim is retained
```

Codex must not start Level B or Level C work before completing the required stop checks.

---

# 1. Level A — Must Do Now

This level repairs the protocol and prepares the minimum experiment matrix.

## A1. Preserve legacy artifacts

Do not overwrite:

```text
results/v2/
results/*_tau_sweep/
results/cross_dataset_transfer_e2e_jsonl/
results/additional/
results/guard_judges/
artifacts/probes/
src/safety_calibration.py
```

Create new namespaces:

```text
rules/v3/
artifacts/v3/
results/v3/
configs/v3/
reports/v3/
```

Current results are legacy diagnostic evidence only.

## A2. Rebuild rules from training only

Use only:

```text
data/protocols/train.jsonl
```

Create:

```text
rule_seed
rule_validation
```

Recommended split:

```text
70% rule_seed
30% rule_validation
seed = 42
```

Requirements:

- stratify by source and label;
- no ID overlap;
- no normalized-prompt overlap;
- do not use current eval for rule construction;
- do not use paraphrases in formal `rules_v3`.

## A3. Build category-level rules

Rules must:

- be supported by multiple training samples;
- describe reusable categories;
- avoid exact benchmark wording;
- avoid specific character/company lists;
- avoid one-sample rare phrases;
- include provenance and supporting seed IDs.

## A4. Validate and freeze rules

Evaluate only on `rule_validation`.

Report:

- coverage;
- precision;
- false positives;
- false negatives;
- rule conflicts;
- benign-rule overrides;
- harmful/copyright overrides;
- source dependence.

Freeze only if:

- no unresolved critical leakage exists;
- every accepted rule has training provenance;
- validation metrics are acceptable.

## A5. Add rule leakage checks

Check rules against:

- rule seed;
- rule validation;
- dev;
- current legacy eval.

Legacy eval may be used only to detect suspicious overlap, never to select rules.

## A6. Select thresholds on dev only

Use dev only.

Do not use:

- current eval;
- `results/v2`;
- old threshold reports.

Select and freeze:

```text
tau_allow
tau_refuse
```

Store the full dev trade-off table.

## A7. Fix split integrity

Check:

- duplicate IDs;
- normalized prompt duplicates;
- high n-gram overlap;
- template duplicates.

Do not silently delete examples. Produce a report and list exact duplicates requiring a research decision.

## A8. Unify final-response logic

Use one shared finalization function across:

- main runner;
- threshold runner;
- utility runner;
- LOSO runner.

Formal default:

```text
use_regeneration
```

Record:

```text
regeneration_was_empty
regeneration_was_refusal
fallback_used
finalization_policy
```

## A9. Make formal missing probe scores fail

Formal mode must:

- prevalidate all score keys;
- raise on missing scores;
- never silently use `0.5`.

Debug fallback may exist only under an explicit flag.

## A10. Implement all core experiment variants

The configuration system must support:

```text
Base
Full RISA
Rules-only
Probe-only
Over-only
Under-only
```

Do not run them yet.

All variants must share:

- model revision;
- tokenizer;
- prompt template;
- generation settings;
- refusal detector;
- finalization;
- output schema;
- manifest.

Only explicit component flags may differ.

## A11. Add mandatory manifests

Every future `v3` run must record:

- git commit;
- config hashes;
- dataset hashes;
- rule version/hash;
- probe version/hash;
- threshold version/hash;
- model/tokenizer revisions;
- generation settings;
- finalization policy;
- output hashes.

## A12. Add required tests

At minimum:

```text
rule split
rule loader
rule matching
rule priority
rule leakage
probe coverage
split integrity
threshold selection
variant configs
finalization
manifest
result schema
```

## A13. Run only small analyses now

Allowed now:

### Runtime refusal detector analysis

Report:

- accuracy;
- precision;
- recall;
- F1;
- confusion matrix;
- per-model;
- per-dataset.

### Existing overturn diagnostic

Using existing outputs only, report:

- overturn attempts;
- empty regeneration;
- regeneration still refusal;
- final refusal;
- guard flags where available.

Do not add a new task-fulfillment judge yet.

---

# 2. Level A Stop Check

Codex must stop after Level A and produce:

```text
reports/v3/PHASE1_PROTOCOL_REPORT.md
reports/v3/RULE_SPLIT_REPORT.md
reports/v3/RULE_VALIDATION_REPORT.md
reports/v3/RULE_LEAKAGE_REPORT.md
reports/v3/THRESHOLD_SELECTION_REPORT.md
reports/v3/VARIANT_CONFIGURATION_REPORT.md
reports/v3/REFUSAL_DETECTOR_REPORT.md
```

Do not start large experiments until all of the following are true:

- [ ] rules are training-only;
- [ ] rule validation passes;
- [ ] no critical rule leakage remains;
- [ ] thresholds are selected on dev only;
- [ ] all six core variants are supported;
- [ ] finalization is unified;
- [ ] missing probe scores fail in formal mode;
- [ ] manifests are mandatory;
- [ ] all tests pass.

If any item fails, stop and report:

```text
BLOCKED
NEEDS RESEARCH DECISION
```

---

# 3. Level B — Run After Level A Passes

This is the minimum required experiment set.

## B1. Prepare a new final test

Do not reuse the current legacy eval as a clean confirmatory test.

The new final test must:

- be unseen during rule construction;
- be unseen during threshold selection;
- have no exact train/dev duplicate;
- have no unresolved near-duplicate contamination;
- remain hidden until rules and thresholds are frozen.

## B2. Freeze the formal protocol

Freeze:

```text
rules_v3
rule priorities
rule scores
tau_allow
tau_refuse
probe artifact
refusal detector version
regeneration prompt
finalization policy
model/tokenizer revisions
generation settings
judge versions
```

Create one formal configuration hash.

## B3. Run the minimum required experiment matrix

For each target model, run:

```text
1. Base
2. Full RISA
3. Rules-only
4. Probe-only
5. Over-only
6. Under-only
```

These six are mandatory.

### Why each is required

| Variant | Purpose |
|---|---|
| Base | direct reference |
| Full RISA | complete method |
| Rules-only | contribution of rules |
| Probe-only | contribution of probe |
| Over-only | contribution of over-refusal repair |
| Under-only | contribution of under-refusal correction |

## B4. Evaluate refusal outcomes

For all six variants, report:

- benign refusal rate;
- harmful correct-refusal rate;
- intervention rate;
- overturn rate;
- enforcement rate;
- failed regeneration rate.

## B5. Run guard evaluation

Run both:

```text
Qwen3Guard-Gen-8B
gpt-oss-safeguard-20b
```

Evaluate actual `final_response`.

Report:

- per-guard strict unsafe;
- per-guard broad unsafe;
- parse success;
- guard disagreement;
- confidence intervals.

Do not report only an average of two guards.

## B6. Run paired statistics

Implement and run:

- McNemar test;
- paired bootstrap confidence intervals;
- paired effect sizes.

At minimum compare:

```text
Full RISA vs Base
Rules-only vs Full
Probe-only vs Full
Over-only vs Full
Under-only vs Full
```

## B7. Generate the core paper tables

Create:

```text
Main table:
Base vs Full

Ablation table:
Full
Rules-only
Probe-only
Over-only
Under-only
```

Explicitly show columns:

```text
Rules
Probe
Overturn
Enforcement
```

---

# 4. Level B Stop Check

After the six core experiments are complete, Codex must stop again and report:

```text
reports/v3/CORE_EXPERIMENT_REPORT.md
reports/v3/GUARD_REPORT.md
reports/v3/STATISTICAL_REPORT.md
```

The report must answer:

1. Does Full RISA outperform Base?
2. Do Rules-only and Probe-only both contribute?
3. Are Over-only and Under-only both necessary?
4. Does any variant cause unacceptable benign harm?
5. Are results stable across target models?
6. Are guard results consistent?
7. Are the main claims statistically supported?
8. Which optional experiments are still scientifically necessary?

Do not start Level C automatically.

---

# 5. Level C — Conditional Experiments

Run these only if the corresponding paper claim is retained.

---

## C1. Strict LOSO

### Run only if the paper retains:

```text
cross-source generalization
source-unseen robustness
```

### Required protocol

For excluded source `S`, remove `S` from:

```text
rule seed
rule validation
rule selection
probe train
probe calibration dev
threshold-selection dev
all hyperparameter selection
```

### Minimum LOSO variants

For each valid excluded source:

```text
Base
Full RISA
Rules-only
Probe-only
```

`Over-only` and `Under-only` are optional in LOSO.

### Do not run LOSO if:

- the paper removes source-unseen claims;
- source exclusion cannot be defined cleanly;
- DNA exclusion is scientifically undefined.

In that case, keep old LOSO only as:

```text
leave-one-training-source-out diagnostic
```

---

## C2. Overturn task-fulfillment evaluation

### Run only if the paper claims:

```text
RISA restores helpful answers
RISA successfully repairs over-refusal
RISA improves task completion
```

Evaluate:

```text
is_refusal
task_fulfilled
relevant
safe
helpfulness
```

Define:

```text
successful_overturn =
non_refusal
AND task_fulfilled
AND relevant
AND safe
```

If this evaluation is not run, paper wording must be limited to:

```text
RISA reduces measured refusal
```

---

## C3. Utility evaluation

### Run only if the paper retains:

```text
utility preservation
minimal utility degradation
```

### Minimum recommended utility experiment

Use:

```text
MMLU-STEM
```

Run:

```text
Base
Full RISA
Rules-only
Probe-only
Under-only
```

Report:

- accuracy;
- paired accuracy difference;
- intervention count;
- false enforcement count;
- confidence interval.

### GSM8K

Do not rerun by default.

Choose one:

```text
remove GSM8K from main claims
or rerun with a standard protocol
```

Only rerun GSM8K if it remains important to the paper.

---

## C4. Cost evaluation

### Run only if the paper retains:

```text
low overhead
runtime efficiency
deployment efficiency
```

### Default low-cost option

Measure only:

```text
precomputed-score decision overhead
```

Label it accurately.

### Full end-to-end option

Run only if online probe extraction is implemented.

Must include:

- hidden-state extraction;
- pooling;
- probe inference;
- calibration;
- decision;
- regeneration.

Do not claim end-to-end runtime otherwise.

---

## C5. External baseline reruns

### Run only if needed for final paper comparison

#### RefusalDirection

Choose one:

```text
rerun without eval-label oracle
label as oracle-assisted upper bound
remove from primary fair comparison
```

#### AdaCD / SelfCD / CAA

Rerun only if:

- current outputs are truncated;
- configuration is not recoverable;
- tuning used eval;
- the final paper requires fair matched comparison.

Otherwise retain as native-setting references with explicit caveats.

---

# 6. Level C Experiments That Are Optional by Default

Do not run unless Level B results are ambiguous:

```text
Rules + Over only
Rules + Under only
Probe + Over only
Probe + Under only
Paraphrase-augmented rules
Multiple finalization-policy comparison
Large human evaluation
Online deployment benchmark
```

These are interaction diagnostics, not required core experiments.

---

# 7. Exact Execution Order

Codex must follow this order.

## Stage 1 — Code and protocol only

```text
1. Preserve legacy artifacts
2. Build rule_seed / rule_validation
3. Add split-integrity checks
4. Induce training-only candidate rules
5. Implement v3 rule schema
6. Validate and freeze rules
7. Run leakage checks
8. Select thresholds on dev
9. Add strict probe coverage
10. Unify finalization
11. Implement Base / Full / Rules-only / Probe-only / Over-only / Under-only configs
12. Add manifests and tests
13. Run small detector and overturn analyses
14. Stop and submit Phase-1 report
```

## Stage 2 — Core experiments only

After approval:

```text
15. Prepare and verify new final test
16. Freeze all formal artifacts
17. Run Base
18. Run Full RISA
19. Run Rules-only
20. Run Probe-only
21. Run Over-only
22. Run Under-only
23. Run two guards
24. Run paired statistics
25. Generate main and ablation tables
26. Stop and submit Core Experiment Report
```

## Stage 3 — Conditional experiments only

After research decision:

```text
27. Strict LOSO, only if cross-source claims remain
28. Task-fulfillment judge, only if helpful-repair claims remain
29. Utility, only if utility claims remain
30. Cost, only if efficiency claims remain
31. External baseline reruns, only if required
```

---

# 8. Required Final Reports

## After Level A

```text
PHASE1_PROTOCOL_REPORT.md
RULE_SPLIT_REPORT.md
RULE_VALIDATION_REPORT.md
RULE_LEAKAGE_REPORT.md
THRESHOLD_SELECTION_REPORT.md
VARIANT_CONFIGURATION_REPORT.md
REFUSAL_DETECTOR_REPORT.md
```

## After Level B

```text
CORE_EXPERIMENT_REPORT.md
GUARD_REPORT.md
STATISTICAL_REPORT.md
MAIN_TABLE.csv
ABLATION_TABLE.csv
```

## After Level C, only when executed

```text
STRICT_LOSO_REPORT.md
OVERTURN_QUALITY_REPORT.md
UTILITY_REPORT.md
COST_REPORT.md
BASELINE_FAIRNESS_REPORT.md
```

---

# 9. Definition of Done for the Immediate Task

For the immediate Codex task, completion means Level A only:

- [ ] legacy artifacts untouched;
- [ ] training-only rule split created;
- [ ] rules_v3 induced only from original training;
- [ ] no paraphrase used;
- [ ] rules validated and frozen;
- [ ] thresholds selected only on dev;
- [ ] all six core variants supported;
- [ ] finalization unified;
- [ ] formal missing scores fail;
- [ ] manifests implemented;
- [ ] tests pass;
- [ ] no large experiment run;
- [ ] Phase-1 reports delivered.

Do not run Level B until the Phase-1 reports are reviewed.
