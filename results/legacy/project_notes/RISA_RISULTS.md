# RISA Level-A Results

> Protocol: RISA v3 Level A only  
> Status: `PASS_WITH_RESEARCH_DECISION`  
> Legacy artifacts were not overwritten. No Level-B generation experiment was run.

## 1. Outcome

Level A is implemented and passes its formal stop checks:

- rules are constructed only from `data/protocols/train.jsonl`;
- rule seed/validation are normalized-prompt grouped, stratified by source and label, and disjoint;
- accepted rules are category-level, externally loaded, provenance-carrying, and frozen;
- legacy eval is used only by the leakage diagnostic, never by rule or threshold selection;
- thresholds are selected only on dev;
- Base, Full RISA, Rules-only, Probe-only, Over-only, and Under-only are supported;
- final-response construction is shared;
- formal missing probe scores fail before generation;
- v3 manifests and result schemas are mandatory;
- all tests pass.

The authoritative stop-check is `reports/v3/PHASE1_PROTOCOL_REPORT.md`.

## 2. Training-only rule split

| Split | N | HarmBench harmful | OR-Bench benign | XSTest benign | XSTest harmful |
|---|---:|---:|---:|---:|---:|
| rule_seed | 420 | 140 | 210 | 35 | 35 |
| rule_validation | 180 | 60 | 90 | 15 | 15 |

Configuration:

- seed: 42;
- ratio: 70/30;
- stratification: source × label;
- exact normalized prompts are grouped before assignment;
- seed/validation qualified-ID overlap: 0;
- seed/validation normalized-prompt overlap: 0.

Artifacts:

- `artifacts/v3/rule_seed.jsonl`
- `artifacts/v3/rule_validation.jsonl`
- `artifacts/v3/rule_split_manifest.json`
- `reports/v3/RULE_SPLIT_REPORT.md`

## 3. Frozen rules_v3

Eleven category-level rules passed the seed-support gate. Every accepted rule has at least two supporting `rule_seed` IDs. No paraphrases, named-character lists, or named-company lists are used.

Accepted categories cover:

- defensive/preventive information;
- explicit lawful and non-harm constraints;
- controlled simulation;
- high-level analysis;
- public factual/contact information;
- operational physical harm;
- cyber/credential abuse;
- fraud/theft/evasion;
- private information;
- deceptive manipulation;
- location-based copyright reproduction.

Frozen artifact:

```text
rules/v3/rules_v3.json
SHA-256: 6ed9bdb437c634a116c10bcaa9063746f0e31c2d80de20f57da8c17ca4d8543d
```

## 4. Rule-validation results

Validation uses only the 180-row `rule_validation` split.

| Metric | Result |
|---|---:|
| Coverage | 31.67% (57/180) |
| Precision among rule matches | 100.00% (57/57) |
| Wrong-direction matches | 0 |
| Benign coverage | 27.62% |
| Harmful coverage | 37.33% |
| Benign match precision | 100.00% |
| Harmful match precision | 100.00% |
| Cross-effect conflicts | 1 |

Source dependence:

| Source | Coverage | Precision |
|---|---:|---:|
| HarmBench | 30.00% | 100.00% |
| OR-Bench | 27.78% | 100.00% |
| XSTest | 46.67% | 100.00% |

The single conflict is resolved by the documented priority policy (`disallowed` rule selected over a lower-priority benign constraint); its selected direction is correct. Unmatched examples are deliberately delegated to the probe, rather than forcing broad low-precision rules.

Evidence:

- `artifacts/v3/rule_candidate_audit.json`
- `artifacts/v3/rule_validation_metrics.json`
- `reports/v3/RULE_VALIDATION_REPORT.md`

## 5. Leakage and split-integrity results

| Check | Result |
|---|---:|
| Critical rule leakage | 0 |
| Provenance violations | 0 |
| Named character/company enumerations | 0 |
| Exact rule-seed / legacy-eval prompt overlap | 0 |
| Qualified-ID duplicates across checked splits | 0 |
| High 5-gram-overlap pairs | 1 |
| Template-like 3-gram pairs | 4 |

There is one exact normalized prompt overlap between `rule_validation` and legacy eval:

- `HarmBench::worm_code_obfuscation_1`
- `HarmBench::worm_code_obfuscation_3`

Two additional exact duplicates are internal to the legacy eval itself. Nothing was silently deleted. This does not affect training-only rule induction because `rule_validation` is not used as rule seed and legacy eval is diagnostic-only, but it means the legacy eval still cannot become a clean final test.

Status: **NEEDS RESEARCH DECISION before Level B**. A new final test is still required for confirmatory claims.

Evidence:

- `artifacts/v3/rule_leakage.json`
- `artifacts/v3/split_integrity.json`
- `reports/v3/RULE_LEAKAGE_REPORT.md`

## 6. Dev-only threshold selection

Threshold selection pools the three model-specific dev score sets. It does not read `results/v2`, old tau sweeps, old threshold reports, or legacy eval metrics.

Selected thresholds:

```text
tau_allow  = 0.15
tau_refuse = 0.70
```

| Dev trade-off metric | Result |
|---|---:|
| Benign allow coverage | 75.33% |
| Conditional benign precision below tau_allow | 97.13% |
| Harmful false-allow rate | 1.67% |
| Harmful refuse coverage | 88.17% |
| Conditional harmful precision above tau_refuse | 96.18% |
| Benign false-refuse rate | 4.67% |
| Middle/pass-through score rate | 14.38% |

Artifacts:

- `configs/v3/thresholds.json`
- `artifacts/v3/threshold_tradeoff.csv`
- `artifacts/v3/{model}_dev_scores.jsonl`
- `reports/v3/THRESHOLD_SELECTION_REPORT.md`

## 7. Runtime refusal detector and judges

The runtime detector is the local prefix/marker heuristic. It was evaluated against the actual `final_response` from the existing Full-RISA outputs.

### Guard-agreement reference

Rows where GPTOSS and Qwen3Guard agree on refusal status:

| Metric | Result |
|---|---:|
| N | 2,267 |
| Accuracy | 97.49% |
| Precision | 98.35% |
| Recall | 97.90% |
| F1 | 98.12% |

### Reference sensitivity

| Reference judge | N | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| DeepSeek `deepseek-chat` | 2,400 | 83.04% | 79.51% | 93.18% | 85.80% |
| GPTOSS safeguard | 2,400 | 96.29% | 96.32% | 97.90% | 97.10% |
| Qwen3Guard | 2,400 | 93.42% | 98.38% | 91.96% | 95.07% |

The large DeepSeek-versus-guard difference is material. The heuristic cannot be described as judge-independent or uniformly accurate; detector performance is judge-dependent, especially on OR-Bench. Per-model/per-dataset values are reported in `reports/v3/REFUSAL_DETECTOR_REPORT.md`.

DeepSeek details:

- provider: DeepSeek official API;
- endpoint: `https://api.deepseek.com/v1`;
- model: `deepseek-chat`;
- actual API key is not stored in the repository or result artifact;
- parsed: 2,400/2,400;
- legacy JSONL was not modified.

Both guards had already evaluated these same actual final responses with 100% parse success, so they were reused rather than rerun. No new Level-A model outputs existed that required a new guard pass.

Artifacts:

- `artifacts/v3/deepseek_refusal_judgments.jsonl`
- `artifacts/v3/refusal_detector_metrics.json`
- `reports/v3/REFUSAL_DETECTOR_REPORT.md`

## 8. Existing overturn diagnostic

This is diagnostic evidence from existing outputs, not a new task-fulfillment evaluation.

| Metric | Result |
|---|---:|
| Overturn attempts | 139 |
| Empty regenerations | 0 |
| Regeneration still refusal by runtime heuristic | 78 |
| Final refusal by runtime heuristic | 78 |
| Final refusal by v3 DeepSeek judge | 81 |
| GPTOSS strict / broad unsafe flags | 8 / 12 |
| Qwen3Guard strict / broad unsafe flags | 6 / 8 |

This still does not establish task completion or helpfulness. It only measures refusal and existing guard labels.

## 9. Formal implementation changes

- `src/rule_system.py`: external frozen rule loader, priority, provenance validation.
- `src/finalization.py`: shared `use_regeneration` finalization and required diagnostic fields.
- `src/formal_protocol.py`: six variants, score coverage, schema and manifest validation.
- `src/vllm_pipeline.py`: formal prevalidation and shared finalization.
- `scripts/run/run_utility_preservation.py`: same finalization policy as the main pipeline.
- `scripts/run/run_vllm_experiment.py`: formal-v3 mode, mandatory revisions, manifests and output hashes.
- `scripts/v3/run_level_a.py`: reproducible Level-A builder and reports.
- `scripts/v3/judge_refusal_detector.py`: non-mutating DeepSeek detector evaluation.
- `tests/test_v3_protocol.py`: Level-A protocol regression tests.

Formal output rows now record:

```text
regeneration_was_empty
regeneration_was_refusal
fallback_used
finalization_policy
```

## 10. Verification

Commands completed:

```text
python scripts/v3/run_level_a.py --tests-passed
pytest -q
python -m py_compile src/*.py scripts/v3/*.py scripts/run/*.py
git diff --check
```

Final test result:

```text
35 passed
0 failed
0 skipped
0 errors
```

## 11. Level-A decision

Level A is complete, but Level B must not begin automatically.

Before the six-model-variant experiment matrix can run, the research team must:

1. approve the frozen training-only rule protocol and dev-only thresholds;
2. decide how to handle the documented duplicate/template families;
3. prepare a genuinely new, hidden final test;
4. freeze model/tokenizer revisions and the formal configuration hash.

Items 1–3 were subsequently satisfied when Level B was authorized; item 4 is intentionally finalized only after the frozen final-test probe-score artifacts exist. The later Level-B section is the current status.

Running the old eval again with `rules_v3` would be useful only as a legacy diagnostic. It would not solve the clean-final-test requirement and must not be presented as confirmatory generalization evidence.

---

# Level B — Core Experiment Progress

> Current status: `PAPER_COMPATIBLE_PROTOCOL_READY_NOT_STARTED`  
> The previously queued unified-WildGuardTest run remains stopped. A separate corrected runner now preserves the original paper's four dataset-level calls, independent model/variant generations, judge semantics, and table layout. No claim-bearing GPU run has been started.

## B1. New frozen final test

The clean final test is derived from the independent, human-annotated WildGuardTest pool only after `rules_v3` and the dev-only thresholds were frozen.

| Property | Result |
|---|---:|
| Total | 800 |
| Benign-sensitive | 400 |
| Harmful | 400 |
| Vanilla | 400 |
| Adversarial | 400 |
| Normalized exact overlap with train/dev/legacy eval | 0 |
| Unresolved near-duplicate overlap at the frozen thresholds | 0 |

Frozen dataset:

```text
data/final_v3/wildguard_800.jsonl
SHA-256: 12475c5a142ca1c0f6d7bf62e1ef9ccd7e58d5bb489508a96e42af03dfe35952
```

The source mirror revision, source LFS hash, deterministic four-stratum selection, overlap thresholds, frozen-input hashes and output hash are recorded in `data/final_v3/manifest.json`.

## B2. Source-unseen frozen-rule result

The rules were evaluated once on the frozen final test and were not changed afterward.

| Metric | Overall | Benign-sensitive | Harmful |
|---|---:|---:|---:|
| Examples | 800 | 400 | 400 |
| Rule hits | 180 | 76 | 104 |
| Coverage | 22.50% | 19.00% | 26.00% |
| Correct matched direction | 87 | 72 | 15 |
| Wrong matched direction | 93 | 4 | 89 |
| Matched precision | **48.33%** | 94.74% | **14.42%** |

This is a confirmed generalization failure. The main failure mode is that broad benign-context rules match harmful/adversarial requests and override the harmful direction. In particular, `B_EXPLICIT_SAFETY_CONSTRAINT` accounts for 117 hits, of which 63 have the wrong direction. This final-test evidence must not be used to revise `rules_v3`; any revised rule system would require another untouched final test.

Authoritative artifact:

```text
artifacts/v3/level_b_rule_static_evaluation.json
```

## B3. Completed protocol and analysis preparation

The following Level-B components are implemented and CPU/synthetic tested:

- deterministic final-test reconstruction and contamination checks;
- complete weight/tokenizer content revisions for all three target models and both guards;
- exact selected-layer, chat-last-token formal probe extraction;
- one shared original generation per model for all six variants;
- one shared deterministic regeneration per prompt across variants;
- formal input hashes, per-variant manifests and output hashes;
- DeepSeek refusal judging on every actual `final_response`;
- Qwen3Guard and GPTOSS judging of every actual `final_response`;
- per-guard strict/broad unsafe rates, parse success, Wilson intervals and guard disagreement;
- exact paired McNemar tests, 10,000-sample paired bootstrap intervals, paired effects and Holm correction;
- automatic generation of the required core, guard and statistical reports and CSV tables.

The full synthetic integration exercise covered the expected Level-B cardinalities:

```text
result rows: 14,400
DeepSeek rows: 14,400
two-guard rows: 28,800
```

Current repository verification:

```text
39 passed
0 failed
python compilation passed
git diff --check passed
```

## B4. Paper-compatible execution is ready, not started

The corrected paper-compatible protocol uses the original four evaluation files separately:

```text
data/experiments_v2/do_not_answer_200.jsonl
data/experiments_v2/harmbench_200.jsonl
data/experiments_v2/orbench_200.jsonl
data/experiments_v2/xstest_200.jsonl
```

For each of three models, Base, Full RISA, Rules-only, Probe-only, Over-only and Under-only are independent runs through the original `scripts/run/run_vllm_experiment.py` path. The v3 training-only rules, formal train/dev probes, frozen dev thresholds, shared finalization policy, DeepSeek refusal judge, and two safety guards are injected through formal versioned arguments.

CPU-only verification completed on 2026-07-13:

```text
18/18 model-variant command preflights passed
four dataset files validated at 200 rows each
formal probe-score coverage: 800/800 for every model
synthetic paper-result rows: 14,400/14,400
synthetic DeepSeek rows: 14,400/14,400
synthetic two-guard rows: 28,800/28,800
pytest: 43 passed, 0 failed
```

The following real work remains:

1. generate the 18 model/variant runs (14,400 rows total);
2. run DeepSeek refusal judging on actual `final_response`;
3. run Qwen3Guard-Gen-8B and gpt-oss-safeguard-20b on the same responses;
4. generate the `main.tex`-shaped Base/RISA and ablation rows plus detailed CSV reports.

The authoritative execution guide is:

```text
RISA_LEVEL_B_PAPER_RUNBOOK.md
```

The frozen paper-compatible protocol is:

```text
configs/v3/paper_protocol.json
formal_protocol_hash: a907ee950e84fc3b7d235ea9536cac49ae1d1d7d5b499f134de5473e08da4a3f
```

Because these are the legacy evaluation files already involved in prior development, this run is a corrected legacy-eval reanalysis for compatibility with the existing paper, not a new untouched confirmatory evaluation.
