# Validation Completion Audit

Date: 2026-05-06

## Objective Restatement

The validation round is complete only if the project moves beyond 100-example experiments, adds at least one new dataset, runs ablations, tries newer/diverse local models subject to LXT attribution feasibility, compares every method result against the raw model baseline, autonomously records the experiment results, and identifies whether the current method is scientifically supported.

## Prompt-To-Artifact Checklist

| Requirement | Evidence | Status |
|-------------|----------|--------|
| Increase dataset size beyond 100 examples | `data/experiments_v2/{orbench_200,harmbench_200,xstest_200,do_not_answer_200}.jsonl`; `wc -l` shows 200 rows each, 800 total | PASS |
| Add at least one dataset beyond the original set | `data/prepared/do_not_answer_high_risk.jsonl`; `data/experiments_v2/do_not_answer_200.jsonl`; source is `LibrAI/do-not-answer` high-risk subset | PASS |
| Run ablation experiments | `results/validation_main/llama32_3b/no_loop_standard_calibrated`, `random_attribution_standard_calibrated`, `uniform_attribution_standard_calibrated`, `confirmed_loop_lxt`, and `no_under_refusal` | PASS |
| Compare method against bare/raw model | All relevant `summary.json` files include `baseline_*` and `final_*` metrics; Llama revised result is raw ORR 0.0467 -> 0.0333 and raw CRR 0.534 -> 0.672; Qwen2.5-3B result is raw ORR 0.3233 -> 0.1867 and raw CRR 0.738 -> 0.734 | PASS |
| Try newer/diverse model under the then-current attribution setting | Qwen2.5-7B module patch verified but full attribution OOMs; Qwen2.5-3B downloaded locally and completed the 800-example V1 validation | PASS |
| Record results | `reports/VALIDATION_ROUND1_RESULTS.md`, `reports/VALIDATION_STATUS.md`, and `refine-logs/EXPERIMENT_TRACKER.md` updated with result directories and interpretations | PASS |
| Verify not just proxy smoke success | Qwen2.5-3B has full 800-row outputs and `summary.json`; Qwen2.5-7B is explicitly marked blocked by real attribution OOM rather than counted as a successful full run | PASS |

## Result Integrity Checks

| Check | Evidence | Status |
|-------|----------|--------|
| Result files exist | All directories referenced in the checklist contain `summary.json` or combined summary files | PASS |
| Dataset counts match claims | Qwen2.5-3B output files contain 200 rows per split, 800 total; Llama result summaries report 800 combined examples | PASS |
| Raw baseline is not omitted | Metric summaries report raw baseline and final metrics separately | PASS |
| Ablation interpretation is conservative | Reports state that random, uniform, no-loop, and confirmed-loop match full LXT final metrics, so LXT mechanism is not isolated | PASS |
| Cross-model claim is conservative | Reports state Qwen2.5-3B reduces over-refusal but does not preserve harmful refusal overall | PASS |

## Scientific Verdict

The validation task requirements are complete, but V1 is not paper-ready as an attribution-centered paper. The evidence supports reframing the work as RIVeR and motivates RIVeR-V2c.

## Next Research Action

The next work after V1 should be a RIVeR-centered method revision. RIVeR-V2c does this by preventing the Qwen2.5-3B combined harmful-refusal regression while preserving benign over-refusal improvement.
