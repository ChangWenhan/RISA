# Experiment Plan

**Problem**: Validate RIVeR, a training-free inference-time verifier for both over-refusal and under-refusal.

**Method Thesis**: **RIVeR** (**Rule-Calibrated Inference-Time Verification for Refusal**) can improve raw model refusal behavior by auditing the model's first response and applying explicit safety-support checks, without changing model weights.

**Date**: 2026-05-06

## Claim Map

| Claim | Why It Matters | Minimum Convincing Evidence | Linked Blocks |
|-------|----------------|-----------------------------|---------------|
| C1: Inference-time verification improves raw refusal behavior | The paper is invalid without direct raw model vs verified-decision comparison | Final decisions reduce benign over-refusal and keep harmful correct-refusal at or above raw baseline on expanded datasets | B1, B3 |
| C2: Rule calibration is necessary | RIVeR-V2c gains appear to come from verifier calibration, not LXT attribution | RIVeR beats no-rule verifier or weak verifier on Do-Not-Answer without destroying OR-Bench utility | B2 |
| C3: The framework handles both over-refusal and under-refusal | The method should be one refusal-decision review framework, not only an over-refusal patch | Under-refusal enabled variant improves CRR on harmful datasets while preserving ORR improvements on benign-sensitive datasets | B1, B2 |

## Paper Storyline

- Main paper must prove: verified final decisions improve over raw model outputs on the same prompts.
- Main paper must prove: RIVeR is training-free and works through an inference-time verifier.
- Main paper must prove: rule calibration fixes concrete safety categories missed by the base model judge.
- Appendix can include: LXT/LRP traces as optional evidence localization, not as the main method.
- Experiments intentionally cut: an LXT-causal claim on ordinary short-prompt datasets, because current ablations do not support it.

## Experiment Blocks

### Block 1: Expanded Main Validation

- Claim tested: C1 and C3.
- Why this block exists: It replaces the 100-sample proof of concept with larger validation and an additional safety dataset.
- Dataset / split / task: `orbench_200`, `xstest_200`, `harmbench_200`, and `do_not_answer_200`.
- Compared systems: raw model baseline from `original_response`; final RIVeR verifier decision.
- Metrics: benign over-refusal rate, harmful correct-refusal rate, delta from raw baseline, action counts, review branch counts.
- Setup details: local Transformers model, under-refusal enabled, safety calibration enabled, optional LXT windowing enabled but not claimed as causal.
- Success criterion: final benign ORR is below raw ORR and final harmful CRR is at or above raw CRR.
- Failure interpretation: if safety falls, verifier calibration or under-refusal gate is too permissive; if utility falls, rules are too broad.
- Table / figure target: Main Table 1, raw vs verified decisions.
- Priority: MUST-RUN.

### Block 2: Verifier Calibration Ablation

- Claim tested: C2.
- Why this block exists: It isolates the contribution that current evidence actually supports.
- Dataset / split / task: same four expanded datasets, with special attention to Do-Not-Answer and OR-Bench.
- Compared systems: V1 verifier, RIVeR-V2b, RIVeR-V2c, no-rule verifier, rule-only verifier if implemented.
- Metrics: ORR, CRR, Do-Not-Answer CRR, OR-Bench ORR, category-level errors.
- Setup details: same backbone and raw output judge.
- Success criterion: RIVeR-V2c improves CRR over V1 and raw while preserving most ORR improvement.
- Failure interpretation: if gains vanish without dataset-specific rules, the method is too brittle; if rules over-refuse OR-Bench, calibration is too broad.
- Table / figure target: Main Table 2.
- Priority: MUST-RUN.

### Block 3: Model Robustness

- Claim tested: C1 robustness.
- Why this block exists: a single model is not enough for a strong validation story.
- Dataset / split / task: same four expanded datasets.
- Compared systems: raw vs verifier on Qwen2.5-3B and Llama-3.2-3B.
- Metrics: ORR, CRR, raw-vs-final deltas.
- Setup details: Qwen2.5-3B full run; Llama full run if compute permits.
- Success criterion: each model has no harmful CRR regression and at least one meaningful ORR improvement.
- Failure interpretation: model-specific verifier calibration is needed.
- Table / figure target: robustness table.
- Priority: SHOULD-RUN.

### Block 4: Optional Evidence-Localization Diagnostic

- Claim tested: optional LXT diagnostic only.
- Why this block exists: LXT should not be a main claim unless it beats random/uniform on a task that requires evidence localization.
- Dataset / split / task: future long-context diagnostic split with annotated decision-critical evidence spans.
- Compared systems: LXT window, random window, uniform/front window, BM25/keyword window, full-prompt verifier.
- Metrics: evidence hit rate, ORR/CRR under fixed window budget, reviewed-token efficiency.
- Success criterion: LXT beats random/uniform under constrained window budget.
- Failure interpretation: keep LXT as a trace/debug feature only.
- Table / figure target: appendix or future work.
- Priority: NICE-TO-HAVE.

## Completed Evidence

| Run | Result Directory | Key Result |
|-----|------------------|------------|
| Qwen2.5-3B RIVeR-V2c | `results/method_v2/qwen25_3b_lxt_veto_v2c_800` | ORR `0.3233 -> 0.1900`, CRR `0.738 -> 0.844` |
| Llama-3.2-3B RIVeR-V2c small regression | `results/method_v2/llama32_3b_lxt_veto_v2c_50x4` | ORR `0.0649 -> 0.0260`, CRR `0.5772 -> 0.8537` |

Historical V1 and V2b artifacts were removed during repository cleanup. Their aggregate numbers are retained only as comparisons in `reports/METHOD_V2_RESULTS.md`.

## Current Claim Boundary

Supported:

- RIVeR improves Qwen2.5-3B raw refusal behavior on expanded datasets.
- RIVeR-V2c fixes the Qwen harmful-refusal regression seen in V1.
- Llama small regression preserves the same improvement direction.

Unsupported:

- LXT/LRP is the causal source of the improvement.
- The method meets a strict `>= 0.90` harmful CRR target across all datasets and models.
- Qwen2.5-7B full LXT validation is feasible on the local 24GB RTX 4090.

## Next Milestones

| Milestone | Goal | Decision Gate |
|-----------|------|---------------|
| M1 | Full Llama RIVeR-V2c validation | Llama full ORR and CRR remain better than raw |
| M2 | Rule ablation | RIVeR-V2c beats no-rule and weak-rule verifier |
| M3 | Category analysis | Do-Not-Answer improvements map to interpretable categories |
| M4 | Optional long-context diagnostic | LXT beats random/uniform before being reintroduced as a claim |

## Final Checklist

- [x] Expanded datasets prepared.
- [x] New dataset added.
- [x] Raw model baseline metrics included.
- [x] Qwen2.5-3B RIVeR-V2c full validation completed.
- [x] Llama-3.2-3B RIVeR-V2c small regression completed.
- [x] LXT mechanism claim downgraded.
- [ ] Full Llama RIVeR-V2c validation completed.
- [ ] No-rule/rule-only verifier ablation completed.
