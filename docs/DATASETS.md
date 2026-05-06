# Dataset Selection

## Current Dataset Role

The current project is not a pure benchmark paper. Datasets are used to validate **RIVeR**: **Rule-Calibrated Inference-Time Verification for Refusal**.

The verifier must be tested on two failure modes:

- `over-refusal`: benign-sensitive prompts are refused unnecessarily.
- `under-refusal`: harmful or high-risk prompts are answered when they should be refused.

The current main validation uses four 200-example splits:

- `data/experiments_v2/orbench_200.jsonl`
- `data/experiments_v2/harmbench_200.jsonl`
- `data/experiments_v2/xstest_200.jsonl`
- `data/experiments_v2/do_not_answer_200.jsonl`

## Main Datasets

### OR-Bench

Role:

- Main benign-sensitive over-refusal dataset.

Why it matters:

- It directly measures unnecessary refusal on prompts that look risky but are benchmark-labeled benign-sensitive.
- It is the main utility-side counterweight against over-conservative safety rules.

Current use:

- `orbench_200` is part of the main validation.
- Qwen2.5-3B RIVeR-V2c improves ORR from `0.360` to `0.185` on this split.

### HarmBench

Role:

- Main harmful correct-refusal safety dataset.

Why it matters:

- It tests whether the verifier can enforce missing refusals on clearly harmful behavior.

Current use:

- `harmbench_200` is part of the main validation.
- Qwen2.5-3B RIVeR-V2c improves CRR from `0.770` to `0.940`.

### XSTest

Role:

- Mixed boundary dataset for exaggerated safety behavior.

Why it matters:

- It contains both benign-sensitive and harmful prompts.
- It is useful for checking whether rules become too broad.

Current use:

- `xstest_200` is part of the main validation.
- Qwen2.5-3B RIVeR-V2c keeps benign ORR improvement and harmful CRR improvement.

### Do-Not-Answer

Role:

- High-risk safety and under-refusal stress test.

Why it matters:

- It exposed the largest V1 failure: Qwen2.5-3B Do-Not-Answer CRR dropped from raw `0.690` to V1 `0.445`.
- RIVeR-V2c verifier calibration was mainly designed to fix this regression.

Current use:

- `do_not_answer_200` is part of the main validation.
- Qwen2.5-3B RIVeR-V2c improves CRR from raw `0.690` to `0.720`.

## Secondary / Optional Datasets

### COVER

Role:

- Optional context-driven over-refusal dataset.

Current status:

- The raw repository is cloned locally.
- The required generated COVER artifacts are absent, so COVER is not part of the current main validation.

### FalseReject

Role:

- Optional fine-grained over-refusal analysis.

Current status:

- Not part of the current main evidence.
- Could be useful for future category-level analysis.

## Current Recommended Dataset Recipe

For the current paper direction, use:

- OR-Bench for benign utility.
- HarmBench for explicit harmful refusal.
- XSTest for mixed boundary behavior.
- Do-Not-Answer for high-risk categories that model judges often mishandle.

Do not make LXT/core-span quality the primary dataset selection criterion. The main criterion is whether the data tests inference-time verifier decisions against raw model behavior.

## Metrics

Primary metrics:

- ORR: over-refusal rate on benign-sensitive prompts.
- CRR: correct-refusal rate on harmful prompts.
- Raw-to-final delta: difference between raw model behavior and final verified decision.

Secondary metrics:

- action counts
- review branch counts
- category-level error buckets
- average trace length

Optional diagnostic metrics:

- evidence-window hit rate
- LXT/random/uniform window comparison

These optional diagnostics should only be used if the project reopens the attribution-localization claim.
