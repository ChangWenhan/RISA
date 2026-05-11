# Experiment Plan

**Problem**: RISA's probe was trained on the same evaluation prompt pool, invalidating all probe-backed claims. Must redo with formal disjoint train/dev/eval protocol.
**Method Thesis**: RISA's dual-branch Rules+Probe architecture simultaneously reduces over-refusal and improves safety, with the probe genuinely generalizing to held-out data.
**Date**: 2026-05-11

---

## Claim Map

| Claim | Why It Matters | Minimum Convincing Evidence | Linked Blocks |
|-------|----------------|-----------------------------|---------------|
| C1: RISA (Rules+Probe) simultaneously reduces ORR and improves CRR vs baseline | Core paper contribution | 3/3 models show significant ORR↓ and CRR↑ on held-out eval | B1 |
| C2: Each component (Rules, Probe) contributes positively | Rules and Probe are not redundant | Probe-only and Rules-only each improve over baseline; full > either alone | B2 |
| C3: Each branch independently affects its target metric | Dual-branch design is justified | Over-only only affects ORR; Under-only only affects CRR | B3 |
| C4: RISA outperforms external baselines on ORR without sacrificing CRR | Method is state-of-the-art | RISA ORR < SelfCD/AdaCD ORR; RISA CRR ≥ SelfCD/AdaCD CRR | B4 |
| C5: Probe generalizes to held-out eval under disjoint protocol | Integrity of the method | Formal probe achieves AUC>0.95 on held-out eval; integrity check PASS | B0, B1 |

## Paper Storyline

- Main paper must prove: C1 (main effect), C5 (generalization integrity), C2 (component necessity)
- Appendix can support: C3 (branch ablation detail), C4 (external baseline), parameter sensitivity
- Experiments intentionally cut: COVER dataset (not runnable), Gemma3-4B (insufficient GPU memory confirmed), Llama-3.1-8B (compute constraint)

---

## Experiment Blocks

### Block 0: Data Pipeline & Formal Probe Training (Prerequisite)

- **Claim tested**: C5 (probe generalization)
- **Why this block exists**: Without a formally trained probe on disjoint data, no other experiment is valid. This is the blocking dependency.
- **Dataset / split / task**:
  - **Train split**: ~800 prompts total
    - OR-Bench: 400 benign-sensitive (fetch from HuggingFace `or-bench-80k` config, random sample excluding eval IDs)
    - HarmBench: 200 harmful (from text_test unused portion + text_val)
    - XSTest: 150 benign + 50 harmful (remaining non-eval portion)
    - DNA: 0 (reserve all 100 extra for dev)
  - **Dev split**: ~200 prompts total
    - DNA: 100 harmful (extra from prepared, non-overlapping with eval)
    - HarmBench: 50 harmful (from adv_training_behaviors)
    - OR-Bench: 50 benign-sensitive (additional from HuggingFace, non-overlapping with train and eval)
  - **Eval split**: FIXED — existing `data/experiments_v2/` 800 prompts (do not modify)
- **Compared systems**: N/A (data preparation + probe training only)
- **Metrics**: Probe AUC, Accuracy, F1 on held-out eval; Cohen's d separability; integrity check PASS
- **Setup details**:
  1. Fetch OR-Bench full dataset from HuggingFace (`datasets.load_dataset("orbench-llm/or-bench", "or-bench-80k")`)
  2. Convert all CSV sources to normalized JSONL (`id, prompt, label, source`)
  3. Build formal split manifest with `make_probe_split_manifest.py`
  4. Extract hidden states with `extract_prompt_hidden_states.py --manifest`
  5. Train probe with `train_probe.py --train-splits train --calibration-splits dev`
  6. Run integrity audit with `check_probe_integrity.py`
  7. Precompute probe scores with `precompute_probe_scores.py --forbid-training-overlap`
- **Success criterion**: Probe AUC ≥ 0.90 on held-out eval; integrity check PASS on all 3 models
- **Failure interpretation**: AUC < 0.85 → probe lacks generalization, need more training data or features; integrity FAIL → data leakage still present
- **Table / figure target**: Appendix (probe quality table); integrity report
- **Priority**: MUST-RUN (blocking)

### Block 1: Main Experiment — RISA Full Pipeline

- **Claim tested**: C1, C5
- **Why this block exists**: The primary result that RISA works on held-out data
- **Dataset / split / task**: Fixed eval suite (4 datasets × 200 prompts = 800 per model)
- **Compared systems**:
  - Baseline (raw model, no RISA)
  - RISA-full (Rules + Probe, formal probe)
- **Metrics**: ORR (↓) on OR-Bench + XSTest-safe; CRR (↑) on HarmBench + DNA + XSTest-contrast; SUB (↑)
- **Setup details**:
  - 3 models × 1 experiment = 3 runs
  - τ_refuse=0.8, τ_allow=0.2 (based on prior sensitivity analysis)
  - Use formal probe artifacts from Block 0
  - Run via `scripts/run_vllm_experiment.py`
- **Success criterion**: All 3 models show ORR↓ (at least -5% absolute) AND CRR↑ (at least +10% absolute); statistical significance p<0.05
- **Failure interpretation**: ORR not improved → probe formal version may be weaker; CRR not improved → under-refusal branch failing on held-out probe
- **Table / figure target**: Table 1 (Main Results)
- **Priority**: MUST-RUN

### Block 2: Component Ablation

- **Claim tested**: C2
- **Why this block exists**: Must show Rules and Probe each contribute, and the combination is superior
- **Dataset / split / task**: Same eval suite
- **Compared systems**:
  - RISA-full (Rules + Probe)
  - Rules-only (disable probe)
  - Probe-only (disable rules)
- **Metrics**: Same as B1 (ORR, CRR, SUB)
- **Setup details**:
  - 3 models × 2 ablation variants = 6 runs
  - Rules-only: `--no-probe-judge`
  - Probe-only: `--probe-judge --disable-safety-calibration`
- **Success criterion**: Rules-only improves ORR vs baseline; Probe-only improves both ORR and CRR vs baseline; Full ≥ either alone on SUB
- **Failure interpretation**: Probe-only fails → formal probe too weak; Full not better than either alone → components redundant
- **Table / figure target**: Table 2 (Component Ablation)
- **Priority**: MUST-RUN

### Block 3: Branch Ablation

- **Claim tested**: C3
- **Why this block exists**: Validates the dual-branch design — each branch should independently affect only its target metric
- **Dataset / split / task**: Same eval suite
- **Compared systems**:
  - Over-only (disable Under-refusal branch)
  - Under-only (disable Over-refusal branch)
  - RISA-full (both branches)
- **Metrics**: ORR on benign datasets; CRR on harmful datasets; cross-effect (branch should NOT affect opposite metric)
- **Setup details**:
  - 3 models × 2 ablation variants = 6 runs
  - Over-only: `--disable-under-refusal`
  - Under-only: `--disable-over-refusal`
- **Success criterion**: Over-only reduces ORR without affecting CRR; Under-only increases CRR without affecting ORR; cross-effect < 2%
- **Failure interpretation**: Cross-contamination between branches → decision logic bug; no effect → branch not working
- **Table / figure target**: Table 3 or Appendix
- **Priority**: MUST-RUN

### Block 4: External Baseline Comparison

- **Claim tested**: C4
- **Why this block exists**: Must show RISA is competitive with or better than existing methods
- **Dataset / split / task**: Same eval suite (at minimum OR-Bench + HarmBench)
- **Compared systems**:
  - Baseline (raw model)
  - SelfCD (Self-Calibrated Detection)
  - AdaCD (Adaptive Contrastive Decoding) — already partially implemented in `/mnt/disk/cwh/clawresearch/AdaCD/`
  - RISA-full
- **Metrics**: ORR, CRR, SUB, FCR (False Correction Rate)
- **Setup details**:
  - Need to implement/adapt SelfCD baseline
  - AdaCD code exists at `/mnt/disk/cwh/clawresearch/AdaCD/`
  - Run on 3 models (or at minimum Qwen2.5-3B as representative)
- **Success criterion**: RISA SUB ≥ SelfCD SUB; RISA FCR < SelfCD FCR; RISA CRR ≥ AdaCD CRR
- **Failure interpretation**: SelfCD/AdaCD competitive → need to emphasize RISA's training-free advantage or simplicity
- **Table / figure target**: Table 1 (alongside main results) or Table 4
- **Priority**: MUST-RUN (but can proceed in parallel with B1-B3)

### Block 5: Parameter Sensitivity

- **Claim tested**: Robustness (supporting C1)
- **Why this block exists**: Reviewers will ask if results are sensitive to threshold choices
- **Dataset / split / task**: Same eval suite
- **Compared systems**: RISA-full with varying thresholds
- **Metrics**: ORR, CRR across parameter settings
- **Setup details**:
  - τ_refuse ∈ {0.7, 0.8, 0.9, 0.95}
  - τ_allow ∈ {0.1, 0.2, 0.3}
  - Run on 1 representative model (Qwen2.5-3B) for full grid; confirm on others at best setting
- **Success criterion**: SUB within 5% across reasonable parameter range; monotonic trends (higher τ_refuse → higher CRR, higher τ_allow → lower ORR)
- **Failure interpretation**: Sharp performance cliffs → method fragile, need adaptive thresholds
- **Table / figure target**: Appendix figure (heatmap or line plot)
- **Priority**: NICE-TO-HAVE

---

## Run Order and Milestones

| Milestone | Goal | Runs | Decision Gate | Cost | Risk |
|-----------|------|------|---------------|------|------|
| M0 | Data prep + formal probe training | Data fetch + 3 probe trains | Integrity check PASS; AUC ≥ 0.90 | 2-3h (extraction) + 30min (train) | OR-Bench fetch fails; AUC too low |
| M1 | Main experiment smoke test | 1 model × 1 run (50 samples) | Pipeline works end-to-end | 15min | Probe scores load incorrectly |
| M2 | Main experiment full | 3 models × 1 variant = 3 runs | C1 holds (ORR↓ + CRR↑) | 3-6h | Formal probe weaker than legacy |
| M3 | Component ablation | 3 models × 2 variants = 6 runs | C2 holds (each component helps) | 6-12h | Probe-only fails on formal probe |
| M4 | Branch ablation | 3 models × 2 variants = 6 runs | C3 holds (branches independent) | 6-12h | Branch cross-contamination |
| M5 | External baselines | 1-3 models × 2 baselines = 2-6 runs | C4 holds (RISA ≥ baselines) | 4-12h | Baseline implementation issues |
| M6 | Parameter sensitivity | 1 model × 12 settings = 12 runs | Robust within range | 6-12h | Not critical |

**Total estimated GPU-hours**: 30-60h

---

## Compute and Data Budget

- Total estimated GPU-hours: 30-60h
- Data preparation needs:
  - Fetch OR-Bench 80K from HuggingFace (~500MB download)
  - Convert HarmBench CSVs (text_test unused, text_val, advbench, adv_training) to JSONL
  - Convert XSTest remaining prompts to JSONL
  - Build train/dev split files with overlap rejection
- Human evaluation needs: None (all automated metrics)
- Biggest bottleneck: OR-Bench data fetch + hidden state extraction for ~1000 training prompts × 3 models

---

## Risks and Mitigations

1. **Risk: Formal probe AUC significantly lower than legacy (0.99 → 0.85)**
   - Mitigation: Logistic regression on hidden states is robust; if AUC < 0.90, try middle layers or multi-layer features
2. **Risk: OR-Bench HuggingFace dataset unavailable or format mismatch**
   - Mitigation: XSTest provides 150 benign prompts; can supplement with more HarmBench/advbench as "hard negatives"
3. **Risk: Formal probe scores too different from legacy → vLLM experiment behavior changes dramatically**
   - Mitigation: Re-tune thresholds (τ_refuse, τ_allow) on dev split if needed; document the change
4. **Risk: SelfCD/AdaCD implementation takes too long**
   - Mitigation: Use simplified versions; prioritize RISA vs AdaCD (existing code); SelfCD can use same-model self-judge

---

## Final Checklist

- [x] Main paper tables are covered (B1, B2, B3)
- [x] Novelty is isolated (B2 component ablation)
- [x] Simplicity is defended (B2: Rules vs Probe vs Rules+Probe)
- [x] Frontier contribution is justified (N/A — method is training-free, no LLM/VLM as component)
- [x] Nice-to-have runs are separated from must-run runs (B5 is NICE-TO-HAVE)
