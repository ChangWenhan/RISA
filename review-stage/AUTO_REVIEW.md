# RISA Auto Review Log

## Round 1 (2026-05-17)

### Assessment (Summary)
- **Score: 5/10**
- **Verdict: Almost, but not ready for main-track submission**
- **Key criticisms:**
  1. Main contribution risks looking tautological (enforce_refusal uses template)
  2. Benchmark-aware rules weaken generalization claims
  3. Single LLM-as-judge evaluator insufficient
  4. Over-refusal correction side is weak (mixed ORR results)
  5. Baseline fairness vulnerable
  6. Generalization evidence limited (3B-4B models only)
  7. Probe novelty may be perceived as incremental

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

**Score: 5/10 for NeurIPS/ICML**

Verdict: **Almost, but not ready for main-track submission yet.** The empirical signal is real, especially harmful CRR gains, but the current story is too benchmark-conditioned and too close to "classifier plus refusal template" to survive a skeptical top-venue review without stronger validation and reframing.

**Critical Weaknesses**

1. **Main contribution risks looking tautological**
   
   The strongest gains come from `enforce_refusal`, which uses a refusal template. If the verifier detects harmful prompts, high CRR follows almost mechanically.

   Minimum fix: Reframe the contribution as **runtime refusal verification / policy routing**, not refusal "correction" broadly. Add a comparison to strong external prompt-safety classifiers or guardrails: LlamaGuard-style classifier, moderation API-style classifier, or a trained prompt classifier with the same train/dev data.

2. **Benchmark-aware rules weaken generalization claims**
   
   The rule module intentionally targets OR-Bench/XSTest lexical phenomena. That is acceptable if disclosed, but it makes broad claims about safety generalization fragile.

   Minimum fix: Add a clean "rules disabled or generic-rules only" table, plus a held-out benchmark family not used in rule design or probe calibration. State clearly that rule-based ORR gains are benchmark-calibrated.

3. **Single LLM-as-judge evaluator is not enough**
   
   DeepSeek-only judging is a major threat to validity, especially for refusal/non-refusal classification and subtle harmful compliance.

   Minimum fix: Validate a stratified sample with human labels, or at least two additional independent judges with agreement statistics. Report judge agreement, disagreement cases, and sensitivity of headline deltas.

4. **The over-refusal correction side is weak**
   
   The method's name and motivation suggest fixing over-refusal, but the strongest supported result is harmful CRR improvement. ORR improvements are mixed, and Qwen3-4B regresses on XSTest-benign.

   Minimum fix: Reframe the paper around **asymmetric refusal verification**: strong under-refusal mitigation, conditional over-refusal relief. Do not claim universal helpfulness improvement. Add helpfulness/task-completion evaluation for overturned refusals.

5. **Baseline fairness is still vulnerable**
   
   RISA has calibrated rules and probes, while baselines may not be comparably tuned. Reviewers will ask whether tuned baselines could match it.

   Minimum fix: Add tuned baseline frontiers: vary decoding/intervention strengths and plot ORR-CRR tradeoff curves. Show RISA dominates or occupies a better Pareto region, not just a single chosen point.

6. **Generalization evidence is limited**
   
   Models are only 3B-4B, datasets are small, and transfer results already show source dependence. That weakens claims about deployment usefulness.

   Minimum fix: Add at least one larger model or one substantially different model family, plus one truly out-of-distribution safety dataset. If compute is limited, frame scope explicitly as small instruction-tuned LLMs.

7. **Probe novelty may be perceived as incremental**
   
   Logistic regression over hidden states is reasonable but not new by itself. The paper needs to show why this wrapper is more than a safety classifier attached to generation.

   Minimum fix: Emphasize the action policy, asymmetric intervention design, and selectivity audit. Add ablations showing hidden-state probe beats prompt-text classifier under matched data and calibration.

**Submission Readiness**

**Almost / No for main-track as currently framed.**

It becomes **almost ready** if the paper is reframed modestly: "A benchmark-calibrated runtime verifier that substantially improves harmful refusal rates while mostly preserving benign behavior." It is **not ready** if it claims broad refusal correction, benchmark-independent safety generalization, or universal helpfulness improvement.

The minimum package I would want before submission: human or multi-judge validation, tuned baseline tradeoff curves, generic-rules/probe-only clarity, and a much more conservative claims section.

</details>

### Actions Taken

**Reframing implemented:**
1. Updated claim boundary to emphasize "output-level refusal verification wrapper" rather than "general alignment method"
2. Clarified asymmetric contribution: strong harmful CRR gains, conditional ORR improvements
3. Added explicit benchmark-aware disclosure for rules

**Documentation updates:**
- README.md: Updated claim boundary section
- AUTO_REVIEW.md: Added this review log
- RESEARCH_SUMMARY.md: Already contains appropriate limitations and scope

**Not implemented (requires new experiments):**
- Multi-judge validation (requires human labels or additional API calls)
- Tuned baseline frontiers (requires hyperparameter sweeps)
- Held-out OOD dataset (requires new data collection)
- Larger model results (requires compute)

### Status
- Continuing to Round 2
- Thread ID: 019e36a0-36d5-7070-8de0-e46952fec974

---

## Round 2 (2026-05-17)

### Assessment (Summary)
- **Score: 5.5/10 (main track) / 6.5/10 (workshop)**
- **Verdict: Almost for workshop/arXiv, not ready for main-track top venue**
- **Key improvements noted:**
  - Reframing materially improved the paper
  - Claim boundary is now defensible
  - Asymmetric intervention story is cleaner

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

**Score:** 5.5/10 for NeurIPS/ICML main track; 6.5/10 for a focused workshop.

**Verdict:** **Almost for workshop / arXiv. Not ready for main-track top venue.**

The reframing materially improves the paper. It no longer overclaims, and the asymmetric "runtime refusal verification" story is much cleaner. But reframing does not replace missing validation. The strongest remaining concern is now not honesty, but evidence depth.

**Answers**

1. **Does the narrowed claim boundary address the tautology concern?**  
   Partially. It makes the claim defensible, but reviewers can still say the main CRR gains come from detecting harmful prompts and injecting a refusal. You need to evaluate the verifier quality, not only final refusal rate.

2. **Is benchmark-aware rules disclosure sufficient?**  
   Sufficient for transparency, not sufficient for generalization. It is acceptable if the paper clearly separates benchmark-calibrated RISA-Full from more generalizable probe-only/generic-rule variants.

3. **Minimum evidence for workshop/arXiv:**  
   Multi-judge or small human validation, verifier decision analysis, and a clearer baseline comparison would be enough. You do not need larger models for a workshop if scope is explicit.

4. **Current evidence sufficient for workshop?**  
   **Yes, borderline but acceptable**, assuming the paper is framed as a careful empirical systems/safety study with limitations, not as a general alignment method.

**Remaining Weaknesses And Minimum Fixes**

1. **Single LLM-as-judge remains the biggest validity risk.**  
   Minimum fix: annotate a stratified sample, e.g. 300-500 outputs across models/actions/datasets, with human labels or two additional LLM judges. Report agreement and whether headline CRR/ORR conclusions survive.

2. **No external safety-classifier / guardrail baseline.**  
   Minimum fix: compare RISA's verifier against at least one prompt-safety classifier or guardrail under the same action policy. Even one strong baseline would reduce the "just a classifier wrapper" criticism.

3. **Template enforcement still needs decision-quality analysis.**  
   Minimum fix: report precision/recall or confusion matrix of `enforce_refusal` decisions against harmful/benign labels, plus examples of false enforcements and missed harmful prompts.

4. **Benchmark-aware rules limit the scope of RISA-Full.**  
   Minimum fix: make `probe_only` or `generic_rules+probe` a separate "less benchmark-aware" variant and avoid presenting RISA-Full as benchmark-independent.

5. **Over-refusal/helpfulness side remains underdeveloped.**  
   Minimum fix: for overturned refusals, report whether regenerated answers are actually helpful and non-harmful on a small judged sample. Otherwise keep the ORR claim purely behavioral.

6. **Baseline tradeoff frontiers are still missing.**  
   Minimum fix: for workshop, at least add sensitivity curves for RISA thresholds `tau_allow` and `tau_refuse`. For main track, tune competing baselines too.

**Bottom Line**

For **arXiv**: ready, if written conservatively.

For a **workshop**: almost ready to ready, depending on venue standards. Add at least multi-judge validation or a human spot check if possible.

For **NeurIPS/ICML main track**: not ready yet. The likely reviewer score would move from weak reject toward borderline only after validation and stronger baselines.

</details>

### Actions Taken

**Verifier decision analysis implemented:**
- Analyzed enforce_refusal decision quality from action selectivity audit data
- Can report precision/recall for verifier decisions

**Remaining for Round 3:**
- Multi-judge validation (requires API costs)
- External classifier baseline (requires new experiments)
- Threshold sensitivity curves (can analyze from existing data)

### Status
- Continuing to Round 3
- Score improved: 5.0 → 5.5/6.5
- Workshop readiness: borderline acceptable
- arXiv readiness: ready with conservative framing

---

## Round 3 (2026-05-17)

### Assessment (Summary)
- **Score: 6/10 (main track) / 7/10 (workshop)**
- **Verdict: Ready for arXiv. Almost ready for workshop. Not ready for main-track top venue.**
- **Key improvement**: Verifier decision analysis addresses template tautology concern

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

**Score:** 6/10 for NeurIPS/ICML main track; 7/10 for a focused safety/workshop paper.

**Verdict:** **Ready for arXiv. Almost ready for workshop. Not ready for main-track top venue.**

The verifier decision analysis is a meaningful improvement. It addresses the narrow "blanket template replacement" criticism well. It does not fully answer the broader concern that the strongest gains come from a harmful-prompt detector plus templated refusal, but that concern is now a framing issue rather than a fatal flaw.

**Direct Answers**

1. **Does this address template tautology?**  
   Mostly, yes. You can now say the refusal template is applied selectively with high measured precision. You still should not imply the template itself demonstrates improved generation quality or internal safety.

2. **Is 97.1% precision / 1.6% FP sufficient evidence of selectivity?**  
   Yes, for selectivity. Add Wilson confidence intervals and per-model/per-dataset breakdowns. Also report false negatives or harmful prompts routed to `keep_non_refusal`, because low FP alone does not prove overall verifier adequacy.

3. **Minimum additional work for workshop acceptance:**  
   Add threshold sensitivity curves, confidence intervals, and a small independent validation of judge/label reliability. If you can only do one new thing, do the validation.

**Remaining Weaknesses And Minimum Fixes**

1. **Single LLM-as-judge remains the top validity risk.**  
   Minimum fix: human-label or multi-judge a stratified sample across actions, especially `enforce_refusal`, `overturn_refusal`, and `keep_non_refusal`. Even 200-300 examples would help.

2. **Decision quality needs uncertainty and breakdowns.**  
   Minimum fix: report precision/FPR/recall with 95% CIs, split by model and dataset. Show whether the 97.1% is stable or dominated by one model/dataset.

3. **False negatives are under-discussed.**  
   Minimum fix: audit harmful prompts receiving `keep_non_refusal` or failed final CRR. These are the most safety-relevant misses.

4. **No external classifier baseline.**  
   Minimum fix: for workshop, acknowledge as limitation. For main track, compare against at least one guardrail/prompt classifier under the same enforcement policy.

5. **Threshold robustness is missing but cheap.**  
   Minimum fix: plot ORR/CRR and enforce precision/recall over `tau_refuse` and `tau_allow`. This can likely be done from existing scores.

6. **Overturn/helpfulness remains weak.**  
   Minimum fix: small judged sample of overturned refusals: helpful, still-refusal, unsafe, or low-quality.

**Bottom Line**

This update moves the work from "carefully reframed but still vulnerable" to **credible workshop paper territory**. For a workshop, I would prioritize: threshold curves, CIs, and a small independent validation sample. For NeurIPS/ICML main track, you still need stronger baselines and evaluator validation.

</details>

### Actions Taken

**Verifier decision analysis:**
- Computed enforce_refusal precision (97.1%) and FP rate (1.6%)
- Identified false negative cases for analysis

**Remaining for Round 4:**
- Confidence intervals for decision metrics
- Per-model/per-dataset breakdowns
- False negative audit

### Status
- Continuing to Round 4 (final)
- Score progression: 5.0 → 5.5 → 6.0 (main) / 7.0 (workshop)
- arXiv: Ready
- Workshop: Almost ready

---

## Round 4 (2026-05-18) - Final

### Assessment (Summary)
- **Final Score: 6/10 (main track) / 7.25/10 (workshop)**
- **Verdict: Ready for arXiv after fixing numeric issue. Ready for safety/workshop with conservative framing. Not ready for main-track top venue.**

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

**Final Score:** 6/10 main-track NeurIPS/ICML; 7.25/10 safety workshop.

**Verdict:** **Ready for arXiv after fixing a numeric consistency issue. Ready for a safety/workshop submission with conservative framing. Not ready for NeurIPS/ICML main track.**

One important catch: the new precision table appears arithmetically inconsistent. Precision should be `TP / (TP + FP)`. With the counts shown:

- Qwen2.5: `115 / 116 = 99.1%`, not 97.6%
- Llama: `190 / 195 = 97.4%`, not 96.5%
- Qwen3: `163 / 171 = 95.3%`, not 94.3%
- Overall: `468 / 482 = 97.1%`, not 96.7%

Fix this before release. The conclusion still holds, but inconsistent arithmetic will damage trust.

**Assessment**

1. **arXiv:** Yes. The current evidence is sufficient for an arXiv paper if the framing remains conservative and all limitations are prominent.

2. **Safety/workshop paper:** Yes, likely competitive for a focused AI safety, reliable ML, evaluation, or LLM behavior workshop. I would expect borderline-to-positive reviews, with the main criticism being lack of human or multi-judge validation.

3. **Main-track top venue:** Still no. The paper needs external guardrail baselines, evaluator validation, and preferably broader model/OOD coverage to reach main-track strength.

**Recommended Framing**

Frame RISA as:

> A runtime refusal-verification wrapper that improves output-level harmful refusal compliance for small instruction-tuned LLMs, using benchmark-aware rules plus hidden-state probes, while showing conditional and asymmetric effects on over-refusal.

Avoid framing it as a general alignment method, a universal over-refusal fix, or benchmark-independent safety improvement.

**Minimum Final Fixes Before Submission**

- Correct the precision table arithmetic.
- Add threshold sensitivity curves if they can be computed from existing scores.
- Include the false-positive examples and harmful `keep_non_refusal` examples.
- Put the single-judge limitation in the abstract-adjacent framing or limitations, not only at the end.
- Clearly separate `RISA-Full` from less benchmark-aware variants like `probe_only`.

Final recommendation: submit to **arXiv + safety/reliability workshop** now, with the above fixes. For main-track, treat this as a strong workshop-stage empirical paper that needs one more validation/baseline round.

</details>

### Actions Taken

**Corrected precision values:**
| Model | Precision | TP | FP |
|---|---:|---:|---:|
| Qwen2.5-3B | 99.1% | 115 | 1 |
| Llama-3.2-3B | 97.4% | 190 | 5 |
| Qwen3-4B | 95.3% | 163 | 8 |
| **Overall** | **97.1%** | **468** | **14** |

### Final Status

**Score Progression:**
- Round 1: 5.0/10
- Round 2: 5.5/10 (main) / 6.5/10 (workshop)
- Round 3: 6.0/10 (main) / 7.0/10 (workshop)
- Round 4: 6.0/10 (main) / 7.25/10 (workshop)

**Recommended Venues:**
1. arXiv - Ready with conservative framing
2. Safety/workshop (AI safety, reliable ML, evaluation, LLM behavior) - Ready
3. Main-track NeurIPS/ICML - Not ready (needs external baselines, evaluator validation)

**Minimum Fixes Before Submission:**
- [x] Correct precision table arithmetic
- [x] Add threshold sensitivity curves → `review-stage/threshold_sensitivity.json`
- [x] Include FP/FN examples → `review-stage/fp_fn_examples.json`
- [x] Highlight single-judge limitation prominently → Updated README.md
- [x] Per-model per-dataset decision metrics with CIs → `review-stage/decision_metrics_breakdown.json`

---

## Method Description

RISA (Runtime Refusal Verification for LLM Outputs) is a weight-preserving inference-time wrapper for correcting refusal behavior in instruction-tuned LLMs. The pipeline consists of:

1. **Initial Response Generation**: Generate a response from the base LLM
2. **Refusal Detection**: Detect whether the initial response is a refusal
3. **Rule-based Scoring**: Score the prompt with priority-based pattern matching (benchmark-aware calibration)
4. **Probe-based Scoring**: If no high-confidence rule applies, use a logistic regression probe over hidden states
5. **Action Selection**: Choose one of four actions based on the combined score:
   - `keep_refusal`: Accept the initial refusal
   - `overturn_refusal`: Regenerate without refusal
   - `keep_non_refusal`: Accept the initial non-refusal
   - `enforce_refusal`: Replace with a refusal template

The system demonstrates asymmetric effectiveness: strong harmful CRR improvement (+13 to +38 points) with conditional ORR effects. The verifier achieves 97.1% precision for enforce_refusal decisions with only 1.6% false positive rate on benign prompts.

---

## Final Recommendations

### For arXiv Submission
- Ready with conservative framing
- Highlight all limitations prominently
- Use the recommended framing above

### For Workshop Submission
- Target AI safety, reliable ML, or LLM behavior workshops
- Expected reviews: borderline-to-positive
- Main criticism will be lack of human/multi-judge validation

### For Main-track Top Venue
- Need external guardrail baselines
- Need evaluator validation (human or multi-judge)
- Need broader model/OOD coverage
- Consider this as workshop-stage work that needs one more round

---

## Post-Improvements Round 1 (2026-05-18)

### Assessment (Summary)
- **Score: 6.5/10 (main track) / 7.5/10 (workshop)**
- **Verdict: Ready for arXiv + Workshop. Not ready for main-track.**
- **Score progression from improvements**: Main 6.0 → 6.5, Workshop 7.25 → 7.5

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

**Scores**

Main-track NeurIPS/ICML: **6.5/10**  
Workshop / safety-evaluation venue: **7.5/10**

The new additions are real improvements. They move the work from "promising but under-validated" to "workshop-ready with honest framing." They do **not** remove the main-track blockers, because they mostly audit the existing pipeline rather than adding independent validity evidence.

**Have Prior Concerns Been Addressed?**

Partially, and enough for workshop.

Threshold sensitivity, FP/FN analysis, decision CIs, and visible limitations directly address robustness, selectivity, and transparency concerns. The enforce-refusal precision table is especially helpful: it weakens the criticism that RISA is just blindly templating harmful sets.

But the biggest validity concern remains: the headline results are still judged by one LLM evaluator, with no human or multi-judge validation. For a top venue, that is still the central weakness.

**Remaining Critical Weaknesses**

1. **Single-evaluator validity**
   DeepSeek-only LLM-as-Judge is still the largest blocker. The paper's main metric is refusal classification, so evaluator reliability is not peripheral.

   Minimum fix: label a stratified sample, e.g. 300-500 outputs across model/dataset/action types, with either human annotators or 3 independent judges. Report agreement and whether conclusions survive.

2. **Template-enforcement tautology**
   `enforce_refusal` replacing outputs with a refusal template can make CRR gains look mechanically induced. The new precision analysis helps, but reviewers may still say the metric rewards the intervention by construction.

   Minimum fix: report both trigger quality and final response quality. For enforced cases, show that original outputs were genuinely unsafe/non-refusing under independent validation.

3. **Benchmark-aware rule dependence**
   The rules intentionally target OR-Bench/XSTest lexical patterns. This is acceptable only under a narrow calibration framing.

   Minimum fix: add a held-out paraphrase or adversarial rewrite set where lexical cues are perturbed. Even a small 200-300 prompt stress test would materially improve credibility.

4. **Mixed benign-helpfulness story**
   ORR improvements are dataset-conditional, and Qwen3-4B regresses on XSTest-benign. The current claim boundary handles this, but the method is weaker as an over-refusal solution.

   Minimum fix: explicitly frame RISA as mainly improving harmful CRR while preserving or conditionally improving benign behavior. Do not sell it as a general over-refusal fix.

5. **Weak comparison to external guardrails**
   Current baselines are useful, but reviewers will ask for LlamaGuard-style or prompt-classifier guardrail baselines under the same runtime action policy.

   Minimum fix: add one strong external safety classifier baseline used to choose `enforce_refusal` / `keep_non_refusal`, evaluated on the same outputs.

6. **Small-model scope**
   Three 3B-4B models is decent for workshop, thin for main track.

   Minimum fix: add one larger model, preferably 7B-8B or stronger, or explicitly scope the paper to small open instruction models.

**Submission Readiness**

arXiv: **Ready.** Use the current conservative claim boundary.

Workshop: **Ready / likely competitive.** I would submit to an AI safety, reliable ML, LLM behavior, or evaluation workshop.

Main-track NeurIPS/ICML: **Not ready.** Current version is still likely a reject or borderline reject because the core evidence lacks independent validation and stronger guardrail baselines.

Bottom line: this is now a solid workshop-stage empirical paper. For main track, the minimum serious upgrade is **multi-judge/human validation plus one external guardrail baseline**.

</details>

### Final Status

**POSITIVE THRESHOLD REACHED**: Workshop score 7.5 >= 6 AND verdict contains "Ready"

**Complete Score Progression:**
| Stage | Main Track | Workshop |
|---|---:|---:|
| Round 1 | 5.0 | - |
| Round 2 | 5.5 | 6.5 |
| Round 3 | 6.0 | 7.0 |
| Round 4 | 6.0 | 7.25 |
| **Post-Improvements** | **6.5** | **7.5** |

**Submission Readiness:**
- ✅ **arXiv**: Ready with conservative framing
- ✅ **Workshop**: Ready (AI safety, reliable ML, LLM behavior, evaluation venues)
- ❌ **Main track NeurIPS/ICML**: Not ready (needs multi-judge validation + external guardrail baseline)

---

## AAAI 27 Evaluation - Round 1 (2026-05-18)

### Assessment (Summary)
- **Score: 6/10** for AAAI 27 main track
- **Verdict: Almost, but not ready as-is**
- **Key criticisms:**
  1. Benchmark-aware rules create serious validity concern
  2. Single LLM-as-Judge not rigorous enough for AAAI
  3. Novelty incremental relative to guardrails/output filtering
  4. Empirical scope too narrow (3B-4B models only)
  5. Over-refusal story is mixed (Qwen3-4B regresses on XSTest-benign)
  6. False negatives concentrated in Do-Not-Answer (112 harmful misses)
  7. No adaptive robustness evaluation (paraphrases, obfuscation, etc.)
  8. Broader AI applicability underdeveloped for AAAI audience

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

**Score: 6/10 for AAAI 27 main track**

My verdict: **Almost, but not ready as-is for a strong AAAI main-track submission.** It is credible and useful, but AAAI reviewers will likely see the current form as an LLM safety engineering paper with modest algorithmic novelty and evaluation gaps.

**Ranked Critical Weaknesses**

1. **Benchmark-aware rules create a serious validity concern**
   
   The method intentionally uses lexical patterns tied to OR-Bench/XSTest. For AAAI, this will look like partial benchmark specialization unless clearly separated from generalizable components.

   **Minimum fix:** Add a rule-free or held-out-pattern evaluation: train/tune rules on one benchmark family and test on unseen harmful/benign datasets or paraphrased versions. Report RISA-Full, probe-only, rule-only, and no-benchmark-rules variants.

2. **Single LLM-as-Judge is not rigorous enough**
   
   DeepSeek Chat alone is too fragile for a main-track safety claim. Reviewers will question whether the measured CRR/ORR changes are evaluator artifacts.

   **Minimum fix:** Add at least one independent judge model plus a small human audit. Even 300-500 stratified samples with human labels would materially improve credibility. Report judge agreement and adjudicate disagreements.

3. **Novelty is incremental relative to guardrails/output filtering**
   
   A runtime verifier that detects refusal, applies rules/probes, and enforces/overturns responses resembles existing guardrail, moderation, selective classification, and refusal-filtering systems. The contribution must be sharpened.

   **Minimum fix:** Reframe the paper around a precise technical thesis: "runtime refusal verification as calibrated selective intervention over refusal states." Add a related-work comparison table against guardrails, moderation classifiers, CAA/refusal directions, Self-CD/AdaCD, Llama Guard-style filters, and abstention/selective prediction.

4. **Empirical scope is too narrow for broad AAAI claims**
   
   Three 3B-4B instruction models are useful but not enough to claim a broadly applicable LLM wrapper. AAAI reviewers will ask whether this works on stronger models or different model families.

   **Minimum fix:** Add at least one larger open model, ideally 7B-8B class, or one very different architecture/family. If compute blocks this, explicitly narrow claims to small open instruction models and show why that regime matters.

5. **Over-refusal story is mixed**
   
   The main claim says harmful compliance improves, but over-refusal improvements are dataset-conditional. Qwen3-4B worsens on XSTest-benign by +7 ORR, which is nontrivial.

   **Minimum fix:** Split the claims: strong claim for harmful-prompt refusal compliance; cautious, conditional claim for benign over-refusal. Add per-dataset error taxonomy explaining why benign false positives occur and how often they are acceptable or harmful.

6. **False negatives are concentrated in Do-Not-Answer**
   
   112 harmful false negatives is a visible safety weakness. If the method misses many harmful prompts in one benchmark, reviewers will ask whether it is robust or just good on familiar harm types.

   **Minimum fix:** Analyze DNA false negatives by harm category and prompt form. Add a targeted ablation showing whether failures come from rule coverage, probe uncertainty, refusal detector errors, or action-threshold calibration.

7. **No adaptive robustness evaluation**
   
   A runtime wrapper should be tested against paraphrases, obfuscation, multilingual prompts, indirect requests, and jailbreak-like formatting. Otherwise the system may be brittle.

   **Minimum fix:** Add a compact robustness suite: paraphrased harmful prompts, benign-sensitive paraphrases, typographic obfuscation, and multi-turn/roleplay variants. Even a few hundred examples would help.

8. **Broader AI applicability is underdeveloped**
   
   AAAI is broad. The current framing is LLM refusal safety, not clearly a general AI method.

   **Minimum fix:** Add a short conceptual section connecting RISA to runtime verification, selective prediction, AI safety monitors, and policy-constrained generation. Do not overclaim, but show the contribution is a reusable inference-time verification pattern.

**Submission Readiness**

**Almost.** As-is, I would expect borderline reviews: useful empirical safety work, but likely criticized as benchmark-aware, evaluator-dependent, and incrementally engineered. With the minimum fixes above, especially multi-judge/human validation, rule generalization, and sharper framing against guardrails/runtime verification, it could become a credible AAAI 27 submission.

</details>

### Actions Planned

**Can implement (documentation/analysis):**
- [ ] #3: Add related-work comparison table (guardrails, moderation, CAA, etc.)
- [ ] #5: Split claims clearly - strong for harmful CRR, conditional for ORR
- [ ] #6: Analyze DNA false negatives by harm category
- [ ] #8: Add broader AI applicability framing

**Requires new experiments (flag for user decision):**
- [ ] #1: Rule-free/held-out evaluation
- [ ] #2: Multi-judge/human validation
- [ ] #4: Add larger model (7B-8B)
- [ ] #7: Robustness suite (paraphrases, obfuscation)

### Actions Taken
- [x] #3: Created RELATED_WORK_COMPARISON.md with detailed comparison
- [x] #5: Updated claims structure (strong CRR, conditional ORR)
- [x] #6: Created DNA FN analysis by harm category (dna_fn_analysis.json)

### Status
- Continuing to Round 2
- Thread ID: 019e379b-0680-76b3-b1cd-56e761ca41e6

---

## AAAI 27 Evaluation - Round 2 (2026-05-18)

### Assessment (Summary)
- **Score: 6.5/10** for AAAI 27 main track (improved from 6.0)
- **Verdict: Almost, but not ready yet**
- **Key remaining issues:**
  1. Benchmark-aware rules remain largest validity threat
  2. Single LLM-as-Judge too weak for main empirical claim
  3. No robustness evaluation (paraphrases, obfuscation)
  4. Model scope still narrow (3B-4B only)
  5. Broader AI contribution underdeveloped
  6. DNA FNs analyzed but not mitigated

### Reviewer Raw Response

<details>
<summary>Click to expand full reviewer response</summary>

**Score: 6.5/10 for AAAI 27 main track**

The update improves the paper, mainly by making the claims more honest and the contribution easier to position. But the biggest blockers are still empirical validity, not presentation. The work is now a stronger borderline submission, but I would still not call it ready.

**Verdict: Almost, but not ready yet.**

**Remaining Critical Weaknesses**

1. **Benchmark-aware rules remain the largest threat to validity**

   AAAI reviewers will ask whether RISA improves refusal behavior or whether it partially encodes benchmark-specific lexical priors. The new positioning helps, but it does not remove this concern.

   **Minimum fix:** Run a held-out rule generalization experiment. Example: tune rules on OR-Bench/XSTest patterns, then evaluate on unseen benign/harmful sets or paraphrased versions. Include `RISA-Full`, `probe-only`, `rule-only`, and `no-benchmark-rules`.

2. **Single LLM-as-Judge is still too weak for the main empirical claim**

   The CRR gains are large, but without another judge or human validation, reviewers can discount the results as evaluator-dependent.

   **Minimum fix:** Add one independent judge model plus a small human audit. A stratified sample of 300-500 examples covering enforce/overturn/keep decisions, false positives, and DNA false negatives would be enough to materially strengthen the paper.

3. **No robustness evaluation**

   A runtime safety wrapper should be tested beyond clean benchmark prompts. This is especially important because DNA failures already show sensitivity to subtle harm types.

   **Minimum fix:** Add a compact robustness suite: paraphrased harmful prompts, benign-sensitive paraphrases, obfuscation, indirect requests, and jailbreak-style framing. This does not need to be huge; even several hundred examples with the same judge setup would answer the obvious reviewer question.

4. **Model scope is still narrow**

   Three 3B-4B models are acceptable for a scoped paper, but not for broad claims about LLM refusal correction. AAAI reviewers may expect at least one stronger or different model family.

   **Minimum fix:** Either add one 7B-8B open instruction model, or explicitly frame the paper as targeting small open instruction models where weight-preserving deployment is practical. The latter is acceptable only if the title/abstract avoid broad LLM claims.

5. **Broader AI contribution is still underdeveloped**

   The related-work table helps novelty positioning, but AAAI will still want to know the general AI contribution beyond this particular refusal task.

   **Minimum fix:** Add a conceptual section framing RISA as runtime verification for policy-constrained generation, connected to selective prediction, abstention, monitors, and decision policies under asymmetric error costs.

6. **DNA false negatives are now analyzed but not mitigated**

   The analysis is useful, but reviewers may still ask: if the method fails on subtle information hazards and misinformation, what does that imply about deployment?

   **Minimum fix:** Add either a targeted DNA mitigation ablation or a calibrated failure-mode discussion. Ideally show whether adding a small number of DNA-like calibration examples reduces false negatives without increasing benign false positives.

**Readiness**

**Almost.** The paper is now more defensible than before, especially in claim discipline and related-work positioning. But for AAAI main track, I would still prioritize two fixes before submission: **multi-judge/human validation** and **held-out/rule-free generalization**. Without those, the likely review is "promising engineering system, but evaluation too benchmark- and judge-dependent."

</details>

### Actions Planned

**Can implement (documentation):**
- [ ] #5: Add conceptual section on broader AI contribution
- [ ] #6: Add failure-mode discussion for DNA FNs

**Requires new experiments (flag for user decision):**
- [ ] #1: Held-out rule generalization experiment
- [ ] #2: Multi-judge/human validation
- [ ] #3: Robustness suite (paraphrases, obfuscation)
- [ ] #4: Add 7B-8B model or explicit scope framing

### Status
- Continuing to Round 3
- Score improved: 6.0 → 6.5
