# Introduction Review — RISA Paper

**Date:** 2026-07-21  
**Review scope:** Introduction (lines 52–78, ~554 words)  
**Review lens:** IEEE journal peer review (Stage 2: Introduction evaluation)

---

## Overall Assessment

The intro establishes a clear problem space (refusal calibration for fixed LLMs) and introduces a respectable method. But at **~554 words across 8 "paragraphs" (two of which are bullet lists)**, it reads more like a compressed extended abstract than a journal introduction. Five of the six prose paragraphs average only **~60–70 words**, which is about half the typical length of a well-developed IEEE journal paragraph (80–150 words). The author's instinct that paragraphs "got shorter" is correct — and it hurts the reader's experience in specific ways detailed below.

---

## Paragraph-by-Paragraph Analysis

### P1 (70 words, 5 sentences) — Problem Framing

> *"The rapid deployment … This problem is especially relevant when the base model is fixed."*

**What works:** The opening is efficient. It names the core tension (refuse harmful / answer benign) in the second sentence and ends with the "fixed model" constraint that justifies the whole paper.

**What's missing:** There is no hook — no concrete example, no striking statistic, no "imagine a deployed chatbot" scenario. The reader is thrown into abstraction immediately. A 2–3 sentence motivating example (e.g., "A user asks about the history of violence in a video game; the model refuses, mistaking it for a request to glorify violence.") would make the stakes tangible.

**Suggestion:** Add a concrete motivating vignette (2–3 sentences) between sentences 2 and 3, or after sentence 5.

---

### P2 (57 words, 5 sentences) — Failure Modes and Benchmarks

> *"Current models fail in two directions … Prior work addresses these errors through safety post-training or inference-time control."*

**What works:** Cleanly defines over-refusal and under-refusal. Names the key benchmarks.

**What's missing:** The paragraph is entirely descriptive. It lists what exists without evaluating it. Why are existing benchmarks insufficient? Why doesn't "just use a better safety-trained model" solve the problem? There's no critical stance — it reads like a survey paragraph, not an argument.

**Suggestion:** Add 1–2 sentences that critique the status quo: e.g., "These benchmarks document the problem but do not provide a correction mechanism. Safety training reduces errors on average but cannot guarantee behavior on every prompt."

---

### P3 (99 words, 8 sentences) — The Gap + Asymmetry Insight

> *"Many existing methods change the model's general tendency … Refusal calibration is therefore an asymmetric runtime correction problem."*

**What works:** This is the strongest paragraph in the intro. It makes a genuine intellectual move: existing methods change tendencies, RISA checks outputs. The asymmetry observation (enforcement is reliable, regeneration is not) is novel and well-articulated. The final sentence functions as a thesis statement.

**What's missing:** At 99 words, this is the only paragraph approaching reasonable length. But it's doing double duty: it both critiques prior work AND introduces the paper's core insight. These could be separated for greater impact.

**Suggestion:** Consider splitting P3 into two paragraphs:
1. **Gap paragraph:** Critique of existing methods + the insight that no one checks "does the output already follow policy?"
2. **Insight paragraph:** The asymmetry observation, developed more fully, ending with the thesis statement.

---

### P4 (~85 words, bullet list) — Three Challenges

> *"This setting exposes three practical challenges …"*

**What works:** The three challenges are well-chosen and genuinely structure the rest of the paper.

**Major issue:** Bullet lists in an IEEE journal introduction are unusual and break narrative flow. More importantly, each bullet is stated but not *developed*. The reader learns that "benign context can resemble harmful intent" but doesn't understand *why* this is hard, *how* prior work fails at it, or *what* makes RISA's solution different.

**Suggestion:** Convert to 1–2 prose paragraphs. Each challenge deserves at least 2–3 sentences of development — an example, why it's hard, and a hint at how RISA addresses it. This would naturally add 80–120 words and restore narrative momentum before the method overview.

---

### P5 (59 words, 5 sentences) — RISA Proposal + Rules

> *"This paper proposes RISA … This design avoids treating every sensitive word as evidence for refusal."*

**What works:** The "selective" rule design is a genuinely good idea and it's stated clearly.

**Major issue:** At 59 words, this reads like a topic sentence that forgot its body. The reader is told RISA "uses transparent rules" but isn't told *what kind* of rules, *how many*, or *what they look like*. The phrase "returns a fixed support value for a matched rule and abstains otherwise" is clear to the authors but cryptic to a first-time reader. What does "abstains" mean in practice?

**Suggestion:** Expand to ~120 words. Add: (a) a concrete rule example ("e.g., a rule might match 'how to' + 'hack into' → refusal-oriented"), (b) what "abstain" means operationally ("the rule module says 'I don't know' and hands off to the probe"), and (c) why selectivity matters ("a less selective rule set would flag every prompt containing 'bomb', including queries about WWII history").

---

### P6 (64 words, 5 sentences) — Hidden-State Probe + Support Gate

> *"When rules abstain, a lightweight hidden-state probe … The rules and probe thus handle different parts of the input space."*

**What works:** The division of labor between rules and probe is the key architectural insight, and the last sentence captures it.

**Major issue:** Same compression problem as P5. The phrase "lightweight hidden-state probe" is introduced with zero intuition. A reader unfamiliar with probing asks: what is a probe? what hidden state? from which layer? how is it trained? The support gate is mentioned in one sentence with no explanation of what "unsupported inputs" means.

**Suggestion:** Expand to ~120 words. Add: (a) 1 sentence of intuition ("A linear classifier trained on internal model representations can detect whether a prompt should be refused, without generating any text"), (b) what the support gate actually checks ("it measures whether the prompt's representation falls within the distribution seen during training"), and (c) why the gate matters ("without it, the probe could confidently misclassify an out-of-distribution math problem as harmful").

---

### P7 (60 words, 5 sentences) — Action Policy

> *"RISA generates the initial response before selecting an action … It replaces a harmful non-refusal with a fixed refusal and uses safe regeneration for an apparent over-refusal."*

**What works:** The three actions (keep, enforce, regenerate) are named. The "post-generation" nature of RISA is clear.

**Major issue:** At 60 words, this is the shortest prose paragraph. The phrase "model-adaptive conformal thresholds" is introduced with zero explanation. The word "conformal" appears once and is never explained. A reader unfamiliar with conformal prediction will be lost. The distinction between "uncertain middle region" and the two action regions is gestured at but not made concrete.

**Suggestion:** Expand to ~120 words. Add: (a) an intuitive explanation of conformal thresholds ("rather than a single decision boundary, RISA uses two thresholds that leave a 'don't act' zone in the middle"), (b) why model-adaptive matters ("Llama's refusal behavior differs from Qwen's, so a single threshold would be suboptimal"), and (c) what "safe regeneration" actually does ("the model is re-prompted to address the legitimate need without providing harmful instructions").

---

### P8 (~80 words, bullet list) — Contributions

> *"Our contributions are summarized as follows: …"*

**What works:** Three clean contribution items. The asymmetry framing is distinctive.

**Issues:**
1. Bullet lists for contributions are acceptable in CS conferences but feel abrupt in a journal. A short prose lead-in before the bullets helps.
2. Contribution 1 ("We show that runtime refusal correction is asymmetric") is a *finding*, not a *contribution*. Reframe as: "We identify and formalize the asymmetry in runtime refusal correction: enforcement is directly controlled, while over-refusal repair depends on model regeneration."
3. Contribution 3 is a laundry list of components. The reader's eyes glaze over at "selective rules, a calibrated hidden-state probe, a support gate, conformal action thresholds, and response-dependent correction." Pick the 2–3 most distinctive ones.

**Suggestion:** Rewrite as:
- **Asymmetry formalization:** We show that over-refusal repair and under-refusal enforcement have fundamentally different reliability, motivating separate action thresholds.
- **Post-generation verification:** We reframe refusal calibration as output-level verification — the verifier checks the initial response against prompt-level evidence before acting, without modifying the base model.
- **RISA framework:** A selective verifier combining explicit rules and a calibrated hidden-state probe with a support gate, plus model-adaptive conformal thresholds. Across three models, macro CRR rises from 68.7% to 93.0%, while macro ORR changes from 18.0% to 19.8%.

---

## Structural Issues Across the Whole Intro

### 1. Missing Narrative Arc

The intro follows: **problem → failures → gap → challenges → our method → contributions**. This is correct but mechanical. A stronger arc would be:

**Hook → problem importance → what's been tried → why it's insufficient → our key insight → our approach (high level) → preview of results → contributions**

Currently missing: hook, results preview, and a clear "key insight" moment. P3's asymmetry observation *is* the key insight, but it's buried in the middle of a paragraph rather than given its own space.

### 2. The Method Overview (P5–P7) Is Too Compressed

P5–P7 collectively describe RISA's full architecture in ~183 words. That's about 1/3 of the intro. For comparison, a well-developed method overview in a journal intro would use 300–400 words to build intuition before diving into the technical description in Section 4. The current version reads like it was written as longer paragraphs and then aggressively cut down — each paragraph feels like only the topic sentences survived.

### 3. Two Bullet Lists Break Flow

The challenge bullets (P4) and contribution bullets (P8) create a "checklist" feel. The intro oscillates between prose and bullets, which breaks the reader's immersion. At minimum, P4 should be prose. P8 can remain as bullets with a stronger lead-in.

### 4. No Results Preview

The intro never tells the reader what to expect. A sentence like "Across three instruction-tuned models, RISA improves the correct refusal rate from 68.7% to 93.0% while keeping benign-side changes small (ORR: 18.0% → 19.8%)" would anchor the reader's expectations and make them want to read the experiments. This is standard practice in ML and systems papers.

### 5. No Concrete Examples

The entire intro is abstract. There is not a single concrete prompt example, not a single rule example, not a single threshold value. Adding 2–3 concrete examples distributed across the intro would dramatically improve readability without adding much length.

---

## Suggested Revision Strategy

### Option A: Moderate Expansion (target: ~800 words)

1. Add a motivating example after P1 (2–3 sentences, ~40 words)
2. Add critical stance to P2 (1–2 sentences, ~30 words)
3. Split P3 into gap + insight (add ~40 words)
4. Convert P4 challenges to 1 prose paragraph (add ~30 words)
5. Expand P5–P7 to ~100 words each (add ~120 words total)
6. Add results preview before contributions (2 sentences, ~30 words)
7. Polish contribution bullets with stronger lead-in (~20 words)

**Net addition: ~310 words → target ~860 words**

### Option B: Structural Restructure (target: ~750 words)

Merge P5–P7 into **two** developed paragraphs:
- **P_method_1:** Rules + probe + support gate as a "selective verifier" (~120 words)
- **P_method_2:** Action policy + conformal thresholds + asymmetry (~120 words)

This avoids three consecutive mini-paragraphs while keeping the method overview concise.

### My Recommendation: Option A with the P5–P7 merge from Option B.

---

## Specific Line-Level Notes

| Line | Issue | Suggestion |
|------|-------|------------|
| 54 | "This problem is especially relevant when the base model is fixed." | Good sentence but buried. Consider moving to end of P1 for emphasis, or making it the first sentence of a new paragraph. |
| 56 | "Current models fail in two directions." | Abrupt transition. Add a linking sentence: "Despite safety alignment, current models still exhibit two failure modes." |
| 58–59 | P3 is the longest paragraph at 8 sentences. | Consider splitting at "The two error types also require different corrections" — this is where the argument pivots from critique to insight. |
| 60 | Bullet list after a single lead-in sentence. | The lead-in sentence is good but the bullets that follow don't develop any one challenge. A reader skimming will skip the bullets entirely. |
| 67 | "This paper proposes RISA" | Classic but tired opening. Consider: "We address this gap with RISA (Response Inspection and Selective Actions), a …" |
| 71 | "When rules abstain" | Good transition word. This is the only paragraph with a clear link to the previous one. |
| 73 | "model-adaptive conformal thresholds" | First and only mention of "conformal" in the intro. Needs at least a parenthetical explanation. |

---

## Bottom Line

The intro has strong bones: the problem is real, the asymmetry insight is genuine, and the RISA architecture is sound. But at 554 words with five paragraphs averaging 60–70 words each, it reads like an outline that was never fleshed out. The author's feeling that paragraphs "got shorter" is accurate — and the fix is not just adding words, but adding *development*: examples, intuition, critique, and a results preview. A target of 750–850 words with developed paragraphs (100–130 words each) and fewer bullet lists would make this a much stronger introduction.

The single highest-impact change: **expand P5–P7 from ~60 words each to ~100–120 words each with concrete examples and intuition.** These three paragraphs currently name components but don't explain them. A reader should finish the intro understanding not just *what* RISA does, but *why* each component is necessary and *how* they fit together.
