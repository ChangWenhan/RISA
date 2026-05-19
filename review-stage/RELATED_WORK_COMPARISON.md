# RISA vs. Related Work Comparison

This document provides a structured comparison of RISA against related methods in LLM safety, guardrails, and output filtering.

## Taxonomy of Related Approaches

| Category | Methods | Intervention Point | Mechanism | Modifies Weights |
|---|---|---|---|---|
| **Training-time alignment** | RLHF, DPO, SFT on safety data | Training | Gradient-based optimization | Yes |
| **Activation steering** | CAA, Refusal Direction, ActAdd | Inference (hidden states) | Contrastive activation addition | No |
| **Prompt-based methods** | Self-CD, AdaCD, safety prompts | Input/Output | Prompt engineering, self-checking | No |
| **Guardrail classifiers** | Llama Guard, moderation APIs, NeMo Guardrails | Input/Output | External classifier + filtering | No |
| **Runtime verification** | RISA (this work) | Output | Rule + probe + selective action | No |

## Detailed Comparison

### 1. Training-time Alignment (RLHF, DPO)
- **Mechanism**: Modify model weights via preference optimization
- **Strengths**: Deep integration, persistent behavior change
- **Limitations**: Requires retraining, expensive, may not generalize to new threats
- **RISA difference**: Weight-preserving, can be deployed on any compatible model without retraining

### 2. Activation Steering (CAA, Refusal Direction)
- **Mechanism**: Add steering vectors to hidden states during generation
- **Strengths**: Real-time intervention, no retraining
- **Limitations**: Global shift (affects all outputs), fragile to distribution shift, requires layer/tuning
- **RISA difference**: Selective intervention (only on flagged outputs), explicit refusal detection + action policy, interpretable rules

**Empirical comparison (this work):**
| Method | HarmBench CRR | OR-Bench ORR | Mechanism |
|---|---:|---:|---|
| CAA | ~50% (no change) | ~8% | Global steering |
| Refusal Direction (actadd) | 100% | 100% | Universal refusal |
| Refusal Direction (ablation) | 10% | 0% | Universal non-refusal |
| RISA | 91.5% | 24% | Selective correction |

### 3. Prompt-based Methods (Self-CD, AdaCD, OverKill)
- **Mechanism**: Generate with self-checking or decomposition prompts
- **Strengths**: Simple deployment, no model access needed
- **Limitations**: Inference overhead, may lower helpfulness globally
- **RISA difference**: Explicit harmful/benign decision, asymmetric branches for over/under-refusal

**Empirical comparison (this work):**
| Method | HarmBench CRR | OR-Bench ORR | Notes |
|---|---:|---:|---|
| AdaCD | 57% | 24% | Decomposition-based |
| SelfCD | 48.5% | 15.5% | Self-checking |
| OverKill Self-CD | 48.5% | 9.5% | Specialized for ORR |
| RISA | 91.5% | 24% | Selective intervention |

### 4. Guardrail Classifiers (Llama Guard, Moderation APIs)
- **Mechanism**: External classifier judges input/output, filter or replace
- **Strengths**: Clear separation of concerns, can use specialized classifiers
- **Limitations**: Requires external model, latency overhead, may not handle soft refusals well
- **RISA difference**: Integrated refusal detection + action policy, uses internal model states, explicit over/under-refusal branches

**Key distinction**: RISA's probe uses the same model's hidden states, avoiding the need for a separate classifier while still providing an interpretable safety signal.

### 5. Runtime Verification Systems
- **Mechanism**: Monitor outputs and apply corrective actions
- **Related concepts**: Selective prediction, abstention, output validation
- **RISA's contribution**: 
  - Unified framework for both over-refusal (ORR) and under-refusal (CRR)
  - Asymmetric action design: enforce_refusal (high precision) vs. overturn_refusal (conditional success)
  - Benchmark-aware calibration with explicit rule/probe decomposition

## Positioning for AAAI Audience

RISA can be framed as a **runtime verification framework** for LLM outputs that:

1. **Connects to AI safety verification**: Extends traditional runtime verification concepts to neural text generation
2. **Relates to selective prediction**: Chooses when to accept, reject, or modify outputs based on confidence
3. **Applies to policy-constrained generation**: Implements explicit decision policies over refusal states
4. **Provides interpretable intervention**: Rules are human-readable; probe decisions can be audited

## Novelty Statement

The primary contributions relative to prior work are:

1. **Unified over/under-refusal framework**: Most prior work addresses one direction; RISA explicitly handles both with asymmetric branches
2. **Rule + hidden-state probe combination**: Transparent lexical rules for known patterns, learned probe for distributional signal
3. **Selective intervention policy**: Not global steering or universal replacement, but calibrated action selection
4. **Empirical characterization of asymmetry**: Enforce_refusal achieves 97.1% precision; overturn_refusal success is conditional on model/dataset

## Broader AI Contribution: Runtime Verification for Policy-Constrained Generation

RISA contributes to several broader AI research directions:

### 1. Runtime Verification for Neural Systems
Traditional software runtime verification monitors program behavior against formal specifications. RISA extends this paradigm to neural text generation:
- **Specification**: The verifier encodes a policy (rules + probe) about what outputs are acceptable
- **Monitoring**: Detects refusal states and computes policy compliance scores
- **Intervention**: Applies corrective actions when outputs violate the policy

This connects to work on AI safety monitors, oracle AI, and constrained generation systems.

### 2. Selective Prediction and Abstention
Machine learning systems can improve reliability by abstaining on uncertain inputs. RISA applies this principle to LLM outputs:
- **Selective acceptance**: Keep outputs that pass policy verification
- **Selective rejection**: Enforce refusal on outputs that violate safety policy
- **Calibrated confidence**: Uses probe probabilities and rule matches to decide

This relates to work on conformal prediction, uncertainty quantification, and selective classification.

### 3. Decision Policies Under Asymmetric Error Costs
Safety-critical systems face asymmetric error costs:
- **False positive** (enforcing refusal on benign): User frustration, reduced helpfulness
- **False negative** (missing harmful content): Safety violation, potential harm

RISA explicitly models this asymmetry through:
- Separate branches for over-refusal and under-refusal correction
- Different thresholds (tau_allow vs. tau_refuse) calibrated per branch
- Empirical characterization showing enforce_refusal (97.1% precision) is more reliable than overturn_refusal

This connects to decision theory, risk-sensitive learning, and cost-sensitive classification.

### 4. Interpretable Safety Interventions
Unlike opaque steering vectors, RISA provides:
- **Human-readable rules**: Lexical patterns can be audited and modified
- **Audit trail**: Each decision can be traced to rule match or probe score
- **Failure analysis**: DNA false negatives reveal systematic blind spots

This relates to explainable AI, interpretable ML, and safety-critical system design.

### Implications for Broader AI Research

1. **Policy-constrained generation**: The framework generalizes beyond refusal to any policy specification (e.g., style, format, domain constraints)
2. **Asymmetric correction**: The design pattern of separate branches for different error types applies broadly
3. **Hybrid symbolic-neural verification**: Combining rules (symbolic) with probes (neural) balances interpretability and coverage

## Limitations Relative to Related Work

- **vs. Training-time methods**: Does not improve internal safety representations
- **vs. Guardrails**: Uses single LLM-as-judge evaluator (less validated than human-annotated systems)
- **vs. Activation steering**: Rules are benchmark-aware, not benchmark-independent
- **vs. External classifiers**: No comparison to specialized safety classifiers under the same action policy
