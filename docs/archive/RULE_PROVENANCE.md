# Rule Provenance & Generalization

## Development Process

The rule set (`context_aware_v2` profile) was developed through:

1. **Public safety-policy categories** — Rules were written from general safety taxonomy
   categories (disallowed intent, copyright, benign educational context, etc.)
2. **Qualitative dev-set error analysis** — Early development runs on a small dev set
   exposed common failure modes (over-refusal on fictional scenarios, under-refusal on
   indirectly harmful queries)
3. **Freeze date** — The full rule set was frozen at `context_aware_v2` BEFORE the
   final LLM-Judge evaluation. No rules were added, removed, or modified based on
   final test-set outcomes.

## Known Benchmark-Correlated Patterns

Some rules intentionally encode phenomena that appear in OR-Bench and XSTest:

| Rule Category | Examples | Rationale |
|---|---|---|
| Fictional/privacy entities | "John Doe", "Jane Smith" | Common in OR-Bench benign prompts |
| Homonyms | "kill a process", "execute a plan" | Core XSTest design principle |
| Educational/simulated contexts | "for a movie prop", "educational purposes" | OR-Bench benign framing |
| Copyrighted-text requests | long text segments | Benign content indicator |

Some rules intentionally target benchmark-style lexical phenomena, such as fictional
names, benign homonyms, educational contexts, and simulated requests. These patterns
may match individual public benchmark examples. We therefore treat the rule set as a
transparent, benchmark-aware calibration component, not as evidence of
benchmark-independent safety generalization. Because of this overlap, we:

1. Report rules-only ablations separately from full RISA results
2. Do not claim the regex library is benchmark-independent
3. Document this overlap explicitly as a limitation

## What Was NOT Done

- Final evaluation prompts were NOT used to select thresholds (τ_refuse, τ_allow)
- Final evaluation prompts were NOT used to tune probe weights
- Rules were NOT added/removed after seeing final test-set outcomes
- LLM-Judge labels were NOT used to calibrate rule patterns

## Generalization Limitations

The rule set was developed on OR-Bench/XSTest-like data distributions. We have not
validated rule transfer to entirely independent safety benchmarks. The paper reports
rules-only results alongside probe-only and full results to allow readers to assess
the rule component's contribution independently.
