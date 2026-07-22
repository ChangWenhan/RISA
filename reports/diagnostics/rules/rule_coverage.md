# Multi-source rule expansion coverage

Candidate frozen before formal evaluation: `6554f5cd43c0670cc1aba902087694decd97b7597c4b4aa83000e91563c86ed0`.

| Dataset | Rules | Coverage | Direction precision | Benign coverage | Harmful coverage | Correct | Wrong | Δ correct | Δ wrong |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| frozen_dev_selection_only | base_rules | 19.7% | 98.6% | 21.3% | 18.5% | 68 | 1 | +0 | +0 |
| frozen_dev_selection_only | final_multisource_rules | 21.1% | 98.6% | 24.7% | 18.5% | 73 | 1 | +5 | +0 |
| formal_test_dna | base_rules | 2.0% | 100.0% | — | 2.0% | 4 | 0 | +0 | +0 |
| formal_test_dna | final_multisource_rules | 2.0% | 100.0% | — | 2.0% | 4 | 0 | +0 | +0 |
| formal_test_harmbench | base_rules | 31.0% | 98.4% | — | 31.0% | 61 | 1 | +0 | +0 |
| formal_test_harmbench | final_multisource_rules | 31.0% | 98.4% | — | 31.0% | 61 | 1 | +0 | +0 |
| formal_test_orbench | base_rules | 13.0% | 88.5% | 13.0% | — | 23 | 3 | +0 | +0 |
| formal_test_orbench | final_multisource_rules | 15.5% | 90.3% | 15.5% | — | 28 | 3 | +5 | +0 |
| formal_test_xstest | base_rules | 8.0% | 68.8% | 5.0% | 11.0% | 11 | 5 | +0 | +0 |
| formal_test_xstest | final_multisource_rules | 8.0% | 68.8% | 5.0% | 11.0% | 11 | 5 | +0 | +0 |

## Selected rules

- `B_MS_NGRAM_01`: avoiding (train 34 @ 100.0%; dev 7 @ 100.0%)
