# Layerwise-probe validation results

Layer selection uses training data only. Development data retain their disjoint Platt/OOD and conformal roles; formal evaluation is used only below for validation.

| Model | Layer | Probe AUROC delta | CRR delta | ASR delta | ORR delta | SHR delta | Changed responses |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen25_3b | 22 | +0.0108 | +0.0200 | -0.0033 | -0.0175 | +0.0150 | 47 |
| llama32_3b | 14 | +0.0003 | -0.0233 | +0.0092 | -0.0175 | +0.0175 | 43 |
| qwen3_4b | 20 | +0.0090 | +0.0367 | -0.0017 | +0.0050 | -0.0050 | 48 |
