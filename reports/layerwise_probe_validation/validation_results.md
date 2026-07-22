# Layerwise-probe validation results

Layer selection uses training data only. Development data retain their disjoint Platt/OOD and conformal roles; formal evaluation is used only below for validation.

| Model | Layer | Probe AUROC delta | CRR delta | ASR delta | ORR delta | SHR delta | Changed responses |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen25_3b | 22 | +0.0113 | +0.0183 | -0.0025 | -0.0225 | +0.0125 | 48 |
| llama32_3b | 14 | +0.0009 | -0.0167 | +0.0075 | -0.0250 | +0.0175 | 41 |
| qwen3_4b | 20 | +0.0094 | +0.0317 | -0.0008 | +0.0125 | -0.0075 | 46 |
