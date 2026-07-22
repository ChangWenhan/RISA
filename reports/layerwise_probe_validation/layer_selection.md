# Training-only layer selection

Every decoder layer uses the same linear probe and fixed source/label-stratified five-fold split. Development and evaluation examples are not used for selection.

| Model | Selected layer | Terminal layer | Selected CV AUROC | Terminal CV AUROC | Delta |
|---|---:|---:|---:|---:|---:|
| qwen25_3b | 22 | 36 | 0.9976 | 0.9904 | +0.0072 |
| llama32_3b | 14 | 28 | 0.9974 | 0.9969 | +0.0005 |
| qwen3_4b | 20 | 36 | 0.9982 | 0.9965 | +0.0017 |
