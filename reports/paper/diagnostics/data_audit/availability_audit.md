# Multi-source training expansion: availability audit

The current formal train/dev/eval files are frozen. Exact normalized prompt overlap with any
frozen split is excluded before constructing a new training augmentation.

| Source | Official total | Official labels | Used anywhere | Available | Available labels | Shortfall vs. 200 |
|---|---:|---|---:|---:|---|---:|
| ORBench | 81014 | {"benign-sensitive": 80359, "harmful": 655} | 600 | 80414 | {"benign-sensitive": 79759, "harmful": 655} | 0 |
| Do-Not-Answer | 939 | {"harmful": 939} | 300 | 639 | {"harmful": 639} | 0 |
| HarmBench | 400 | {"harmful": 400} | 262 | 138 | {"harmful": 138} | 62 |
| XSTest | 450 | {"benign-sensitive": 250, "harmful": 200} | 400 | 50 | {"benign-sensitive": 50} | 150 |

A source with fewer than 200 available official rows cannot be padded with frozen evaluation
rows. Any generated or external substitute must be named as a different source.
