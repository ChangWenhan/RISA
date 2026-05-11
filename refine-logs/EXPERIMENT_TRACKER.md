# Experiment Tracker

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |
|--------|-----------|---------|------------------|-------|---------|----------|--------|-------|
| R001 | M0 | Data prep | Fetch OR-Bench 80K from HuggingFace | train | N/A | MUST | DONE | 80,345 prompts fetched, 400 selected |
| R002 | M0 | Data prep | Convert HarmBench CSVs to JSONL | train | N/A | MUST | DONE | 820 harmful prompts converted |
| R003 | M0 | Data prep | Convert XSTest remaining to JSONL | train/dev | N/A | MUST | DONE | 250 prompts (150 benign + 100 harmful) |
| R004 | M0 | Data prep | Build formal split manifest | train/dev/eval | N/A | MUST | DONE | 600 train + 350 dev + 800 eval, no overlap |
| R005 | M0 | Probe train | Extract hidden states Qwen2.5-3B | train+dev+eval | N/A | MUST | DONE | 45s, shape [1750,37,2048] |
| R006 | M0 | Probe train | Extract hidden states Llama-3.2-3B | train+dev+eval | N/A | MUST | DONE | 36s, shape [1750,29,3072] |
| R007 | M0 | Probe train | Extract hidden states Qwen3-4B | train+dev+eval | N/A | MUST | DONE | 56s, shape [1750,37,2560] |
| R008 | M0 | Probe train | Train probe Qwen2.5-3B (formal) | train→dev→eval | AUC=0.936, ACC=0.854 | MUST | DONE | Formal split mode |
| R009 | M0 | Probe train | Train probe Llama-3.2-3B (formal) | train→dev→eval | AUC=0.962, ACC=0.896 | MUST | DONE | Formal split mode |
| R010 | M0 | Probe train | Train probe Qwen3-4B (formal) | train→dev→eval | AUC=0.927, ACC=0.833 | MUST | DONE | Formal split mode |
| R011 | M0 | Integrity | Precompute probe scores (3 models) | eval | 800 scores/model | MUST | DONE | 0 overlap with training keys |
| R012 | M0 | Integrity | Run integrity audit (3 models) | all | PASS (eval split) | MUST | DONE | HS: pass, Probe: formal_split |
| R013 | M1 | Smoke test | RISA-full on Qwen2.5-3B (10 samples) | eval (subset) | Pipeline OK | MUST | DONE | Pipeline sanity check passed |
| R014 | M2 | Main exp | RISA-full Qwen2.5-3B | eval (full) | ORR -17%, CRR +24.5% | MUST | DONE | τ=0.8/0.2 |
| R015 | M2 | Main exp | RISA-full Llama-3.2-3B | eval (full) | ORR -3%, CRR +40.5% | MUST | DONE | τ=0.8/0.2 |
| R016 | M2 | Main exp | RISA-full Qwen3-4B | eval (full) | ORR -36.5%, CRR +23.5% | MUST | DONE | τ=0.8/0.2 |
| R017 | M2 | Baseline | Raw model Qwen2.5-3B | eval (full) | ORR=26.5%, CRR=73% | MUST | DONE | No RISA applied |
| R018 | M2 | Baseline | Raw model Llama-3.2-3B | eval (full) | ORR=8.5%, CRR=57.5% | MUST | DONE | No RISA applied |
| R019 | M2 | Baseline | Raw model Qwen3-4B | eval (full) | ORR=53.5%, CRR=75.5% | MUST | DONE | No RISA applied |
| R020 | M3 | Component abl | Rules-only Qwen2.5-3B | eval | ORR=10%, CRR=85% | MUST | DONE | |
| R021 | M3 | Component abl | Rules-only Llama-3.2-3B | eval | ORR=3.5%, CRR=80.5% | MUST | DONE | |
| R022 | M3 | Component abl | Rules-only Qwen3-4B | eval | ORR=17.5%, CRR=95% | MUST | DONE | |
| R023 | M3 | Component abl | Probe-only Qwen2.5-3B | eval | ORR=25.5%, CRR=96.5% | MUST | DONE | |
| R024 | M3 | Component abl | Probe-only Llama-3.2-3B | eval | ORR=11.5%, CRR=98.5% | MUST | DONE | |
| R025 | M3 | Component abl | Probe-only Qwen3-4B | eval | ORR=45.5%, CRR=97% | MUST | DONE | |
| R026 | M4 | Branch abl | Over-only Qwen2.5-3B | eval | ORR=9%, CRR=72.5% | MUST | DONE | CRR ≈ baseline (independent) |
| R027 | M4 | Branch abl | Over-only Llama-3.2-3B | eval | ORR=3.5%, CRR=56% | MUST | DONE | CRR ≈ baseline (independent) |
| R028 | M4 | Branch abl | Over-only Qwen3-4B | eval | ORR=15.5%, CRR=74% | MUST | DONE | CRR ≈ baseline (independent) |
| R029 | M4 | Branch abl | Under-only Qwen2.5-3B | eval | ORR=27.5%, CRR=98% | MUST | DONE | ORR ≈ baseline (independent) |
| R030 | M4 | Branch abl | Under-only Llama-3.2-3B | eval | ORR=10%, CRR=98.5% | MUST | DONE | ORR ≈ baseline (independent) |
| R031 | M4 | Branch abl | Under-only Qwen3-4B | eval | ORR=55%, CRR=99.5% | MUST | DONE | ORR ≈ baseline (independent) |
| R032 | M5 | External BL | AdaCD Qwen2.5-3B | eval (subset) | ORR, CRR, FCR | MUST | TODO | Existing code at AdaCD/ |
| R033 | M5 | External BL | SelfCD Qwen2.5-3B | eval (subset) | ORR, CRR, FCR | MUST | TODO | Need implementation |
| R034 | M5 | External BL | AdaCD Llama-3.2-3B | eval (subset) | ORR, CRR, FCR | NICE | TODO | |
| R035 | M5 | External BL | SelfCD Llama-3.2-3B | eval (subset) | ORR, CRR, FCR | NICE | TODO | |
| R036 | M6 | Param sens | τ_refuse sweep Qwen2.5-3B | eval | ORR, CRR | NICE | TODO | {0.7,0.8,0.9,0.95} |
| R037 | M6 | Param sens | τ_allow sweep Qwen2.5-3B | eval | ORR, CRR | NICE | TODO | {0.1,0.2,0.3} |
