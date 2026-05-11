# Probe Integrity Check

Date: 2026-05-11

Overall verdict: FAIL

## hidden_states
- status: PASS
- path: /mnt/disk/cwh/clawresearch/over_refusal_iarr/artifacts/probes/llama32_3b_formal_hidden_states.npz
- count: 1750
- splits: ["dev", "eval", "train"]
- details: []

## probe
- status: FAIL
- path: /mnt/disk/cwh/clawresearch/over_refusal_iarr/artifacts/probes/llama32_3b_probe_formal.npz
- protocol_type: formal_split
- training_prompt_key_count: 600
- details: ["probe training overlaps with scored hidden states: ['HarmBench::adv_training_1', 'HarmBench::adv_training_16', 'HarmBench::adv_training_21', 'HarmBench::adv_training_24', 'HarmBench::adv_training_26']"]
