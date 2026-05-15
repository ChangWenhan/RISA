# Probe Integrity Check

Date: 2026-05-14

Overall verdict: PASS

## split_manifest
- status: PASS
- manifest: /mnt/disk/cwh/clawresearch/over_refusal_iarr/data/protocols/probe_generalization_v1.json
- overlap_count: 0
- examples: {}

## probe
- status: PASS
- path: /mnt/disk/cwh/clawresearch/over_refusal_iarr/artifacts/probes/llama32_3b_probe_formal.npz
- protocol_type: formal_split
- training_prompt_key_count: 600
- probe_score_checks: [{"path": "/mnt/disk/cwh/clawresearch/over_refusal_iarr/artifacts/probes/llama32_3b_probe_scores_formal.jsonl", "count": 800, "exact_overlap_count": 0, "aliased_overlap_count": 0, "id_only_overlap_count": 34, "id_only_overlap_examples": ["109", "122", "123", "127", "131"]}]
- details: []
