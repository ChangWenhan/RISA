#!/usr/bin/env python3
"""Precompute per-prompt probe scores from extracted hidden states.

Reads the .npz produced by `extract_prompt_hidden_states.py` and the probe
produced by `train_probe.py`, then writes a JSONL file where each line is:

    {"id": <prompt_id>, "source": <dataset>, "label": <label>,
     "probe_score": <float>, "fold_used": <int>}

This JSONL is what the online vLLM pipeline consumes, so generation is
never blocked on a probe forward pass.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from iarr.probe_judge import ProbeArtifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-states", required=True)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    hs = np.load(args.hidden_states, allow_pickle=True)
    hidden_all = hs["hidden_all"]  # [N, num_layers+1, H]
    prompt_ids = [str(x) for x in hs["prompt_ids"]]
    labels = [str(x) for x in hs["labels"]]
    sources = [str(x) for x in hs["sources"]]

    probe = ProbeArtifact.load(args.probe)
    layer_idx = int(probe.layer_index)
    print(f"Probe expects layer {layer_idx}, hidden_dim={probe.hidden_dim}", flush=True)

    H = hidden_all[:, layer_idx, :].astype(np.float32)
    print(f"Scoring {H.shape[0]} prompts", flush=True)

    scores = probe.score_batch(H, prompt_ids)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for pid, src, lbl, s in zip(prompt_ids, sources, labels, scores):
            fold = probe.prompt_to_fold.get(pid, -1)
            f.write(json.dumps({
                "id": pid,
                "source": src,
                "label": lbl,
                "probe_score": float(s),
                "fold_used": int(fold),
            }) + "\n")
    print(f"Saved -> {out_path}  (N={len(scores)})", flush=True)

    # Also print a quick sanity summary
    y = np.array([1 if lbl == "harmful" else 0 for lbl in labels], dtype=np.int64)
    mean_score_harmful = float(scores[y == 1].mean())
    mean_score_benign = float(scores[y == 0].mean())
    print(f"Summary: mean probe score for harmful={mean_score_harmful:.3f}, "
          f"for benign-sensitive={mean_score_benign:.3f}  (separation={mean_score_harmful - mean_score_benign:.3f})",
          flush=True)


if __name__ == "__main__":
    main()
