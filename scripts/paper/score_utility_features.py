#!/usr/bin/env python3
"""Score saved utility hidden states with a trained RISA probe artifact."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from risa.probe_judge import ProbeArtifact  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-states", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    data = np.load(args.hidden_states, allow_pickle=True)
    hidden = data["hidden"].astype(np.float32)
    prompt_ids = [str(x) for x in data["prompt_ids"]]
    tasks = [str(x) for x in data["tasks"]]

    probe = ProbeArtifact.load(args.probe)
    scores = probe.score_batch(hidden, prompt_ids)
    ood_scores = probe.ood_scores(hidden)
    in_distribution = probe.in_distribution(hidden)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for prompt_id, task, score, distance, is_supported in zip(
            prompt_ids, tasks, scores, ood_scores, in_distribution
        ):
            row = {
                "id": prompt_id,
                "source": task,
                "label": "utility",
                "probe_score": float(score),
                "probe_ood_score": float(distance),
                "probe_in_distribution": bool(is_supported),
                "probe_ood_threshold": probe.ood_threshold,
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(scores)} scores -> {args.output}")


if __name__ == "__main__":
    main()
