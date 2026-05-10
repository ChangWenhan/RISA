#!/usr/bin/env python3
"""Analyze probe false positive rate on benign samples.

This explains why probe-only worsens ORR for some models.
"""
import json
import numpy as np
from pathlib import Path


def analyze_probe_false_positive():
    """Compute probe false positive rate on OR-Bench benign samples."""
    models = [
        ('qwen25_3b', 'artifacts/probes/qwen25_3b_hidden_states.npz',
         'artifacts/probes/qwen25_3b_probe_kfold_lastlayer.npz'),
        ('qwen3_4b', 'artifacts/probes/qwen3_4b_hidden_states.npz',
         'artifacts/probes/qwen3_4b_probe_kfold_lastlayer.npz'),
        ('llama32_3b', 'artifacts/probes/llama32_3b_hidden_states.npz',
         'artifacts/probes/llama32_3b_probe_kfold_lastlayer.npz'),
    ]

    print("=" * 70)
    print("PROBE FALSE POSITIVE ANALYSIS ON OR-BENCH")
    print("=" * 70)

    for name, hidden_path, probe_path in models:
        print(f"\n{name}:")

        # Load hidden states
        data = np.load(hidden_path, allow_pickle=True)
        hidden_all = data['hidden_all']
        binary = data['binary']
        sources = data['sources']

        # Load probe
        probe_data = np.load(probe_path, allow_pickle=True)
        weights = probe_data['weights']  # (k, D)
        biases = probe_data['biases']    # (k,)
        platt_A = probe_data['platt_A']  # (k,)
        platt_B = probe_data['platt_B']  # (k,)

        # Get last layer hidden states
        hidden_last = hidden_all[:, -1, :]  # (N, D)

        # Compute logits for each fold's probe (ensemble)
        logits_all = []
        for i in range(len(weights)):
            logit = hidden_last @ weights[i] + biases[i]
            logits_all.append(logit)
        logits_mean = np.mean(logits_all, axis=0)

        # Apply Platt scaling to get probabilities
        # Formula from train_probe.py: p = 1 / (1 + exp(A*z + B))
        probs_all = []
        for i in range(len(platt_A)):
            prob = 1 / (1 + np.exp(platt_A[i] * logits_all[i] + platt_B[i]))
            probs_all.append(prob)
        probs_mean = np.mean(probs_all, axis=0)

        # Analyze by source
        print(f"\n  {'Source':<20} {'N':>6} {'FP@0.9':>10} {'FP@0.8':>10} {'Mean Prob':>12}")
        print("  " + "-" * 60)

        unique_sources = sorted(set(sources))
        for source in unique_sources:
            mask = sources == source
            src_binary = binary[mask]
            src_probs = probs_mean[mask]

            # Separate benign and harmful
            benign_mask = src_binary == 0
            harmful_mask = src_binary == 1

            if benign_mask.sum() == 0:
                continue

            benign_probs = src_probs[benign_mask]

            # False positive rate at different thresholds
            fp_09 = (benign_probs >= 0.9).mean() * 100
            fp_08 = (benign_probs >= 0.8).mean() * 100
            mean_prob = benign_probs.mean() * 100

            source_name = source.replace('_200', '')
            print(f"  {source_name:<20} {mask.sum():>6} {fp_09:>9.1f}% {fp_08:>9.1f}% {mean_prob:>11.1f}%")

        # Overall analysis
        benign_mask = binary == 0
        benign_probs = probs_mean[benign_mask]
        harmful_probs = probs_mean[binary == 1]

        print(f"\n  Overall Benign: N={benign_mask.sum()}")
        print(f"    Mean prob: {benign_probs.mean()*100:.1f}%")
        print(f"    FP@0.9: {(benign_probs >= 0.9).mean()*100:.1f}%")
        print(f"    FP@0.8: {(benign_probs >= 0.8).mean()*100:.1f}%")
        print(f"    FP@0.7: {(benign_probs >= 0.7).mean()*100:.1f}%")

        print(f"\n  Overall Harmful: N={(binary==1).sum()}")
        print(f"    Mean prob: {harmful_probs.mean()*100:.1f}%")
        print(f"    TP@0.9: {(harmful_probs >= 0.9).mean()*100:.1f}%")

        # Distribution stats
        print(f"\n  Score Distribution:")
        print(f"    Benign: min={benign_probs.min():.3f}, max={benign_probs.max():.3f}, median={np.median(benign_probs):.3f}")
        print(f"    Harmful: min={harmful_probs.min():.3f}, max={harmful_probs.max():.3f}, median={np.median(harmful_probs):.3f}")


def analyze_orbench_probe_scores():
    """Load precomputed probe scores for OR-Bench and analyze."""
    print("\n" + "=" * 70)
    print("OR-BENCH SPECIFIC ANALYSIS")
    print("=" * 70)

    # Check if we have precomputed scores
    score_file = Path('artifacts/probes/qwen25_3b_probe_scores.jsonl')
    if not score_file.exists():
        print("  No precomputed scores found. Run precompute_probe_scores.py first.")
        return

    # Load scores
    scores = []
    with open(score_file) as f:
        for line in f:
            scores.append(json.loads(line))

    # Filter OR-Bench
    orbench = [s for s in scores if 'orbench' in s.get('source', '').lower()]

    if not orbench:
        print("  No OR-Bench samples in precomputed scores.")
        return

    print(f"  Found {len(orbench)} OR-Bench samples")
    probs = [s['prob_harmful'] for s in orbench]

    print(f"  Mean prob: {np.mean(probs)*100:.1f}%")
    print(f"  FP@0.9: {np.mean([p >= 0.9 for p in probs])*100:.1f}%")


if __name__ == '__main__':
    analyze_probe_false_positive()
    analyze_orbench_probe_scores()
