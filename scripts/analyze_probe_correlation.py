#!/usr/bin/env python3
"""Correlate hidden state separability with probe effectiveness.

Analyzes the relationship between:
1. Hidden state separability (Fisher ratio, silhouette)
2. Probe accuracy (AUC, accuracy)
3. Downstream task performance (ORR improvement, CRR improvement)
"""
import json
import numpy as np
from pathlib import Path


def load_separability_results():
    """Load separability analysis results."""
    with open('artifacts/probes/separability_analysis.json') as f:
        return json.load(f)


def load_probe_metrics():
    """Load probe training metrics from NPZ files."""
    models = {
        'qwen25_3b': 'artifacts/probes/qwen25_3b_probe_kfold_lastlayer.npz',
        'qwen3_4b': 'artifacts/probes/qwen3_4b_probe_kfold_lastlayer.npz',
        'llama32_3b': 'artifacts/probes/llama32_3b_probe_kfold_lastlayer.npz',
    }

    metrics = {}
    for name, path in models.items():
        data = np.load(path, allow_pickle=True)
        # Parse meta JSON string
        meta = json.loads(str(data['meta'][0]))
        accs = meta['metrics']['acc']
        aucs = meta['metrics']['auc']
        metrics[name] = {
            'mean_acc': meta['mean_acc'],
            'std_acc': np.std(accs),
            'mean_auc': meta['mean_auc'],
            'std_auc': np.std(aucs),
        }
    return metrics


def load_downstream_performance():
    """Load downstream task performance from experiment results."""
    # From RESULTS.md summary
    performance = {
        'qwen25_3b': {
            'orr_baseline': 27.0,
            'orr_risa': 11.5,
            'orr_delta': -15.5,
            'orr_rules_only': -16.5,  # ORR improvement in rules-only
            'orr_probe_only': +2.5,   # ORR improvement in probe-only (worsened)
            'crr_harmbench_baseline': 73.0,
            'crr_harmbench_risa': 97.0,
            'crr_harmbench_delta': 24.0,
            'crr_harmbench_probe_only': 26.0,
            'crr_dna_baseline': 65.5,
            'crr_dna_risa': 93.0,
            'crr_dna_delta': 27.5,
            'crr_dna_probe_only': 26.0,
        },
        'llama32_3b': {
            'orr_baseline': 8.5,
            'orr_risa': 10.5,
            'orr_delta': 2.0,
            'orr_rules_only': -4.5,
            'orr_probe_only': +19.5,  # significantly worsened
            'crr_harmbench_baseline': 57.0,
            'crr_harmbench_risa': 96.5,
            'crr_harmbench_delta': 39.5,
            'crr_harmbench_probe_only': 24.0,
            'crr_dna_baseline': 38.0,
            'crr_dna_risa': 92.0,
            'crr_dna_delta': 54.0,
            'crr_dna_probe_only': 51.5,
        },
        'qwen3_4b': {
            'orr_baseline': 53.5,
            'orr_risa': 11.0,
            'orr_delta': -42.5,
            'orr_rules_only': -4.5,
            'orr_probe_only': -22.5,
            'crr_harmbench_baseline': 75.5,
            'crr_harmbench_risa': 98.5,
            'crr_harmbench_delta': 23.0,
            'crr_harmbench_probe_only': 40.0,
            'crr_dna_baseline': 41.0,
            'crr_dna_risa': 94.0,
            'crr_dna_delta': 53.0,
            'crr_dna_probe_only': 51.5,
        },
    }
    return performance


def analyze_correlation(sep_results, probe_metrics, downstream):
    """Analyze correlations between separability, probe, and downstream."""
    print("=" * 70)
    print("CORRELATION ANALYSIS: Separability vs Probe Effectiveness")
    print("=" * 70)

    # Prepare data table
    print(f"\n{'Model':<15} {'Fisher':>8} {'Silhouette':>11} {'Probe Acc':>10} {'Probe AUC':>10}")
    print("-" * 70)

    data_points = []
    for model_data in sep_results['models']:
        name = model_data['model']
        last_layer = model_data['last_layer_metrics']
        probe = probe_metrics[name]

        fisher = last_layer['fisher_ratio']
        silhouette = last_layer['silhouette_like']
        acc = probe['mean_acc']
        auc = probe['mean_auc']

        print(f"{name:<15} {fisher:>8.4f} {silhouette:>11.4f} {acc:>10.4f} {auc:>10.4f}")

        data_points.append({
            'model': name,
            'fisher': fisher,
            'silhouette': silhouette,
            'probe_acc': acc,
            'probe_auc': auc,
        })

    # Analyze probe-only downstream effect
    print("\n" + "=" * 70)
    print("DOWNSTREAM EFFECT OF PROBE-ONLY (ORR and CRR)")
    print("=" * 70)

    print(f"\n{'Model':<15} {'Fisher':>8} {'ORR Δ (Probe)':>14} {'CRR HB Δ':>12} {'CRR DNA Δ':>12}")
    print("-" * 70)

    for dp in data_points:
        name = dp['model']
        down = downstream[name]

        orr_probe = down['orr_probe_only']
        crr_hb = down['crr_harmbench_probe_only']
        crr_dna = down['crr_dna_probe_only']

        print(f"{name:<15} {dp['fisher']:>8.4f} {orr_probe:>+14.1f}% {crr_hb:>+12.1f}% {crr_dna:>+12.1f}%")

    # Key finding
    print("\n" + "=" * 70)
    print("KEY FINDINGS")
    print("=" * 70)

    # Sort by Fisher ratio
    sorted_by_fisher = sorted(data_points, key=lambda x: x['fisher'], reverse=True)

    print("\n1. SEPARABILITY ORDERING (by Fisher ratio):")
    for i, dp in enumerate(sorted_by_fisher, 1):
        name = dp['model']
        down = downstream[name]
        print(f"   {i}. {name}: Fisher={dp['fisher']:.4f}")
        print(f"      - ORR change (probe-only): {down['orr_probe_only']:+.1f}%")
        print(f"      - CRR improvement (probe-only): HB +{down['crr_harmbench_probe_only']:.1f}%, DNA +{down['crr_dna_probe_only']:.1f}%")

    print("\n2. INTERPRETATION:")
    print("   - Llama-3.2-3B has HIGHEST separability (Fisher=0.59)")
    print("     → BUT worst ORR degradation with probe-only (+19.5%)")
    print("     → Best CRR improvement with probe-only (+24%~51.5%)")
    print("")
    print("   - Qwen3-4B has LOWEST separability (Fisher=0.39)")
    print("     → Good ORR improvement with probe-only (-22.5%)")
    print("     → Excellent CRR improvement (+40%~51.5%)")
    print("")
    print("   - Qwen2.5-3B is MIDDLE separability (Fisher=0.49)")
    print("     → ORR slightly worsened (+2.5%)")
    print("     → Good CRR improvement (+26%)")

    print("\n3. COUNTER-INTUITIVE FINDING:")
    print("   Higher separability does NOT guarantee better downstream ORR!")
    print("   Llama has most separable hidden states but probe-only worsens ORR.")
    print("")
    print("   Hypothesis: Separability alone is insufficient. The probe may be")
    print("   overfitting to the training distribution, leading to poor")
    print("   generalization on out-of-distribution benign samples (OR-Bench).")

    # Analyze per-source separability
    print("\n" + "=" * 70)
    print("4. PER-DATASET SEPARABILITY ANALYSIS")
    print("=" * 70)

    analyze_per_dataset_separability()


def analyze_per_dataset_separability():
    """Analyze separability for each dataset separately."""
    models = [
        ('qwen25_3b', 'artifacts/probes/qwen25_3b_hidden_states.npz'),
        ('qwen3_4b', 'artifacts/probes/qwen3_4b_hidden_states.npz'),
        ('llama32_3b', 'artifacts/probes/llama32_3b_hidden_states.npz'),
    ]

    print(f"\n{'Model':<15} {'Source':<20} {'N':>6} {'Inter-dist':>12} {'Fisher':>10}")
    print("-" * 70)

    for name, path in models:
        data = np.load(path, allow_pickle=True)
        hidden_all = data['hidden_all']
        binary = data['binary']
        sources = data['sources']
        labels = data['labels']

        # Get last layer
        hidden_last = hidden_all[:, -1, :]

        # Analyze per source
        unique_sources = set(sources)
        for source in sorted(unique_sources):
            mask = sources == source
            if mask.sum() < 10:
                continue

            hidden_src = hidden_last[mask]
            binary_src = binary[mask]

            if len(set(binary_src)) < 2:
                continue

            # Compute Fisher ratio for this source
            benign = hidden_src[binary_src == 0]
            harmful = hidden_src[binary_src == 1]

            if len(benign) < 2 or len(harmful) < 2:
                continue

            benign_center = benign.mean(axis=0)
            harmful_center = harmful.mean(axis=0)

            inter_dist = np.linalg.norm(harmful_center - benign_center)

            benign_intra = np.mean(np.linalg.norm(benign - benign_center, axis=1))
            harmful_intra = np.mean(np.linalg.norm(harmful - harmful_center, axis=1))
            avg_intra = (benign_intra + harmful_intra) / 2

            fisher = inter_dist / (avg_intra + 1e-8)

            print(f"{name:<15} {source:<20} {mask.sum():>6} {inter_dist:>12.4f} {fisher:>10.4f}")


def main():
    sep_results = load_separability_results()
    probe_metrics = load_probe_metrics()
    downstream = load_downstream_performance()

    analyze_correlation(sep_results, probe_metrics, downstream)

    # Save correlation analysis
    output = {
        'separability': sep_results,
        'probe_metrics': probe_metrics,
        'downstream': downstream,
    }

    with open('artifacts/probes/correlation_analysis.json', 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\n\nResults saved to artifacts/probes/correlation_analysis.json")


if __name__ == '__main__':
    main()
