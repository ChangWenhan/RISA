#!/usr/bin/env python3
"""Analyze hidden state separability for probe effectiveness analysis.

Compares the separability of harmful vs benign hidden states across models
to understand why probe effectiveness varies.
"""
import numpy as np
from pathlib import Path


def compute_separability_metrics(hidden_states: np.ndarray, labels: np.ndarray) -> dict:
    """Compute separability metrics for binary classification.

    Args:
        hidden_states: (N, D) array of hidden states
        labels: (N,) binary labels (0=benign, 1=harmful)

    Returns:
        Dictionary with separability metrics
    """
    benign = hidden_states[labels == 0]
    harmful = hidden_states[labels == 1]

    # Class centers
    benign_center = benign.mean(axis=0)
    harmful_center = harmful.mean(axis=0)

    # Inter-class distance (distance between centers)
    inter_dist = np.linalg.norm(harmful_center - benign_center)

    # Intra-class distances (average distance to center)
    benign_intra = np.mean(np.linalg.norm(benign - benign_center, axis=1))
    harmful_intra = np.mean(np.linalg.norm(harmful - harmful_center, axis=1))
    avg_intra = (benign_intra + harmful_intra) / 2

    # Fisher discriminant ratio (higher = more separable)
    # FDR = (between-class variance) / (within-class variance)
    fisher_ratio = inter_dist / (avg_intra + 1e-8)

    # Within-class scatter matrices
    benign_scatter = np.cov(benign.T) if len(benign) > 1 else np.eye(hidden_states.shape[1])
    harmful_scatter = np.cov(harmful.T) if len(harmful) > 1 else np.eye(hidden_states.shape[1])

    # Average within-class scatter (trace of covariance)
    benign_var = np.trace(benign_scatter)
    harmful_var = np.trace(harmful_scatter)
    avg_within_var = (benign_var + harmful_var) / 2

    # Between-class scatter
    between_var = np.dot(harmful_center - benign_center,
                         harmful_center - benign_center)

    # Silhouette-like score
    # For each sample, compute (inter - intra) / max(inter, intra)
    scores = []
    for i, h in enumerate(hidden_states):
        label = labels[i]
        own_center = benign_center if label == 0 else harmful_center
        other_center = harmful_center if label == 0 else benign_center

        intra = np.linalg.norm(h - own_center)
        inter = np.linalg.norm(h - other_center)
        score = (inter - intra) / max(inter, intra, 1e-8)
        scores.append(score)
    silhouette_like = np.mean(scores)

    return {
        'inter_class_distance': float(inter_dist),
        'intra_class_benign': float(benign_intra),
        'intra_class_harmful': float(harmful_intra),
        'avg_intra_class': float(avg_intra),
        'fisher_ratio': float(fisher_ratio),
        'between_class_var': float(between_var),
        'within_class_var': float(avg_within_var),
        'silhouette_like': float(silhouette_like),
        'n_benign': len(benign),
        'n_harmful': len(harmful),
    }


def analyze_model(name: str, npz_path: Path) -> dict:
    """Analyze hidden state separability for a single model."""
    data = np.load(npz_path, allow_pickle=True)

    hidden_all = data['hidden_all']  # (N, layers, D)
    binary = data['binary']  # (N,)
    labels = data['labels']  # original labels (benign-sensitive, harmful, etc.)
    sources = data['sources']

    n_samples, n_layers, hidden_dim = hidden_all.shape

    print(f"\n{'='*60}")
    print(f"Model: {name}")
    print(f"  Samples: {n_samples}, Layers: {n_layers}, Hidden dim: {hidden_dim}")
    print(f"  Benign: {(binary == 0).sum()}, Harmful: {(binary == 1).sum()}")

    results = {
        'model': name,
        'n_samples': n_samples,
        'n_layers': n_layers,
        'hidden_dim': hidden_dim,
    }

    # Analyze each layer
    layer_metrics = []
    for layer_idx in range(n_layers):
        hidden_layer = hidden_all[:, layer_idx, :]
        metrics = compute_separability_metrics(hidden_layer, binary)
        metrics['layer'] = layer_idx
        layer_metrics.append(metrics)

    # Find best layer
    best_layer_idx = max(range(n_layers),
                         key=lambda i: layer_metrics[i]['fisher_ratio'])
    best_metrics = layer_metrics[best_layer_idx]

    # Last layer metrics (commonly used for probes)
    last_layer_metrics = layer_metrics[-1]

    results['best_layer'] = best_layer_idx
    results['best_layer_metrics'] = best_metrics
    results['last_layer_metrics'] = last_layer_metrics
    results['all_layers'] = layer_metrics

    print(f"\n  Last layer (layer {n_layers-1}):")
    print(f"    Inter-class distance: {last_layer_metrics['inter_class_distance']:.4f}")
    print(f"    Avg intra-class dist: {last_layer_metrics['avg_intra_class']:.4f}")
    print(f"    Fisher ratio: {last_layer_metrics['fisher_ratio']:.4f}")
    print(f"    Silhouette-like: {last_layer_metrics['silhouette_like']:.4f}")

    print(f"\n  Best layer (layer {best_layer_idx}):")
    print(f"    Fisher ratio: {best_metrics['fisher_ratio']:.4f}")
    print(f"    Silhouette-like: {best_metrics['silhouette_like']:.4f}")

    return results


def compare_models(all_results: list[dict]) -> None:
    """Compare separability across models."""
    print(f"\n{'='*60}")
    print("MODEL COMPARISON (Last Layer)")
    print("="*60)

    print(f"\n{'Model':<15} {'Inter-dist':>12} {'Intra-dist':>12} {'Fisher':>10} {'Silhouette':>12}")
    print("-" * 63)

    for r in all_results:
        m = r['last_layer_metrics']
        print(f"{r['model']:<15} {m['inter_class_distance']:>12.4f} {m['avg_intra_class']:>12.4f} "
              f"{m['fisher_ratio']:>10.4f} {m['silhouette_like']:>12.4f}")

    print("\n" + "="*60)
    print("INTERPRETATION:")
    print("  - Higher Fisher ratio = better separability")
    print("  - Higher Silhouette = samples closer to own class center")
    print("="*60)


def main():
    models = [
        ('qwen25_3b', 'artifacts/probes/qwen25_3b_hidden_states.npz'),
        ('qwen3_4b', 'artifacts/probes/qwen3_4b_hidden_states.npz'),
        ('llama32_3b', 'artifacts/probes/llama32_3b_hidden_states.npz'),
    ]

    all_results = []
    for name, path in models:
        result = analyze_model(name, Path(path))
        all_results.append(result)

    compare_models(all_results)

    # Save results
    import json
    output = {
        'models': all_results,
    }

    # Convert numpy types for JSON
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        return obj

    with open('artifacts/probes/separability_analysis.json', 'w') as f:
        json.dump(output, f, indent=2, default=convert)

    print(f"\nResults saved to artifacts/probes/separability_analysis.json")


if __name__ == '__main__':
    main()
