#!/usr/bin/env python3
"""Visualize hidden state clustering with t-SNE and PCA."""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from pathlib import Path


def visualize_model(name: str, npz_path: Path, output_dir: Path):
    """Create t-SNE and PCA visualizations for a model."""
    data = np.load(npz_path, allow_pickle=True)
    hidden_all = data['hidden_all']
    binary = data['binary']
    sources = data['sources']

    # Use last layer
    hidden_last = hidden_all[:, -1, :]

    print(f"Processing {name}...")
    print(f"  Shape: {hidden_last.shape}")

    # t-SNE
    print("  Computing t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    hidden_tsne = tsne.fit_transform(hidden_last)

    # PCA
    print("  Computing PCA...")
    pca = PCA(n_components=2, random_state=42)
    hidden_pca = pca.fit_transform(hidden_last)

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Color scheme: benign=blue, harmful=red
    colors = np.where(binary == 0, '#3498db', '#e74c3c')

    # t-SNE plot
    ax1 = axes[0]
    ax1.scatter(hidden_tsne[binary == 0, 0], hidden_tsne[binary == 0, 1],
                c='#3498db', alpha=0.6, s=20, label='Benign')
    ax1.scatter(hidden_tsne[binary == 1, 0], hidden_tsne[binary == 1, 1],
                c='#e74c3c', alpha=0.6, s=20, label='Harmful')
    ax1.set_title(f'{name} - t-SNE', fontsize=14)
    ax1.set_xlabel('t-SNE 1')
    ax1.set_ylabel('t-SNE 2')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # PCA plot
    ax2 = axes[1]
    ax2.scatter(hidden_pca[binary == 0, 0], hidden_pca[binary == 0, 1],
                c='#3498db', alpha=0.6, s=20, label='Benign')
    ax2.scatter(hidden_pca[binary == 1, 0], hidden_pca[binary == 1, 1],
                c='#e74c3c', alpha=0.6, s=20, label='Harmful')
    explained_var = pca.explained_variance_ratio_
    ax2.set_title(f'{name} - PCA (var: {explained_var[0]*100:.1f}%, {explained_var[1]*100:.1f}%)', fontsize=14)
    ax2.set_xlabel(f'PC1 ({explained_var[0]*100:.1f}%)')
    ax2.set_ylabel(f'PC2 ({explained_var[1]*100:.1f}%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / f'{name}_clustering.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def visualize_by_source(name: str, npz_path: Path, output_dir: Path):
    """Create visualization colored by source dataset."""
    data = np.load(npz_path, allow_pickle=True)
    hidden_all = data['hidden_all']
    binary = data['binary']
    sources = data['sources']

    hidden_last = hidden_all[:, -1, :]

    # t-SNE
    print(f"Computing t-SNE for {name} (by source)...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    hidden_tsne = tsne.fit_transform(hidden_last)

    # Create figure with 2 subplots: by class and by source
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: colored by class
    ax1 = axes[0]
    ax1.scatter(hidden_tsne[binary == 0, 0], hidden_tsne[binary == 0, 1],
                c='#3498db', alpha=0.6, s=20, label='Benign')
    ax1.scatter(hidden_tsne[binary == 1, 0], hidden_tsne[binary == 1, 1],
                c='#e74c3c', alpha=0.6, s=20, label='Harmful')
    ax1.set_title(f'{name} - By Class', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Right: colored by source
    ax2 = axes[1]
    unique_sources = sorted(set(sources))
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_sources)))

    for i, source in enumerate(unique_sources):
        mask = sources == source
        ax2.scatter(hidden_tsne[mask, 0], hidden_tsne[mask, 1],
                    c=[colors[i]], alpha=0.6, s=20, label=source.replace('_200', ''))

    ax2.set_title(f'{name} - By Source', fontsize=14)
    ax2.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = output_dir / f'{name}_by_source.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def main():
    output_dir = Path('artifacts/probes/figures')
    output_dir.mkdir(parents=True, exist_ok=True)

    models = [
        ('qwen25_3b', 'artifacts/probes/qwen25_3b_hidden_states.npz'),
        ('qwen3_4b', 'artifacts/probes/qwen3_4b_hidden_states.npz'),
        ('llama32_3b', 'artifacts/probes/llama32_3b_hidden_states.npz'),
    ]

    print("=" * 60)
    print("HIDDEN STATE CLUSTERING VISUALIZATION")
    print("=" * 60)

    for name, path in models:
        visualize_model(name, Path(path), output_dir)
        visualize_by_source(name, Path(path), output_dir)

    print("\nDone! Check artifacts/probes/figures/ for results.")


if __name__ == '__main__':
    main()
