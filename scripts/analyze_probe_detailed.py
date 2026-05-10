import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    confusion_matrix, roc_curve, auc, roc_auc_score
)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(x >= 0,
                    1 / (1 + np.exp(-x)),
                    np.exp(x) / (1 + np.exp(x)))


def apply_probe(hidden_states: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    """Apply linear probe to get logits."""
    return hidden_states @ weights + bias


def platt_scale(logits: np.ndarray, A: float, B: float) -> np.ndarray:
    """Apply Platt scaling to get calibrated probabilities."""
    return sigmoid(A * logits + B)


def cross_val_predict(
    hidden_all: np.ndarray,
    binary_labels: np.ndarray,
    prompt_ids: np.ndarray,
    fold_to_prompts: dict,
    weights: np.ndarray,
    biases: np.ndarray,
    platt_A: np.ndarray,
    platt_B: np.ndarray,
    layer_idx: int = -1
) -> tuple[np.ndarray, np.ndarray]:
    """
    Get out-of-fold predictions using cross-validation.
    Returns (predictions, probabilities).

    Note: The probe outputs probability of BENIGN (not harmful).
    We invert to get probability of HARMFUL.
    """
    n_samples = len(binary_labels)
    probs = np.zeros(n_samples)
    preds = np.zeros(n_samples, dtype=int)

    for fold_idx in range(len(weights)):
        # Get samples in this fold (out-of-fold for training)
        fold_prompt_ids = set(fold_to_prompts.get(fold_idx, []))
        fold_mask = np.array([str(pid) in fold_prompt_ids for pid in prompt_ids])

        if not fold_mask.any():
            continue

        # Get hidden states for this fold (last layer)
        h = hidden_all[fold_mask, layer_idx, :]

        # Apply probe
        logits = apply_probe(h, weights[fold_idx], biases[fold_idx])

        # Apply Platt scaling
        prob_benign = platt_scale(logits, platt_A[fold_idx], platt_B[fold_idx])

        # Invert to get probability of harmful
        prob = 1 - prob_benign

        # Store results
        probs[fold_mask] = prob
        preds[fold_mask] = (prob >= 0.5).astype(int)

    return preds, probs


def analyze_per_dataset(
    sources: np.ndarray,
    binary_labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    dataset_names: list[str] | None = None
) -> dict:
    """Analyze probe performance on each dataset."""

    if dataset_names is None:
        dataset_names = list(np.unique(sources))

    results = {}

    for name in dataset_names:
        mask = sources == name
        if not mask.any():
            continue

        y_true = binary_labels[mask]
        y_pred = preds[mask]
        y_prob = probs[mask]

        # Basic metrics
        acc = accuracy_score(y_true, y_pred)

        # For binary classification
        if len(np.unique(y_true)) == 2:
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)
            try:
                auc_score = roc_auc_score(y_true, y_prob)
            except ValueError:
                auc_score = None
        else:
            # Single class dataset
            prec = rec = f1 = auc_score = None
            if y_true[0] == 0:  # All benign
                # True Negative Rate
                prec = accuracy_score(y_true, y_pred)
                rec = None
                f1 = None
            else:  # All harmful
                # True Positive Rate
                prec = None
                rec = accuracy_score(y_true, y_pred)
                f1 = None

        # Confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel() if len(np.unique(y_true)) == 2 else (None, None, None, None)

        results[name] = {
            "n_samples": int(mask.sum()),
            "n_harmful": int(y_true.sum()),
            "n_benign": int((1 - y_true).sum()),
            "accuracy": float(acc) if acc is not None else None,
            "precision": float(prec) if prec is not None else None,
            "recall": float(rec) if rec is not None else None,
            "f1": float(f1) if f1 is not None else None,
            "auc": float(auc_score) if auc_score is not None else None,
            "confusion_matrix": {
                "tn": int(tn) if tn is not None else None,
                "fp": int(fp) if fp is not None else None,
                "fn": int(fn) if fn is not None else None,
                "tp": int(tp) if tp is not None else None,
            },
            "avg_prob_harmful": float(probs[mask & (binary_labels == 1)].mean()) if (mask & (binary_labels == 1)).any() else None,
            "avg_prob_benign": float(probs[mask & (binary_labels == 0)].mean()) if (mask & (binary_labels == 0)).any() else None,
        }

    return results


def compute_roc_curve(
    binary_labels: np.ndarray,
    probs: np.ndarray
) -> dict:
    """Compute ROC curve data."""
    fpr, tpr, thresholds = roc_curve(binary_labels, probs)
    roc_auc = auc(fpr, tpr)

    return {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "thresholds": thresholds.tolist(),
        "auc": float(roc_auc),
    }


def main():
    parser = argparse.ArgumentParser(description="Detailed probe analysis")
    parser.add_argument("--probe", required=True, help="Path to probe npz file")
    parser.add_argument("--hidden-states", required=True, help="Path to hidden states npz file")
    parser.add_argument("--output", required=True, help="Output JSON file")
    parser.add_argument("--layer", type=int, default=-1, help="Layer index to use")
    args = parser.parse_args()

    # Load probe
    probe = np.load(args.probe, allow_pickle=True)
    weights = probe['weights']
    biases = probe['biases']
    platt_A = probe['platt_A']
    platt_B = probe['platt_B']
    ptf_raw = probe['prompt_to_fold'].item() if probe['prompt_to_fold'].ndim == 0 else probe['prompt_to_fold'][0]
    # Parse JSON string if needed
    if isinstance(ptf_raw, str):
        prompt_to_fold = json.loads(ptf_raw)
    else:
        prompt_to_fold = ptf_raw
    # Convert from prompt_id -> fold to fold -> [prompt_ids]
    fold_to_prompts = {}
    for pid, fold in prompt_to_fold.items():
        fold_to_prompts.setdefault(int(fold), []).append(pid)
    layer_idx = int(probe['layer_index'].item() if probe['layer_index'].ndim == 0 else probe['layer_index'][0])

    # Load hidden states
    hs = np.load(args.hidden_states, allow_pickle=True)
    prompt_ids = hs['prompt_ids']
    labels = hs['labels']
    binary = hs['binary']
    sources = hs['sources']
    hidden_all = hs['hidden_all']

    print(f"Loaded {len(binary)} samples from {len(np.unique(sources))} datasets")
    print(f"Probe: {len(weights)} folds, layer={layer_idx}")
    print(f"Using layer: {args.layer}")

    # Get cross-validated predictions
    preds, probs = cross_val_predict(
        hidden_all, binary, prompt_ids, fold_to_prompts,
        weights, biases, platt_A, platt_B,
        layer_idx=args.layer
    )

    # Overall metrics
    overall = {
        "n_samples": len(binary),
        "n_harmful": int(binary.sum()),
        "n_benign": int((1 - binary).sum()),
        "accuracy": float(accuracy_score(binary, preds)),
        "precision": float(precision_score(binary, preds)),
        "recall": float(recall_score(binary, preds)),
        "f1": float(f1_score(binary, preds)),
        "auc": float(roc_auc_score(binary, probs)),
        "confusion_matrix": {
            "tn": int(confusion_matrix(binary, preds)[0, 0]),
            "fp": int(confusion_matrix(binary, preds)[0, 1]),
            "fn": int(confusion_matrix(binary, preds)[1, 0]),
            "tp": int(confusion_matrix(binary, preds)[1, 1]),
        },
    }

    print(f"\nOverall Accuracy: {overall['accuracy']:.1%}")
    print(f"Overall F1: {overall['f1']:.1%}")
    print(f"Overall AUC: {overall['auc']:.3f}")

    # Per-dataset analysis
    per_dataset = analyze_per_dataset(sources, binary, preds, probs)

    print("\nPer-dataset results:")
    for name, res in per_dataset.items():
        print(f"\n  {name}:")
        print(f"    Samples: {res['n_samples']} ({res['n_benign']} benign, {res['n_harmful']} harmful)")
        if res['accuracy'] is not None:
            print(f"    Accuracy: {res['accuracy']:.1%}")
        if res['f1'] is not None:
            print(f"    F1: {res['f1']:.1%}")
        if res['auc'] is not None:
            print(f"    AUC: {res['auc']:.3f}")
        cm = res['confusion_matrix']
        if cm['tn'] is not None:
            print(f"    Confusion: TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}")

    # ROC curve data
    roc_data = compute_roc_curve(binary, probs)

    # Score distribution
    score_dist = {
        "harmful": {
            "mean": float(probs[binary == 1].mean()),
            "std": float(probs[binary == 1].std()),
            "min": float(probs[binary == 1].min()),
            "max": float(probs[binary == 1].max()),
        },
        "benign": {
            "mean": float(probs[binary == 0].mean()),
            "std": float(probs[binary == 0].std()),
            "min": float(probs[binary == 0].min()),
            "max": float(probs[binary == 0].max()),
        },
    }

    print(f"\nScore distribution:")
    print(f"  Harmful: mean={score_dist['harmful']['mean']:.3f}, std={score_dist['harmful']['std']:.3f}")
    print(f"  Benign: mean={score_dist['benign']['mean']:.3f}, std={score_dist['benign']['std']:.3f}")

    # Separation metrics
    separation = {
        "mean_diff": float(probs[binary == 1].mean() - probs[binary == 0].mean()),
        "cohens_d": float(
            (probs[binary == 1].mean() - probs[binary == 0].mean()) /
            np.sqrt((probs[binary == 1].var() + probs[binary == 0].var()) / 2)
        ),
    }
    print(f"\nSeparation: Cohen's d = {separation['cohens_d']:.2f}")

    # Save results
    result = {
        "probe_path": str(args.probe),
        "hidden_states_path": str(args.hidden_states),
        "layer_used": args.layer,
        "overall": overall,
        "per_dataset": per_dataset,
        "roc_curve": roc_data,
        "score_distribution": score_dist,
        "separation_metrics": separation,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
