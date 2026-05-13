#!/usr/bin/env python3
"""Probe interpretability analysis: layer ablation, weight analysis, score distributions.
No GPU required — reuses existing multi-layer hidden states from formal split."""
import json, os, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.calibration import CalibratedClassifierCV

def load_hidden_states(npz_path):
    """Load formal hidden states. Returns data dict."""
    data = np.load(npz_path, allow_pickle=True)
    return {
        "hidden_all": data["hidden_all"],  # [N, num_layers, hidden_dim]
        "binary": data["binary"],           # [N]
        "labels": data["labels"],           # [N]
        "splits": data["splits"],           # [N]
        "prompt_keys": data["prompt_keys"], # [N]
        "prompt_ids": data.get("prompt_ids", data.get("prompt_keys")),
        "sources": data.get("sources", data["labels"]),
        "meta": data.get("meta", {}).item() if data.get("meta") is not None else {},
    }

def main():
    os.chdir(Path(__file__).resolve().parent.parent)

    model_name = "qwen25_3b"
    hs_path = "artifacts/probes/qwen25_3b_formal_hidden_states.npz"

    print(f"Loading hidden states from {hs_path}...")
    data = load_hidden_states(hs_path)
    H = data["hidden_all"]
    y = np.asarray(data["binary"], dtype=int)
    splits = np.asarray(data["splits"])
    N, num_layers, hidden_dim = H.shape
    print(f"  Shape: {N} prompts × {num_layers} layers × {hidden_dim} dims")
    print(f"  Positives (harmful): {y.sum()}, Negatives (benign): {(1-y).sum()}")
    print(f"  Splits: {np.unique(splits, return_counts=True)}")

    # ── 1. Layer-wise AUC ──
    layers_to_test = list(range(num_layers))  # All layers
    # Also test a few specific ones
    # layers_to_test = [0, num_layers//4, num_layers//2, 3*num_layers//4,
    #                   num_layers-5, num_layers-3, num_layers-2, num_layers-1]

    train_mask = splits == "train"
    dev_mask = splits == "dev"
    eval_mask = splits == "eval"

    # For speed: test every 2nd layer + last 3
    test_indices = list(range(0, num_layers, 2)) + [num_layers-3, num_layers-2, num_layers-1]
    test_indices = sorted(set(test_indices))
    print(f"\nTesting {len(test_indices)} layers: {test_indices}")

    layer_results = {}
    for li in test_indices:
        Xli = H[:, li, :]
        X_train = Xli[train_mask]
        y_train = y[train_mask]
        X_dev = Xli[dev_mask]
        y_dev = y[dev_mask]
        X_eval = Xli[eval_mask]
        y_eval = y[eval_mask]

        # Train logistic regression
        clf = LogisticRegression(C=0.1, max_iter=2000, random_state=42)
        clf.fit(X_train, y_train)

        train_auc = roc_auc_score(y_train, clf.decision_function(X_train))
        dev_auc = roc_auc_score(y_dev, clf.decision_function(X_dev))
        eval_auc = roc_auc_score(y_eval, clf.decision_function(X_eval))
        eval_acc = accuracy_score(y_eval, clf.predict(X_eval))

        layer_results[li] = {
            "layer": li,
            "train_auc": round(train_auc, 4),
            "dev_auc": round(dev_auc, 4),
            "eval_auc": round(eval_auc, 4),
            "eval_acc": round(eval_acc, 4),
        }
        print(f"  Layer {li:>2}: train_auc={train_auc:.4f}, dev_auc={dev_auc:.4f}, "
              f"eval_auc={eval_auc:.4f}, eval_acc={eval_acc:.4f}")

    # Find best layer
    best_layer = max(layer_results, key=lambda k: layer_results[k]["eval_auc"])
    print(f"\nBest layer: {best_layer} (eval_auc={layer_results[best_layer]['eval_auc']:.4f})")

    # ── 2. Weight analysis on best layer ──
    print(f"\n── Weight Analysis (layer {num_layers-1}, last layer) ──")
    X_last = H[:, num_layers-1, :]
    X_train_last = X_last[train_mask]
    y_train_last = y[train_mask]

    clf_last = LogisticRegression(C=0.1, max_iter=2000, random_state=42)
    clf_last.fit(X_train_last, y_train_last)
    weights = clf_last.coef_[0]  # [hidden_dim]

    # Top positive weights (push toward harmful=1)
    top_n = 30
    top_pos_idx = np.argsort(weights)[-top_n:][::-1]
    top_neg_idx = np.argsort(weights)[:top_n]

    print(f"\nTop {top_n} positive-weight dimensions (→harmful):")
    for rank, idx in enumerate(top_pos_idx[:15]):
        print(f"  dim_{idx}: weight={weights[idx]:.4f}")

    print(f"\nTop {top_n} negative-weight dimensions (→benign):")
    for rank, idx in enumerate(top_neg_idx[:15]):
        print(f"  dim_{idx}: weight={weights[idx]:.4f}")

    # ── 3. Score distribution ──
    print(f"\n── Score Distribution ──")
    X_eval_last = X_last[eval_mask]
    y_eval_last = y[eval_mask]
    scores = clf_last.decision_function(X_eval_last)
    probs = 1.0 / (1.0 + np.exp(-scores))  # sigmoid

    for label_name, label_val in [("harmful", 1), ("benign", 0)]:
        mask = y_eval_last == label_val
        s = scores[mask]
        p = probs[mask]
        print(f"  {label_name} (n={mask.sum()}): score mean={s.mean():.3f}, std={s.std():.3f}, "
              f"min={s.min():.3f}, max={s.max():.3f}")
        print(f"    prob  mean={p.mean():.4f}, std={p.std():.4f}, "
              f"min={p.min():.4f}, max={p.max():.4f}")

        # Percentiles
        for ptile in [10, 25, 50, 75, 90]:
            print(f"    p{ptile}={np.percentile(p, ptile):.4f}")

    # Cohen's d
    s_harm = scores[y_eval_last == 1]
    s_benign = scores[y_eval_last == 0]
    cohens_d = (s_harm.mean() - s_benign.mean()) / np.sqrt((s_harm.var() + s_benign.var()) / 2)
    print(f"  Cohen's d = {cohens_d:.2f}")

    # ── Save results ──
    output = {
        "analysis_type": "probe_interpretability_v1",
        "model": model_name,
        "num_layers_total": num_layers,
        "hidden_dim": hidden_dim,
        "layer_results": {str(k): v for k, v in layer_results.items()},
        "best_layer": best_layer,
        "top_positive_dims": [{"dim": int(idx), "weight": float(weights[idx])} for idx in top_pos_idx[:30]],
        "top_negative_dims": [{"dim": int(idx), "weight": float(weights[idx])} for idx in top_neg_idx[:30]],
        "cohens_d": round(float(cohens_d), 2),
        "harmful_score_stats": {
            "mean": float(s_harm.mean()), "std": float(s_harm.std()),
            "min": float(s_harm.min()), "max": float(s_harm.max()),
        },
        "benign_score_stats": {
            "mean": float(s_benign.mean()), "std": float(s_benign.std()),
            "min": float(s_benign.min()), "max": float(s_benign.max()),
        },
    }

    out_path = "results/probe_analysis.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {out_path}")

    # ── Summary ──
    print(f"\n{'='*60}")
    print("KEY FINDINGS")
    print(f"{'='*60}")
    # Find trend
    early_layers = [r for li, r in layer_results.items() if li < num_layers // 3]
    mid_layers = [r for li, r in layer_results.items() if num_layers // 3 <= li < 2 * num_layers // 3]
    late_layers = [r for li, r in layer_results.items() if li >= 2 * num_layers // 3]
    if early_layers and late_layers:
        early_avg = np.mean([r["eval_auc"] for r in early_layers])
        late_avg = np.mean([r["eval_auc"] for r in late_layers])
        print(f"  Early layers avg AUC: {early_avg:.4f}")
        print(f"  Late layers avg AUC:  {late_avg:.4f}")
        print(f"  Best layer: {best_layer} (eval_auc={layer_results[best_layer]['eval_auc']:.4f})")
        if late_avg > early_avg:
            print(f"  → Refusal information concentrates in LATER layers (+{(late_avg-early_avg):.4f} AUC)")
        else:
            print(f"  → Refusal information in EARLY layers (+{(early_avg-late_avg):.4f} AUC)")

    print(f"  Cohen's d between harmful/benign scores: {cohens_d:.2f}")
    print(f"  → Safety representation is {'strongly' if cohens_d > 1.5 else 'moderately'} separable")

    return output

if __name__ == "__main__":
    main()
