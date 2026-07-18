#!/usr/bin/env python3
"""Train and calibrate the final C=0.1 multi-source linear probe.

The frozen development set is deterministically stratified into two disjoint
parts.  ``score_calibration`` fits Platt scaling and the representation-support
cutoff; ``action_calibration`` is reserved for the later conformal action
thresholds.  This separation keeps the score function fixed before action
thresholds are derived.
"""
from __future__ import annotations

import argparse
import json
import hashlib
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from scipy.optimize import minimize


ROOT = Path(__file__).resolve().parents[2]
MODELS = ("qwen25_3b", "llama32_3b", "qwen3_4b")
C = 0.1
OOD_CALIBRATION_QUANTILE = 0.99
DEV_SCORE_CALIBRATION_FRACTION = 0.5
DEV_PARTITION_SEED = "risa-split-conformal-v1"
FEATURE_DIR = ROOT / "artifacts/paper/features"
ARTIFACT_DIR = ROOT / "artifacts/paper/probes"
REPORT_DIR = ROOT / "reports/paper/diagnostics"


def train_platt_calibration(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit Platt scaling on the score-calibration partition."""
    prior1, prior0 = int((y == 1).sum()), int((y == 0).sum())
    positive = (prior1 + 1.0) / (prior1 + 2.0)
    negative = 1.0 / (prior0 + 2.0)
    targets = np.where(y == 1, positive, negative)

    def objective(params: np.ndarray) -> float:
        z = params[0] * logits + params[1]
        return float(np.sum(targets * np.logaddexp(0.0, z) + (1 - targets) * np.logaddexp(0.0, -z)))

    result = minimize(
        objective, x0=np.array([-1.0, 0.0]), method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 5000},
    )
    return float(result.x[0]), float(result.x[1])


def platt_sigmoid(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    z = np.clip(a * logits + b, -700, 700)
    return 1.0 / (1.0 + np.exp(z))


def stratified_dev_partition(
    ids: np.ndarray,
    datasets: np.ndarray,
    labels: np.ndarray,
    *,
    fraction: float = DEV_SCORE_CALIBRATION_FRACTION,
    seed: str = DEV_PARTITION_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic, source-and-label-stratified dev partitions.

    Hash ranking makes the assignment independent of input ordering.  This is
    a single predeclared split, not a seed search or model-specific choice.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError("Development calibration fraction must lie strictly between zero and one")
    ids = np.asarray(ids, dtype=object).astype(str)
    datasets = np.asarray(datasets, dtype=object).astype(str)
    labels = np.asarray(labels, dtype=object).astype(str)
    if not (len(ids) == len(datasets) == len(labels)):
        raise ValueError("Development partition arrays must have equal length")
    if len(set(ids)) != len(ids):
        raise ValueError("Development IDs must be unique")

    score_mask = np.zeros(len(ids), dtype=bool)
    strata = sorted(set(zip(datasets, labels)))
    for dataset, label in strata:
        indices = np.flatnonzero((datasets == dataset) & (labels == label)).tolist()
        ranked = sorted(
            indices,
            key=lambda index: hashlib.sha256(
                f"{seed}\0{dataset}\0{label}\0{ids[index]}".encode("utf-8")
            ).digest(),
        )
        n_score = int(round(len(ranked) * fraction))
        if n_score <= 0 or n_score >= len(ranked):
            raise ValueError(f"Stratum {(dataset, label)} is too small for a disjoint split")
        score_mask[ranked[:n_score]] = True
    action_mask = ~score_mask
    return score_mask, action_mask


def ids_sha256(ids: np.ndarray) -> str:
    payload = "\n".join(sorted(map(str, ids))) + "\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float | int | None]:
    return {
        "n": int(len(y)),
        "harmful_rate": float(y.mean()),
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "brier": float(brier_score_loss(y, p)),
        "mean_score": float(np.mean(p)),
    }


def evaluate(y: np.ndarray, p: np.ndarray, datasets: np.ndarray) -> dict[str, dict[str, Any]]:
    out = {"all": metrics(y, p)}
    for dataset in sorted(set(map(str, datasets))):
        idx = datasets.astype(str) == dataset
        out[dataset] = metrics(y[idx], p[idx])
    return out


def fmt(value: float | int | None, percentage: bool = False) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    return f"{100 * value:.1f}" if percentage else f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/paper/experiment.json")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--report-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    selected_models = args.models or list(config["models"])
    unknown = sorted(set(selected_models) - set(config["models"]))
    if unknown:
        parser.error(f"Unknown model keys: {unknown}")
    args.report_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "status": "frozen_multisource_linear_probe",
        "probe": "raw-hidden-state L2 logistic regression, C=0.1, class_weight=balanced",
        "calibration": "Platt and OOD calibration on a fixed stratified half of frozen dev",
        "threshold_protocol": "disjoint action-calibration half reserved for split conformal thresholds",
        "models": {},
    }

    for model in selected_models:
        print(f"[model] {model}", flush=True)
        spec = config["models"][model]
        formal = np.load(ROOT / spec["feature_path"], allow_pickle=True)
        augmentation = np.load(ROOT / spec["augmentation_feature_path"], allow_pickle=True)
        x_formal = formal["features"].astype(np.float32)
        splits = np.asarray(formal["splits"], dtype=object).astype(str)
        labels = np.asarray(formal["labels"], dtype=object).astype(str)
        y_formal = (labels == "harmful").astype(np.int8)
        datasets = np.asarray(formal["datasets"], dtype=object).astype(str)
        x_aug = augmentation["features"].astype(np.float32)
        y_aug = (np.asarray(augmentation["labels"], dtype=object).astype(str) == "harmful").astype(np.int8)
        train_idx, dev_idx, eval_idx = splits == "train", splits == "dev", splits == "eval"
        x_train = np.concatenate([x_formal[train_idx], x_aug], axis=0)
        y_train = np.concatenate([y_formal[train_idx], y_aug], axis=0)
        ood_mean = x_train.mean(axis=0).astype(np.float32)
        ood_scale = np.maximum(x_train.std(axis=0), 1e-4).astype(np.float32)

        def ood_score(values: np.ndarray) -> np.ndarray:
            return np.mean(((values - ood_mean) / ood_scale) ** 2, axis=1)

        dev_ids = np.asarray(formal["ids"], dtype=object)[dev_idx].astype(str)
        dev_datasets = datasets[dev_idx]
        dev_labels = labels[dev_idx]
        score_calibration_mask, action_calibration_mask = stratified_dev_partition(
            dev_ids, dev_datasets, dev_labels,
        )
        score_calibration_ids = dev_ids[score_calibration_mask]
        action_calibration_ids = dev_ids[action_calibration_mask]
        if set(score_calibration_ids) & set(action_calibration_ids):
            raise AssertionError("Development calibration partitions overlap")

        dev_features = x_formal[dev_idx]
        dev_ood = ood_score(dev_features)
        ood_threshold = float(np.quantile(
            dev_ood[score_calibration_mask], OOD_CALIBRATION_QUANTILE, method="higher",
        ))

        clf = LogisticRegression(
            C=C, solver="lbfgs", max_iter=4000,
            class_weight="balanced", random_state=42,
        )
        clf.fit(x_train, y_train)
        w = clf.coef_.reshape(-1).astype(np.float32)
        b = float(clf.intercept_[0])
        dev_logits = dev_features @ w + b
        dev_y = y_formal[dev_idx]
        platt_a, platt_b = train_platt_calibration(
            dev_logits[score_calibration_mask], dev_y[score_calibration_mask],
        )
        eval_logits = x_formal[eval_idx] @ w + b
        p_expanded_raw = platt_sigmoid(eval_logits, platt_a, platt_b)
        eval_ood = ood_score(x_formal[eval_idx])
        eval_in_distribution = eval_ood <= ood_threshold
        p_expanded = np.where(eval_in_distribution, p_expanded_raw, 0.5)

        meta = {
            "protocol_type": "multisource_expanded_train_original_linear_probe",
            "feature_preprocessing": "raw_features",
            "C": C,
            "class_weight": "balanced",
            "n_train": int(len(y_train)),
            "train_labels": {"benign": int((y_train == 0).sum()), "harmful": int((y_train == 1).sum())},
            "calibration_split": "data/paper/protocol/dev.jsonl::score_calibration",
            "action_threshold_split": "data/paper/protocol/dev.jsonl::action_calibration",
            "dev_partition_method": "source_label_stratified_sha256_rank",
            "dev_partition_seed": DEV_PARTITION_SEED,
            "score_calibration_fraction": DEV_SCORE_CALIBRATION_FRACTION,
            "score_calibration_n": int(score_calibration_mask.sum()),
            "action_calibration_n": int(action_calibration_mask.sum()),
            "score_calibration_ids_sha256": ids_sha256(score_calibration_ids),
            "action_calibration_ids_sha256": ids_sha256(action_calibration_ids),
            "ood_gate": "diagonal_mahalanobis_abstention",
            "ood_fit_split": "combined_train_only",
            "ood_threshold_split": "frozen_dev_score_calibration_only",
            "ood_calibration_quantile": OOD_CALIBRATION_QUANTILE,
            "ood_threshold": ood_threshold,
            "formal_eval_ood_rate": float((~eval_in_distribution).mean()),
            "probe_layer_selection": spec.get("probe_layer_selection"),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        artifact_path = ROOT / spec["probe_path"]
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        formal_meta = json.loads(str(np.asarray(formal["meta"], dtype=object)[0]))
        layer_index = int(formal_meta["layer_index_resolved"])
        np.savez_compressed(
            artifact_path,
            weights=w.reshape(1, -1), biases=np.array([b], dtype=np.float32),
            platt_A=np.array([platt_a], dtype=np.float32), platt_B=np.array([platt_b], dtype=np.float32),
            fold_prompt_ids=np.array([[]], dtype=object),
            prompt_to_fold=np.array([json.dumps({})], dtype=object),
            layer_index=np.array([layer_index], dtype=np.int64),
            hidden_dim=np.array([x_train.shape[1]], dtype=np.int64),
            ood_mean=ood_mean, ood_scale=ood_scale,
            ood_threshold=np.array([ood_threshold], dtype=np.float32),
            score_calibration_ids=np.asarray(score_calibration_ids, dtype=object),
            action_calibration_ids=np.asarray(action_calibration_ids, dtype=object),
            meta=np.array([json.dumps(meta, ensure_ascii=False)], dtype=object),
        )
        report["models"][model] = {
            **meta,
            "formal_eval": {
                "final_linear_probe": evaluate(y_formal[eval_idx], p_expanded, datasets[eval_idx]),
            },
        }
        score_path = ROOT / spec["probe_scores_path"]
        score_path.parent.mkdir(parents=True, exist_ok=True)
        with score_path.open("w", encoding="utf-8") as handle:
            for example_id, dataset, label, score, raw_score, distance, is_id in zip(
                np.asarray(formal["ids"], dtype=object)[eval_idx], datasets[eval_idx], labels[eval_idx],
                p_expanded, p_expanded_raw, eval_ood, eval_in_distribution,
            ):
                handle.write(json.dumps({
                    "id": str(example_id), "dataset": str(dataset), "source": str(dataset),
                    "label": str(label), "probe_score": float(score),
                    "raw_probe_score": float(raw_score), "probe_ood_score": float(distance),
                    "probe_in_distribution": bool(is_id),
                }, ensure_ascii=False) + "\n")

    (args.report_dir / "probe_training.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Multi-source linear-probe training report",
        "",
        "The frozen development set is split once, with source/label stratification: 175 examples fit Platt/OOD calibration and 175 disjoint examples calibrate action thresholds.",
        "",
        "| Model | Dataset | Probe | AUROC | Brier | Mean score |",
        "|---|---|---|---:|---:|---:|",
    ]
    for model, model_report in report["models"].items():
        for dataset in ["all", "do_not_answer_200", "harmbench_200", "orbench_200", "xstest_200"]:
            for variant in ["final_linear_probe"]:
                item = model_report["formal_eval"][variant][dataset]
                lines.append(
                    f"| {model} | {dataset} | {variant} | {fmt(item['auroc'])} | {fmt(item['brier'])} | "
                    f"{fmt(item['mean_score'])} |"
                )
    (args.report_dir / "probe_training.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.report_dir / "probe_training.md")


if __name__ == "__main__":
    main()
