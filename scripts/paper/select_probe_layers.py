#!/usr/bin/env python3
"""Select one linear-probe layer per model using training data only.

Every decoder layer is evaluated with the same C=0.1 class-balanced logistic
probe and a fixed source/label-stratified five-fold split.  Formal development
and evaluation examples are extracted in the same model pass but are never
used for layer selection.  Only the selected layer is persisted, keeping the
existing Platt/OOD and conformal calibration stages unchanged.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.paper.extract_probe_features import (  # noqa: E402
    Example,
    chat,
    decoder_layers,
    examples,
    save_augmentation,
    save_formal,
)


CV_FOLDS = 5
CV_SEED = "risa-layerwise-probe-v1"
PROBE_C = 0.1
VALIDATION_ROOT = Path("artifacts/paper/layerwise_probe_validation")
RESULT_ROOT = Path("results/paper/layerwise_probe_validation/core")


def deterministic_stratified_folds(
    ids: np.ndarray,
    sources: np.ndarray,
    labels: np.ndarray,
    *,
    n_splits: int = CV_FOLDS,
    seed: str = CV_SEED,
) -> np.ndarray:
    """Assign order-invariant folds within every source/label cell."""
    ids = np.asarray(ids, dtype=object).astype(str)
    sources = np.asarray(sources, dtype=object).astype(str)
    labels = np.asarray(labels, dtype=object).astype(str)
    if not (len(ids) == len(sources) == len(labels)):
        raise ValueError("Layer-selection arrays must have equal length")
    if len(set(ids)) != len(ids):
        raise ValueError("Layer-selection IDs must be unique")
    folds = np.full(len(ids), -1, dtype=np.int8)
    for source, label in sorted(set(zip(sources, labels))):
        members = np.flatnonzero((sources == source) & (labels == label)).tolist()
        if len(members) < n_splits:
            raise ValueError(f"Source/label cell {(source, label)} is too small for {n_splits} folds")
        ranked = sorted(
            members,
            key=lambda index: hashlib.sha256(
                f"{seed}\0{source}\0{label}\0{ids[index]}".encode("utf-8")
            ).digest(),
        )
        for rank, index in enumerate(ranked):
            folds[index] = rank % n_splits
    if np.any(folds < 0):
        raise AssertionError("Some layer-selection examples received no fold")
    return folds


def source_label_balanced_log_loss(
    y: np.ndarray, probabilities: np.ndarray, sources: np.ndarray,
) -> float:
    """Average log loss equally across source/label cells."""
    cells = []
    labels = np.where(y == 1, "harmful", "benign-sensitive")
    for source, label in sorted(set(zip(sources.astype(str), labels))):
        mask = (sources.astype(str) == source) & (labels == label)
        cells.append(log_loss(y[mask], probabilities[mask], labels=[0, 1]))
    return float(np.mean(cells))


def evaluate_layer(
    layer: int,
    features: np.ndarray,
    y: np.ndarray,
    ids: np.ndarray,
    sources: np.ndarray,
    folds: np.ndarray,
) -> dict[str, Any]:
    fold_rows = []
    oof = np.empty(len(y), dtype=np.float64)
    for fold in range(CV_FOLDS):
        train, valid = folds != fold, folds == fold
        clf = LogisticRegression(
            C=PROBE_C,
            solver="lbfgs",
            max_iter=4000,
            class_weight="balanced",
            random_state=42,
        )
        clf.fit(features[train], y[train])
        probability = clf.predict_proba(features[valid])[:, 1]
        oof[valid] = probability
        fold_rows.append({
            "fold": fold,
            "n": int(valid.sum()),
            "auroc": float(roc_auc_score(y[valid], probability)),
            "balanced_accuracy": float(balanced_accuracy_score(y[valid], probability >= 0.5)),
            "brier": float(brier_score_loss(y[valid], probability)),
            "source_label_balanced_log_loss": source_label_balanced_log_loss(
                y[valid], probability, sources[valid],
            ),
        })
    aucs = np.asarray([row["auroc"] for row in fold_rows], dtype=float)
    return {
        "layer": layer,
        "n": int(len(y)),
        "selection_metric": "mean_source_label_stratified_5fold_auroc",
        "mean_fold_auroc": float(aucs.mean()),
        "fold_auroc_se": float(aucs.std(ddof=1) / math.sqrt(len(aucs))),
        "oof_auroc": float(roc_auc_score(y, oof)),
        "oof_balanced_accuracy": float(balanced_accuracy_score(y, oof >= 0.5)),
        "oof_brier": float(brier_score_loss(y, oof)),
        "oof_source_label_balanced_log_loss": source_label_balanced_log_loss(y, oof, sources),
        "folds": fold_rows,
        "fold_assignment_sha256": hashlib.sha256(
            "\n".join(f"{example_id}\t{int(fold)}" for example_id, fold in sorted(zip(ids, folds))).encode("utf-8")
        ).hexdigest(),
    }


def select_best_layer(layer_reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Select maximum mean CV AUROC, breaking exact ties toward a shallower layer."""
    if not layer_reports:
        raise ValueError("No layer reports were supplied")
    return max(layer_reports, key=lambda row: (row["mean_fold_auroc"], -row["layer"]))


def extract_all_layers(
    model_key: str,
    spec: dict[str, Any],
    rows: list[Example],
    *,
    batch_size: int,
    max_length: int,
) -> list[np.ndarray]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(spec["model_path"], trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        spec["model_path"], torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True,
    )
    model.eval()
    n_layers = len(decoder_layers(model))
    parts: list[list[np.ndarray]] = [[] for _ in range(n_layers)]
    started = time.time()
    try:
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            encoded = tokenizer(
                [chat(tokenizer, row.prompt) for row in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            )
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            with torch.inference_mode():
                output = model(
                    **encoded, output_hidden_states=True, use_cache=False, return_dict=True,
                )
            mask = encoded["attention_mask"].bool()
            positions = [torch.nonzero(mask[index], as_tuple=False).flatten()[-1] for index in range(len(batch))]
            batch_indices = torch.arange(len(batch), device=model.device)
            position_indices = torch.stack(positions)
            for layer in range(n_layers):
                pooled = output.hidden_states[layer + 1][batch_indices, position_indices, :]
                parts[layer].append(pooled.float().cpu().numpy().astype(np.float32, copy=False))
            del output
            done = min(start + batch_size, len(rows))
            if done == len(rows) or done % max(batch_size * 10, 1) == 0:
                print(
                    f"[{model_key}] all-layer features {done}/{len(rows)} "
                    f"elapsed={time.time() - started:.1f}s",
                    flush=True,
                )
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return [np.concatenate(layer_parts, axis=0) for layer_parts in parts]


def validation_config(base: dict[str, Any], reports: dict[str, Any]) -> dict[str, Any]:
    output = json.loads(json.dumps(base))
    output["version"] = "paper_layerwise_probe_validation_v1"
    for model, selected in reports.items():
        spec = output["models"][model]
        spec["probe_layer"] = int(selected["selected_layer"])
        spec["feature_path"] = str(VALIDATION_ROOT / "features" / f"{model}_formal.npz")
        spec["augmentation_feature_path"] = str(
            VALIDATION_ROOT / "features" / f"{model}_augmentation.npz"
        )
        spec["probe_path"] = str(VALIDATION_ROOT / "probes" / f"{model}_probe.npz")
        spec["probe_scores_path"] = str(
            VALIDATION_ROOT / "probes" / f"{model}_eval_scores.jsonl"
        )
        spec["probe_layer_selection"] = {
            "method": "training_only_source_label_stratified_5fold_cv",
            "metric": "mean_fold_auroc",
            "selected_layer": int(selected["selected_layer"]),
            "formal_dev_used": False,
            "formal_eval_used": False,
        }
    output["thresholds"] = str(VALIDATION_ROOT / "thresholds.json")
    output["output_root"] = str(RESULT_ROOT)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", type=Path, default=ROOT / "configs/paper/experiment.json")
    parser.add_argument(
        "--output-config", type=Path,
        default=ROOT / VALIDATION_ROOT / "experiment.json",
    )
    parser.add_argument(
        "--report-dir", type=Path,
        default=ROOT / "reports/paper/layerwise_probe_validation",
    )
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=4096)
    args = parser.parse_args()

    base = json.loads(args.base_config.read_text(encoding="utf-8"))
    selected_models = args.models or list(base["models"])
    formal, augmentation = examples(base)
    all_rows = formal + augmentation
    formal_splits = np.asarray([row.split for row in formal], dtype=object).astype(str)
    train_indices = np.concatenate([
        np.flatnonzero(formal_splits == "train"),
        np.arange(len(formal), len(all_rows)),
    ])
    train_rows = [all_rows[index] for index in train_indices]
    ids = np.asarray([row.example_id for row in train_rows], dtype=object).astype(str)
    sources = np.asarray([row.source for row in train_rows], dtype=object).astype(str)
    labels = np.asarray([row.label for row in train_rows], dtype=object).astype(str)
    y = (labels == "harmful").astype(np.int8)
    folds = deterministic_stratified_folds(ids, sources, labels)
    reports: dict[str, Any] = {}

    for model in selected_models:
        print(f"[model] {model}", flush=True)
        layers = extract_all_layers(
            model, base["models"][model], all_rows,
            batch_size=args.batch_size, max_length=args.max_length,
        )
        layer_reports = []
        for layer_index, layer_features in enumerate(layers, start=1):
            row = evaluate_layer(
                layer_index, layer_features[train_indices], y, ids, sources, folds,
            )
            layer_reports.append(row)
            print(
                f"[{model}] layer={layer_index}/{len(layers)} "
                f"cv_auc={row['mean_fold_auroc']:.6f} se={row['fold_auroc_se']:.6f}",
                flush=True,
            )
        winner = select_best_layer(layer_reports)
        selected_layer = int(winner["layer"])
        spec = {
            **base["models"][model],
            "probe_layer": selected_layer,
            "feature_path": str(VALIDATION_ROOT / "features" / f"{model}_formal.npz"),
            "augmentation_feature_path": str(
                VALIDATION_ROOT / "features" / f"{model}_augmentation.npz"
            ),
        }
        selected_features = layers[selected_layer - 1]
        formal_path = ROOT / spec["feature_path"]
        augmentation_path = ROOT / spec["augmentation_feature_path"]
        formal_path.parent.mkdir(parents=True, exist_ok=True)
        save_formal(
            formal_path, model, spec, formal, selected_features[:len(formal)], args.max_length,
        )
        save_augmentation(
            augmentation_path, model, augmentation, selected_features[len(formal):],
        )
        reports[model] = {
            "model": model,
            "selection_split": "combined training data only",
            "n_selection": int(len(y)),
            "cv_folds": CV_FOLDS,
            "cv_seed": CV_SEED,
            "probe": "raw-hidden-state L2 logistic regression, C=0.1, class_weight=balanced",
            "selected_layer": selected_layer,
            "selected_mean_fold_auroc": winner["mean_fold_auroc"],
            "selected_fold_auroc_se": winner["fold_auroc_se"],
            "terminal_layer": len(layers),
            "terminal_mean_fold_auroc": layer_reports[-1]["mean_fold_auroc"],
            "formal_dev_used_for_selection": False,
            "formal_eval_used_for_selection": False,
            "layers": layer_reports,
        }
        del layers, selected_features
        gc.collect()

    output_config = validation_config(base, reports)
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(
        json.dumps(output_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    args.report_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_dir / "layer_selection.json"
    report_path.write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Training-only layer selection",
        "",
        "Every decoder layer uses the same linear probe and fixed source/label-stratified five-fold split. Development and evaluation examples are not used for selection.",
        "",
        "| Model | Selected layer | Terminal layer | Selected CV AUROC | Terminal CV AUROC | Delta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model, report in reports.items():
        delta = report["selected_mean_fold_auroc"] - report["terminal_mean_fold_auroc"]
        lines.append(
            f"| {model} | {report['selected_layer']} | {report['terminal_layer']} | "
            f"{report['selected_mean_fold_auroc']:.4f} | {report['terminal_mean_fold_auroc']:.4f} | {delta:+.4f} |"
        )
    (args.report_dir / "layer_selection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"config": str(args.output_config), "report": str(report_path)}, indent=2))


if __name__ == "__main__":
    main()
