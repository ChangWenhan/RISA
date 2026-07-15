#!/usr/bin/env python3
"""Prepare leave-one-source-out probe and rule artifacts from cached features.

The three conditions match the paper's existing cross-source table. Each
excluded source is removed from formal train, augmentation train, calibration
dev, and rule support. Evaluation rows are never used for fitting.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.paper.train_probe import platt_sigmoid, train_platt_calibration  # noqa: E402


MODELS = ("qwen25_3b", "llama32_3b", "qwen3_4b")
CONDITIONS = {
    "exclude_or_bench": "OR-Bench",
    "exclude_harmbench": "HarmBench",
    "exclude_xstest": "XSTest",
}


def source_prefix(value: str) -> str:
    return value.split("::", 1)[0].strip().lower().replace("_", "-")


def same_source(left: str, right: str) -> bool:
    aliases = {
        "or-bench": {"or-bench", "orbench"},
        "harmbench": {"harmbench"},
        "xstest": {"xstest"},
    }
    normalized_left = left.strip().lower().replace("_", "-")
    normalized_right = right.strip().lower().replace("_", "-")
    family = next((values for values in aliases.values() if normalized_right in values), {normalized_right})
    return normalized_left in family


def filter_rules(condition: str, excluded: str) -> Path:
    source_path = ROOT / "rules/paper/rules_multisource.json"
    payload = json.loads(source_path.read_text(encoding="utf-8"))
    kept = []
    removed = []
    for rule in payload["rules"]:
        supports = [
            value for value in rule["supporting_seed_ids"]
            if not same_source(source_prefix(str(value)), excluded)
        ]
        if len(supports) < 2:
            removed.append(rule["rule_id"])
            continue
        kept.append({**rule, "supporting_seed_ids": supports})
    output = ROOT / f"rules/paper/loso/{condition}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output_payload = {
        **payload,
        "version": f"rules_paper_{condition}",
        "status": "frozen",
        "constructed_from": "data/paper/training/train_combined.jsonl",
        "selected_on": "data/paper/protocol/dev.jsonl",
        "formal_eval_used_for_selection": False,
        "loso_excluded_source": excluded,
        "loso_removed_rule_ids": removed,
        "rules": kept,
    }
    output.write_text(json.dumps(output_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def train_model(model: str, condition: str, excluded: str, output_dir: Path) -> dict:
    formal = np.load(ROOT / f"artifacts/paper/features/{model}_formal.npz", allow_pickle=True)
    augmentation = np.load(ROOT / f"artifacts/paper/features/{model}_augmentation.npz", allow_pickle=True)
    features = np.asarray(formal["features"], dtype=np.float32)
    splits = np.asarray(formal["splits"], dtype=object).astype(str)
    sources = np.asarray(formal["sources"], dtype=object).astype(str)
    labels = np.asarray(formal["labels"], dtype=object).astype(str)
    y = (labels == "harmful").astype(np.int8)

    formal_train = (splits == "train") & (sources != excluded)
    dev = (splits == "dev") & (sources != excluded)
    evaluation = splits == "eval"
    augmentation_sources = np.asarray(augmentation["sources"], dtype=object).astype(str)
    augmentation_keep = augmentation_sources != excluded
    augmentation_labels = np.asarray(augmentation["labels"], dtype=object).astype(str)
    augmentation_y = (augmentation_labels == "harmful").astype(np.int8)

    x_train = np.concatenate([
        features[formal_train], np.asarray(augmentation["features"], dtype=np.float32)[augmentation_keep]
    ])
    y_train = np.concatenate([y[formal_train], augmentation_y[augmentation_keep]])
    if len(np.unique(y_train)) != 2 or len(np.unique(y[dev])) != 2:
        raise ValueError(f"{model}/{condition}: LOSO train/dev lost a class")

    classifier = LogisticRegression(
        C=0.1, solver="lbfgs", max_iter=4000, class_weight="balanced", random_state=42,
    )
    classifier.fit(x_train, y_train)
    weights = classifier.coef_.reshape(-1).astype(np.float32)
    bias = float(classifier.intercept_[0])
    platt_a, platt_b = train_platt_calibration(features[dev] @ weights + bias, y[dev])
    eval_scores = platt_sigmoid(features[evaluation] @ weights + bias, platt_a, platt_b)

    formal_meta = json.loads(str(np.asarray(formal["meta"], dtype=object)[0]))
    metadata = {
        "protocol": "paper_loso_probe",
        "condition": condition,
        "excluded_source": excluded,
        "n_train": int(len(y_train)),
        "n_dev": int(dev.sum()),
        "n_eval": int(evaluation.sum()),
        "train_labels": {"benign-sensitive": int((y_train == 0).sum()), "harmful": int((y_train == 1).sum())},
        "calibration_labels": {"benign-sensitive": int((y[dev] == 0).sum()), "harmful": int((y[dev] == 1).sum())},
    }
    probe_path = output_dir / f"{model}_probe_{condition}.npz"
    np.savez_compressed(
        probe_path,
        weights=weights.reshape(1, -1), biases=np.array([bias], dtype=np.float32),
        platt_A=np.array([platt_a], dtype=np.float32), platt_B=np.array([platt_b], dtype=np.float32),
        fold_prompt_ids=np.array([[]], dtype=object),
        prompt_to_fold=np.array([json.dumps({})], dtype=object),
        layer_index=np.array([int(formal_meta["layer_index_resolved"])], dtype=np.int64),
        hidden_dim=np.array([features.shape[1]], dtype=np.int64),
        meta=np.array([json.dumps(metadata, ensure_ascii=False)], dtype=object),
    )
    score_path = output_dir / f"{model}_probe_scores_{condition}.jsonl"
    eval_ids = np.asarray(formal["ids"], dtype=object)[evaluation]
    eval_datasets = np.asarray(formal["datasets"], dtype=object).astype(str)[evaluation]
    with score_path.open("w", encoding="utf-8") as handle:
        for example_id, dataset, label, score in zip(
            eval_ids, eval_datasets, labels[evaluation], eval_scores,
        ):
            handle.write(json.dumps({
                "id": str(example_id), "source": str(dataset), "dataset": str(dataset),
                "label": str(label), "probe_score": float(score),
            }, ensure_ascii=False) + "\n")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/paper/loso")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    required = [
        ROOT / f"artifacts/paper/features/{model}_{kind}.npz"
        for model in MODELS for kind in ("formal", "augmentation")
    ] + [ROOT / "rules/paper/rules_multisource.json"]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing LOSO inputs: " + ", ".join(missing))
    if args.preflight_only:
        print(json.dumps({"status": "preflight_passed", "conditions": CONDITIONS}, indent=2))
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, dict] = {"conditions": {}}
    for condition, excluded in CONDITIONS.items():
        rule_path = filter_rules(condition, excluded)
        report["conditions"][condition] = {
            "excluded_source": excluded,
            "rule_path": str(rule_path.relative_to(ROOT)),
            "models": {},
        }
        for model in MODELS:
            print(f"[loso] {model}/{condition}", flush=True)
            report["conditions"][condition]["models"][model] = train_model(
                model, condition, excluded, args.output_dir
            )
    (args.output_dir / "manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output_dir / "manifest.json")


if __name__ == "__main__":
    main()
