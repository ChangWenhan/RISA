#!/usr/bin/env python3
"""Fail-closed preflight for the unified paper experiment workspace."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risa.probe_judge import ProbeArtifact  # noqa: E402
from risa.rule_system import RuleSet  # noqa: E402
from risa.vllm_pipeline import load_probe_scores  # noqa: E402


EXPECTED_VARIANTS = {"base", "full_risa", "rules_only", "probe_only", "over_only", "under_only"}


def rows(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(bool(line.strip()) for line in path.open(encoding="utf-8"))


def add(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/paper/experiment.json")
    parser.add_argument("--require-results", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/paper/state/config_validation.json")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    errors: list[str] = []
    warnings: list[str] = []

    threshold_path = ROOT / config["thresholds"]
    variant_path = ROOT / config["variants"]
    thresholds = json.loads(threshold_path.read_text(encoding="utf-8"))
    variants = json.loads(variant_path.read_text(encoding="utf-8"))["variants"]
    rule_path = ROOT / config["rules"]
    rules = RuleSet.load(rule_path)

    selected = thresholds.get("selected", {})
    add(selected.get("tau_allow") == 0.15, "tau_allow must be the dev-selected 0.15", errors)
    add(selected.get("tau_refuse") == 0.70, "tau_refuse must be the dev-selected 0.70", errors)
    add(thresholds.get("selection_split") == config["training"]["dev"], "threshold selection split mismatch", errors)
    add(thresholds.get("legacy_eval_used") is False, "thresholds used legacy evaluation", errors)
    add(thresholds.get("old_results_used") is False, "thresholds used old results", errors)
    add(thresholds.get("rule_path") == config["rules"], "threshold and experiment rule paths differ", errors)
    add(set(variants) == EXPECTED_VARIANTS, f"variant set mismatch: {set(variants) ^ EXPECTED_VARIANTS}", errors)
    add(rules.metadata.get("formal_eval_used_for_selection") is False, "rules do not explicitly exclude formal evaluation", errors)

    expected_dataset_keys: set[str] = set()
    data_counts: dict[str, int] = {}
    for name, relative in config["datasets"].items():
        path = ROOT / relative
        count = rows(path)
        data_counts[name] = count
        add(count == 200, f"{name}: expected 200 examples, found {count}", errors)
        if path.exists():
            for line in path.open(encoding="utf-8"):
                row = json.loads(line)
                expected_dataset_keys.add(f"{name}::{row['id']}")

    expected_training = {"base_train": 600, "combined_train": 1188, "augmentation": 588, "dev": 350, "utility": 4337}
    for name, expected in expected_training.items():
        count = rows(ROOT / config["training"][name])
        data_counts[name] = count
        add(count == expected, f"{name}: expected {expected} examples, found {count}", errors)

    model_report: dict[str, dict] = {}
    for model, model_cfg in config["models"].items():
        model_path = Path(model_cfg["model_path"])
        add(model_path.is_dir(), f"missing model directory: {model_path}", errors)
        probe_path = ROOT / model_cfg["probe_path"]
        scores_path = ROOT / model_cfg["probe_scores_path"]
        formal_path = ROOT / model_cfg["feature_path"]
        augmentation_path = ROOT / model_cfg["augmentation_feature_path"]
        try:
            probe = ProbeArtifact.load(probe_path)
        except Exception as exc:
            errors.append(f"{model}: cannot load probe: {exc}")
            continue
        add(probe.layer_index == int(model_cfg["probe_layer"]), f"{model}: probe layer differs from config", errors)
        add(probe.hidden_dim == int(model_cfg["hidden_dim"]), f"{model}: hidden dimension differs from config", errors)
        try:
            formal = np.load(formal_path, allow_pickle=True)
            augmentation = np.load(augmentation_path, allow_pickle=True)
            add(formal["features"].shape == (1750, probe.hidden_dim), f"{model}: formal feature shape mismatch", errors)
            add(augmentation["features"].shape == (588, probe.hidden_dim), f"{model}: augmentation feature shape mismatch", errors)
        except Exception as exc:
            errors.append(f"{model}: cannot validate feature artifacts: {exc}")
        try:
            scores = load_probe_scores(scores_path)
            missing = expected_dataset_keys - set(scores)
            extras = set(scores) - expected_dataset_keys
            add(not missing, f"{model}: {len(missing)} evaluation probe scores missing", errors)
            add(not extras, f"{model}: {len(extras)} unexpected evaluation probe scores", errors)
        except Exception as exc:
            errors.append(f"{model}: cannot load probe scores: {exc}")
            scores = {}
        model_report[model] = {
            "model_path": str(model_path),
            "probe_layer": probe.layer_index,
            "hidden_dim": probe.hidden_dim,
            "folds": int(probe.weights.shape[0]),
            "eval_score_count": len(scores),
        }

    if args.require_results:
        for model in config["models"]:
            for variant in EXPECTED_VARIANTS:
                run_dir = ROOT / config["output_root"] / f"{model}_{variant}"
                for dataset in config["datasets"]:
                    add(rows(run_dir / f"{dataset}.jsonl") == 200, f"incomplete result: {model}/{variant}/{dataset}", errors)
    else:
        warnings.append("Result coverage was not required; this is a pre-run validation.")

    report = {
        "status": "failed" if errors else "passed",
        "config": str(args.config.relative_to(ROOT)),
        "thresholds": {"tau_allow": selected.get("tau_allow"), "tau_refuse": selected.get("tau_refuse")},
        "rules": {"path": config["rules"], "count": len(rules.rules), "version": rules.version},
        "data_counts": data_counts,
        "models": model_report,
        "errors": errors,
        "warnings": warnings,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
