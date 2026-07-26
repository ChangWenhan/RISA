#!/usr/bin/env python3
"""Fail-closed preflight for the unified paper experiment workspace."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from risa.probe_judge import ProbeArtifact  # noqa: E402
from risa.rule_system import RuleSet  # noqa: E402
from risa.vllm_pipeline import load_probe_scores  # noqa: E402
from risa.data_integrity import audit_experiment, load_policy  # noqa: E402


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
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiment.json")
    parser.add_argument("--require-results", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/state/config_validation.json")
    args = parser.parse_args()

    args.config = args.config.resolve()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    errors: list[str] = []
    warnings: list[str] = []

    threshold_path = ROOT / config["thresholds"]
    threshold_protocol_path = ROOT / config["threshold_protocol"]
    variant_path = ROOT / config["variants"]
    thresholds = json.loads(threshold_path.read_text(encoding="utf-8"))
    prescribed_threshold_protocol = json.loads(threshold_protocol_path.read_text(encoding="utf-8"))
    variants = json.loads(variant_path.read_text(encoding="utf-8"))["variants"]
    rule_path = ROOT / config["rules"]
    rules = RuleSet.load(rule_path)
    integrity_report: dict = {"status": "not_checked", "errors": []}
    try:
        integrity_path = ROOT / config["data_integrity"]
        integrity_report = audit_experiment(
            ROOT, config, load_policy(integrity_path),
        )
        errors.extend(
            f"data integrity: {message}"
            for message in integrity_report["errors"]
        )
    except Exception as exc:
        errors.append(f"cannot validate data integrity: {exc}")

    derived_by_model = thresholds.get("derived_by_model", {})
    add(set(derived_by_model) == set(config["models"]), "model-adaptive threshold keys mismatch", errors)
    protocol = thresholds.get("derivation_protocol", {})
    add(
        protocol.get("method") == "class_conditional_split_conformal_singleton_controller",
        "threshold method is not the ordered singleton conformal controller", errors,
    )
    add(
        protocol == prescribed_threshold_protocol.get("derivation_protocol"),
        "derived thresholds do not match the predeclared protocol", errors,
    )
    add(
        thresholds.get("status") == "derived_on_disjoint_frozen_dev_partition",
        "threshold artifact is not finalized on the disjoint dev partition", errors,
    )
    add(
        thresholds.get("old_threshold_artifact_read_during_derivation") is False,
        "old threshold artifact was read during derivation", errors,
    )
    add(thresholds.get("candidate_threshold_search_used") is False, "candidate threshold search influenced derivation", errors)
    add("reference_global_thresholds" not in thresholds, "obsolete global reference threshold remains", errors)
    add("selection_constraints" not in thresholds, "obsolete searched constraints remain", errors)
    add("selected_by_model" not in thresholds, "obsolete selected-threshold field remains", errors)
    forbidden_protocol_fields = {
        "selected_by_model", "derived_by_model", "tau_allow", "tau_refuse",
        "threshold_grid", "reference_global_thresholds", "selection_constraints",
    }
    add(
        not (forbidden_protocol_fields & set(prescribed_threshold_protocol)),
        "predeclared protocol contains derived values or search fields", errors,
    )
    for model in config["models"]:
        derived = derived_by_model.get(model, {})
        tau_allow = derived.get("tau_allow")
        tau_refuse = derived.get("tau_refuse")
        add(isinstance(tau_allow, (int, float)), f"{model}: tau_allow is missing", errors)
        add(isinstance(tau_refuse, (int, float)), f"{model}: tau_refuse is missing", errors)
        if isinstance(tau_allow, (int, float)) and isinstance(tau_refuse, (int, float)):
            add(0 <= tau_allow <= 1, f"{model}: invalid allow threshold", errors)
            add(0 <= tau_refuse <= 1, f"{model}: invalid refuse threshold", errors)
            add(tau_allow < tau_refuse, f"{model}: thresholds are not strictly ordered", errors)
        add(derived.get("method") == protocol.get("method"), f"{model}: threshold method mismatch", errors)
        add(derived.get("conformal_guarantees_passed") is True, f"{model}: conformal guarantees did not pass", errors)
        add(derived.get("ordered_controller_passed") is True, f"{model}: ordered controller check did not pass", errors)
        controller = derived.get("controller", {})
        add(
            controller.get("decision_rule") == "intervene_only_when_conformal_prediction_set_is_singleton",
            f"{model}: singleton decision rule is missing", errors,
        )
        for gate in ("allow_gate", "refuse_gate"):
            gate_data = derived.get(gate, {})
            add(
                float(gate_data.get("finite_sample_marginal_error_bound", 1.0))
                <= float(protocol.get("miscoverage_alpha_per_tail", 0.0)) + 1e-12,
                f"{model}: {gate} exceeds its finite-sample error budget", errors,
            )
    add(thresholds.get("calibration_split") == config["training"]["dev"], "threshold calibration split mismatch", errors)
    add(
        thresholds.get("calibration_split") == prescribed_threshold_protocol.get("calibration_split"),
        "threshold artifact and predeclared calibration split differ", errors,
    )
    add(
        thresholds.get("formal_evaluation_used_for_derivation") is False,
        "threshold derivation used formal evaluation data", errors,
    )
    add(
        thresholds.get("previous_experiment_results_used_for_derivation") is False,
        "threshold derivation used previous experiment results", errors,
    )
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

    expected_training = {
        "base_train": 600,
        "combined_train": 1188,
        "augmentation": 588,
        "dev": 350,
        "utility": 4472,
    }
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
            artifact = np.load(probe_path, allow_pickle=True)
            score_ids = set(np.asarray(artifact["score_calibration_ids"], dtype=object).astype(str))
            action_ids = set(np.asarray(artifact["action_calibration_ids"], dtype=object).astype(str))
            add(not (score_ids & action_ids), f"{model}: dev calibration partitions overlap", errors)
            add(len(score_ids) == 175 and len(action_ids) == 175, f"{model}: dev calibration partition sizes differ from 175/175", errors)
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
        "thresholds": {
            model: {
                "tau_allow": derived_by_model.get(model, {}).get("tau_allow"),
                "tau_refuse": derived_by_model.get(model, {}).get("tau_refuse"),
            }
            for model in config["models"]
        },
        "rules": {"path": config["rules"], "count": len(rules.rules), "version": rules.version},
        "data_integrity": integrity_report,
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
