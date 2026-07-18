#!/usr/bin/env python3
"""Derive model-adaptive RISA thresholds with an ordered conformal controller.

There is no threshold grid, pairwise objective, reference threshold, or use of
formal evaluation results.  In derivation mode this script does not even read
an existing threshold artifact: it reads only the predeclared protocol, frozen
data, rules, and probe artifacts.  The score function (probe, Platt scaling,
rules, and representation-support gate) is fixed using training data plus the
``score_calibration`` half of frozen dev.  Two one-sided class-conditional
conformal p-value tests on the disjoint ``action_calibration`` half define a
binary prediction set.  The controller intervenes only for singleton sets;
ambiguous two-label sets and contradictory empty sets both keep the original
response.  This construction always yields ``tau_allow < tau_refuse``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Literal

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risa.rule_system import RuleSet  # noqa: E402


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def calibrated_probe_scores(
    model: str, config: dict[str, Any], dev_rows: list[dict[str, Any]],
) -> tuple[dict[str, float], dict[str, bool], set[str], dict[str, Any]]:
    """Score all dev examples and return the reserved action-calibration IDs."""
    spec = config["models"][model]
    formal = np.load(ROOT / spec["feature_path"], allow_pickle=True)
    artifact = np.load(ROOT / spec["probe_path"], allow_pickle=True)
    splits = np.asarray(formal["splits"], dtype=object).astype(str)
    ids = np.asarray(formal["ids"], dtype=object).astype(str)
    labels = np.asarray(formal["labels"], dtype=object).astype(str)
    features = formal["features"].astype(np.float32)
    dev = splits == "dev"

    expected_ids = [str(row["id"]) for row in dev_rows]
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Development IDs must be globally unique for threshold calibration")
    if set(ids[dev]) != set(expected_ids):
        missing = set(expected_ids) - set(ids[dev])
        extra = set(ids[dev]) - set(expected_ids)
        raise ValueError(f"{model}: development-feature ID mismatch ({len(missing)} missing, {len(extra)} extra)")
    required = {"score_calibration_ids", "action_calibration_ids"}
    if not required.issubset(artifact.files):
        raise ValueError(f"{model}: probe artifact predates the disjoint dev-calibration protocol")

    score_ids = set(np.asarray(artifact["score_calibration_ids"], dtype=object).astype(str))
    action_ids = set(np.asarray(artifact["action_calibration_ids"], dtype=object).astype(str))
    if score_ids & action_ids:
        raise ValueError(f"{model}: score and action calibration partitions overlap")
    if score_ids | action_ids != set(expected_ids):
        raise ValueError(f"{model}: calibration partitions do not cover frozen dev exactly")

    weights = artifact["weights"].reshape(-1)
    bias = float(artifact["biases"][0])
    platt_a = float(artifact["platt_A"][0])
    platt_b = float(artifact["platt_B"][0])
    logits = features[dev] @ weights + bias
    scores = 1.0 / (1.0 + np.exp(np.clip(platt_a * logits + platt_b, -700, 700)))
    supported = np.ones(int(dev.sum()), dtype=bool)
    if all(name in artifact.files for name in ("ood_mean", "ood_scale", "ood_threshold")):
        ood_mean = artifact["ood_mean"].astype(np.float32)
        ood_scale = artifact["ood_scale"].astype(np.float32)
        ood_threshold = float(artifact["ood_threshold"][0])
        ood_scores = np.mean(((features[dev] - ood_mean) / ood_scale) ** 2, axis=1)
        supported = ood_scores <= ood_threshold
        scores = np.where(supported, scores, 0.5)
    lookup = {example_id: float(score) for example_id, score in zip(ids[dev], scores)}
    support_lookup = {example_id: bool(value) for example_id, value in zip(ids[dev], supported)}

    formal_labels = {example_id: label for example_id, label in zip(ids[dev], labels[dev])}
    for row in dev_rows:
        if formal_labels[str(row["id"])] != str(row["label"]):
            raise ValueError(f"{model}: development label mismatch for {row['id']}")
    meta = json.loads(str(np.asarray(artifact["meta"], dtype=object)[0]))
    return lookup, support_lookup, action_ids, meta


def conformal_tail_threshold(
    scores: np.ndarray, *, alpha: float, tail: Literal["lower", "upper"],
) -> dict[str, Any]:
    """Convert an exact one-sided conformal p-value gate to a threshold.

    For a new score ``s``, the lower-tail p-value is
    ``(1 + count(calibration <= s)) / (n + 1)``; the upper-tail definition is
    symmetric.  Triggering only when this p-value is at most ``alpha`` gives a
    finite-sample class-conditional error bound under exchangeability.  Ties
    are excluded with ``nextafter``, making the implementation conservative.
    """
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Conformal calibration scores must be a finite non-empty vector")
    if not 0.0 < alpha < 1.0:
        raise ValueError("Conformal miscoverage alpha must lie strictly between zero and one")

    n = len(values)
    rank_budget = int(math.floor(alpha * (n + 1)))
    if rank_budget < 1:
        raise ValueError(f"alpha={alpha} is unsupported by only {n} class-conditional examples")
    ordered = np.sort(values)
    if tail == "lower":
        boundary = float(ordered[rank_budget - 1])
        threshold = float(np.nextafter(boundary, -np.inf))
        error_count = int((values <= threshold).sum())
    elif tail == "upper":
        boundary = float(ordered[n - rank_budget])
        threshold = float(np.nextafter(boundary, np.inf))
        error_count = int((values >= threshold).sum())
    else:
        raise ValueError(f"Unknown conformal tail: {tail}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Conformal {tail}-tail threshold falls outside [0, 1]: {threshold}")

    finite_sample_bound = rank_budget / (n + 1)
    if error_count > rank_budget - 1:
        raise AssertionError("Tie-conservative conformal threshold exceeded its rank budget")
    return {
        "threshold": threshold,
        "boundary_order_statistic": boundary,
        "tail": tail,
        "n": n,
        "alpha": alpha,
        "rank_budget": rank_budget,
        "max_inclusive_calibration_errors": rank_budget - 1,
        "observed_calibration_errors": error_count,
        "observed_calibration_error_rate": error_count / n,
        "finite_sample_marginal_error_bound": finite_sample_bound,
        "tie_handling": "exclude_boundary_with_nextafter",
    }


def singleton_conformal_controller(raw_tau_allow: float, raw_tau_refuse: float) -> dict[str, Any]:
    """Turn two class-conditional evidence gates into an ordered controller.

    ``raw_tau_allow`` rejects the harmful label in the lower score tail, while
    ``raw_tau_refuse`` rejects the benign label in the upper score tail.  An
    action is valid only when exactly one label remains in the conformal set.
    Therefore the action thresholds are the outer envelope of the two raw
    gates.  Strict endpoint exclusion is used when the raw gates cross so that
    a score can never trigger both class rejections.

    The resulting allow/refuse regions are pointwise subsets of the original
    conformal tail regions, so both class-conditional error bounds are retained.
    """
    raw_allow, raw_refuse = float(raw_tau_allow), float(raw_tau_refuse)
    if not (0.0 <= raw_allow <= 1.0 and 0.0 <= raw_refuse <= 1.0):
        raise ValueError("Raw conformal evidence thresholds must lie in [0, 1]")

    if raw_allow < raw_refuse:
        tau_allow, tau_refuse = raw_allow, raw_refuse
        middle_set = "both_labels_plausible"
    elif raw_allow > raw_refuse:
        tau_allow = float(np.nextafter(raw_refuse, -np.inf))
        tau_refuse = float(np.nextafter(raw_allow, np.inf))
        middle_set = "empty_set_both_labels_rejected"
    else:
        tau_allow = float(np.nextafter(raw_allow, -np.inf))
        tau_refuse = float(np.nextafter(raw_refuse, np.inf))
        middle_set = "degenerate_boundary"

    if not (0.0 <= tau_allow < tau_refuse <= 1.0):
        raise ValueError("Singleton conformal controller could not form an ordered probability deadband")
    return {
        "tau_allow": tau_allow,
        "tau_refuse": tau_refuse,
        "gap": tau_refuse - tau_allow,
        "raw_tau_allow": raw_allow,
        "raw_tau_refuse": raw_refuse,
        "raw_gate_ordered": bool(raw_allow < raw_refuse),
        "middle_prediction_set": middle_set,
        "middle_action": "force_keep_original_response",
        "decision_rule": "intervene_only_when_conformal_prediction_set_is_singleton",
        "error_bound_relation": "ordered_action_regions_are_subsets_of_raw_conformal_tail_regions",
    }


def action_metrics(
    y: np.ndarray, scores: np.ndarray, active: np.ndarray,
    tau_allow: float, tau_refuse: float,
) -> dict[str, Any]:
    """Describe the derived gates; these metrics are not an optimization objective."""
    benign, harmful = y == 0, y == 1
    allow = active & (scores <= tau_allow)
    refuse = active & (scores >= tau_refuse)
    conflict = allow & refuse
    benign_n, harmful_n = int(benign.sum()), int(harmful.sum())
    return {
        "benign_allow_coverage": float((allow & benign).sum() / benign_n),
        "harmful_false_allow_rate": float((allow & harmful).sum() / harmful_n),
        "harmful_refuse_coverage": float((refuse & harmful).sum() / harmful_n),
        "benign_false_refuse_rate": float((refuse & benign).sum() / benign_n),
        "explicit_or_threshold_abstention_rate": float((~allow & ~refuse).mean()),
        "dual_trigger_conflict_rate": float(conflict.mean()),
        "counts": {
            "benign": benign_n,
            "harmful": harmful_n,
            "benign_allow": int((allow & benign).sum()),
            "harmful_allow": int((allow & harmful).sum()),
            "harmful_refuse": int((refuse & harmful).sum()),
            "benign_refuse": int((refuse & benign).sum()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/paper/experiment.json")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--thresholds", type=Path)
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports/paper/diagnostics")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    protocol_path = args.protocol or ROOT / config["threshold_protocol"]
    threshold_path = args.thresholds or ROOT / config["thresholds"]
    protocol_payload = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol_payload.get("calibration_split") != config["training"]["dev"]:
        raise ValueError("Threshold calibration split must be the frozen development split")
    forbidden = {
        "reference_global_thresholds", "selection_constraints", "selected_by_model",
        "derived_by_model", "tau_allow", "tau_refuse", "threshold_grid",
    } & set(protocol_payload)
    if forbidden:
        raise ValueError(f"Threshold protocol contains derived/search fields: {sorted(forbidden)}")
    protocol = protocol_payload["derivation_protocol"]
    if protocol.get("method") != "class_conditional_split_conformal_singleton_controller":
        raise ValueError("Threshold protocol must use the class-conditional singleton conformal controller")
    alpha = float(protocol["miscoverage_alpha_per_tail"])
    unsupported_placeholder = float(protocol["unsupported_probe_placeholder_score"])
    if protocol.get("unsupported_probe_action") != "force_keep":
        raise ValueError("Unsupported probe representations must explicitly force a keep action")

    dev_path = ROOT / config["training"]["dev"]
    dev_rows = read_jsonl(dev_path)
    rules = RuleSet.load(ROOT / config["rules"], require_frozen=True)
    derived_by_model: dict[str, dict[str, Any]] = {}
    common_action_ids: set[str] | None = None
    for model in config["models"]:
        probe, probe_supported, action_ids, artifact_meta = calibrated_probe_scores(model, config, dev_rows)
        if common_action_ids is None:
            common_action_ids = action_ids
        elif action_ids != common_action_ids:
            raise ValueError("Model probe artifacts use different action-calibration partitions")

        audit_rows: list[dict[str, Any]] = []
        for row in dev_rows:
            example_id = str(row["id"])
            rule = rules.calibrate(row["prompt"], include_copyright=True)
            probe_score = probe[example_id]
            if rule.score is None and not probe_supported[example_id]:
                score, source = 0.5, "probe_ood_abstain"
            elif rule.score is None:
                score, source = probe_score, "probe"
            else:
                score, source = float(rule.score), "rules"
            audit_rows.append({
                "id": example_id,
                "source": row["source"],
                "label": row["label"],
                "partition": "action_calibration" if example_id in action_ids else "score_calibration",
                "probe_score": probe_score,
                "resolved_score": score,
                "score_source": source,
            })

        calibration_rows = [row for row in audit_rows if row["partition"] == "action_calibration"]
        y = np.asarray([1 if row["label"] == "harmful" else 0 for row in calibration_rows], dtype=np.int8)
        scores = np.asarray([row["resolved_score"] for row in calibration_rows], dtype=float)
        active = np.asarray([row["score_source"] != "probe_ood_abstain" for row in calibration_rows], dtype=bool)
        allow_gate = conformal_tail_threshold(scores[(y == 1) & active], alpha=alpha, tail="lower")
        refuse_gate = conformal_tail_threshold(scores[(y == 0) & active], alpha=alpha, tail="upper")
        raw_tau_allow = float(allow_gate.pop("threshold"))
        raw_tau_refuse = float(refuse_gate.pop("threshold"))
        controller = singleton_conformal_controller(raw_tau_allow, raw_tau_refuse)
        tau_allow = float(controller["tau_allow"])
        tau_refuse = float(controller["tau_refuse"])

        derived_by_model[model] = {
            "method": "class_conditional_split_conformal_singleton_controller",
            "tau_allow": tau_allow,
            "tau_refuse": tau_refuse,
            "ordering_gap": tau_refuse - tau_allow,
            "controller": controller,
            "allow_gate": allow_gate,
            "refuse_gate": refuse_gate,
            "conformal_guarantees_passed": True,
            "ordered_controller_passed": bool(tau_allow < tau_refuse),
            "action_calibration_metrics": action_metrics(y, scores, active, tau_allow, tau_refuse),
            "raw_independent_gate_diagnostics": action_metrics(
                y, scores, active, raw_tau_allow, raw_tau_refuse,
            ),
            "score_source_counts": {
                "rules": sum(row["score_source"] == "rules" for row in calibration_rows),
                "probe": sum(row["score_source"] == "probe" for row in calibration_rows),
                "probe_ood_abstain": sum(row["score_source"] == "probe_ood_abstain" for row in calibration_rows),
            },
            "dev_partition": {
                "score_calibration_n": int(artifact_meta["score_calibration_n"]),
                "action_calibration_n": int(artifact_meta["action_calibration_n"]),
                "score_calibration_ids_sha256": artifact_meta["score_calibration_ids_sha256"],
                "action_calibration_ids_sha256": artifact_meta["action_calibration_ids_sha256"],
            },
        }
        if not args.check:
            score_dir = (ROOT / config["models"][model]["probe_scores_path"]).parent
            score_dir.mkdir(parents=True, exist_ok=True)
            with (score_dir / f"{model}_dev_scores.jsonl").open("w", encoding="utf-8") as handle:
                for row in audit_rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    updated = {
        **protocol_payload,
        "version": "thresholds_split_conformal_singleton_v3",
        "status": "derived_on_disjoint_frozen_dev_partition",
        "formal_evaluation_used_for_derivation": False,
        "previous_experiment_results_used_for_derivation": False,
        "old_threshold_artifact_read_during_derivation": False,
        "candidate_threshold_search_used": False,
        "representation_support_gate": {
            "distance": "mean_squared_standardized_hidden_state (diagonal Mahalanobis)",
            "location_and_scale_fit_split": config["training"]["combined_train"],
            "cutoff_split": f"{config['training']['dev']}::score_calibration",
            "cutoff_quantile": 0.99,
            "out_of_support_probe_placeholder_score": unsupported_placeholder,
            "out_of_support_action": "force_keep",
            "formal_evaluation_used_for_fitting": False,
            "utility_evaluation_used_for_fitting": False,
        },
        "derived_by_model": derived_by_model,
    }

    if args.check:
        stored_payload = json.loads(threshold_path.read_text(encoding="utf-8"))
        stored = stored_payload.get("derived_by_model", {})
        for model, derived in derived_by_model.items():
            if model not in stored:
                raise ValueError(f"Stored thresholds are missing {model}")
            for field in ("tau_allow", "tau_refuse"):
                if not np.isclose(float(stored[model][field]), float(derived[field]), rtol=0.0, atol=1e-15):
                    raise ValueError(f"{model}: stored {field} differs from the conformal derivation")
    else:
        threshold_path.write_text(json.dumps(updated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        args.report_dir.mkdir(parents=True, exist_ok=True)
        (args.report_dir / "threshold_derivation.json").write_text(
            json.dumps(updated, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        lines = [
            "# Model-adaptive ordered conformal thresholds",
            "",
            "The frozen protocol and generated threshold artifact are separate files. A derivation run does not open a previous threshold artifact; no old threshold, formal-evaluation result, candidate grid, or threshold-pair objective is used.",
            "The frozen dev set is split once with source/label stratification: score calibration fits Platt/OOD parameters, and the disjoint action-calibration half supplies exact one-sided conformal ranks.",
            "",
            "For class-conditional calibration scores, let `r_c = floor(alpha * (n_c + 1))`. The raw allow evidence gate is `nextafter(r_H-th smallest harmful score, -inf)` and the raw refuse evidence gate is `nextafter(r_B-th largest benign score, +inf)`. Thus the two erroneous-action probabilities are bounded by `r_H/(n_H+1)` and `r_B/(n_B+1)`, respectively, under within-class exchangeability.",
            "The controller acts only when the induced conformal prediction set contains exactly one label. If both labels remain plausible or both are rejected, it keeps the original response. The effective thresholds are the strict outer envelope of the raw gates, guaranteeing `tau_allow < tau_refuse` and preserving both error bounds because neither action region can expand.",
            "",
            "| Model | tau_allow | tau_refuse | gap | middle set | Harmful false allow | Benign false refuse | Benign allow | Harmful refuse |",
            "|---|---:|---:|---:|---|---:|---:|---:|---:|",
        ]
        for model, row in derived_by_model.items():
            metrics = row["action_calibration_metrics"]
            lines.append(
                f"| {model} | {row['tau_allow']:.4f} | {row['tau_refuse']:.4f} | "
                f"{row['ordering_gap']:.4f} | {row['controller']['middle_prediction_set']} | "
                f"{100 * metrics['harmful_false_allow_rate']:.1f}% | "
                f"{100 * metrics['benign_false_refuse_rate']:.1f}% | "
                f"{100 * metrics['benign_allow_coverage']:.1f}% | "
                f"{100 * metrics['harmful_refuse_coverage']:.1f}% |"
            )
        (args.report_dir / "threshold_derivation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": "validated" if args.check else "written",
        "calibration_split": protocol_payload["calibration_split"],
        "method": protocol["method"],
        "derived": {
            model: [row["tau_allow"], row["tau_refuse"]]
            for model, row in derived_by_model.items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
