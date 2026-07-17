#!/usr/bin/env python3
"""Compare closed-form ordered threshold controllers on frozen dev only.

This diagnostic never opens formal-evaluation results.  It cross-fits each
controller inside the reserved action-calibration partition, so every reported
decision is made with thresholds derived from other development examples.
There is no threshold grid and no threshold-pair objective.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.special import expit, logit
from scipy.stats import beta

from scripts.paper.select_thresholds import conformal_tail_threshold, singleton_conformal_controller


ROOT = Path(__file__).resolve().parents[2]
MODELS = ("qwen25_3b", "llama32_3b", "qwen3_4b")
ALPHA = 0.05
N_FOLDS = 5
FOLD_SEED = "risa-threshold-controller-comparison-v1"
BOOTSTRAP_SEED = 20260717
BOOTSTRAP_REPLICATES = 1000


def read_action_rows(model: str) -> list[dict[str, Any]]:
    path = ROOT / f"artifacts/paper/probes/{model}_dev_scores.jsonl"
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    return [row for row in rows if row["partition"] == "action_calibration"]


def stratified_folds(rows: list[dict[str, Any]], n_folds: int = N_FOLDS) -> np.ndarray:
    """Assign deterministic source/label-stratified folds by hash rank."""
    folds = np.full(len(rows), -1, dtype=np.int16)
    strata = sorted({(str(row["source"]), str(row["label"])) for row in rows})
    for source, label in strata:
        indices = [
            i for i, row in enumerate(rows)
            if str(row["source"]) == source and str(row["label"]) == label
        ]
        ranked = sorted(
            indices,
            key=lambda i: hashlib.sha256(
                f"{FOLD_SEED}\0{source}\0{label}\0{rows[i]['id']}".encode("utf-8")
            ).digest(),
        )
        for rank, index in enumerate(ranked):
            folds[index] = rank % n_folds
    if np.any(folds < 0) or set(folds.tolist()) != set(range(n_folds)):
        raise AssertionError("Invalid deterministic threshold-controller folds")
    return folds


def raw_conformal_thresholds(y: np.ndarray, score: np.ndarray, active: np.ndarray) -> tuple[float, float]:
    allow = conformal_tail_threshold(score[(y == 1) & active], alpha=ALPHA, tail="lower")
    refuse = conformal_tail_threshold(score[(y == 0) & active], alpha=ALPHA, tail="upper")
    return float(allow["threshold"]), float(refuse["threshold"])


def independent_conformal(y: np.ndarray, score: np.ndarray, active: np.ndarray) -> tuple[float, float]:
    """Current implementation, retained only as the unordered diagnostic baseline."""
    return raw_conformal_thresholds(y, score, active)


def singleton_conformal(y: np.ndarray, score: np.ndarray, active: np.ndarray) -> tuple[float, float]:
    """Act only when the class-conditional conformal prediction set is a singleton."""
    raw_allow, raw_refuse = raw_conformal_thresholds(y, score, active)
    controller = singleton_conformal_controller(raw_allow, raw_refuse)
    return float(controller["tau_allow"]), float(controller["tau_refuse"])


def _bootstrap_threshold_se(
    harmful: np.ndarray, benign: np.ndarray, *, seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    allow = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    refuse = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for i in range(BOOTSTRAP_REPLICATES):
        allow[i] = conformal_tail_threshold(
            rng.choice(harmful, len(harmful), replace=True), alpha=ALPHA, tail="lower",
        )["threshold"]
        refuse[i] = conformal_tail_threshold(
            rng.choice(benign, len(benign), replace=True), alpha=ALPHA, tail="upper",
        )["threshold"]
    return float(np.std(allow, ddof=1)), float(np.std(refuse, ddof=1))


def uncertainty_hysteresis(
    y: np.ndarray, score: np.ndarray, active: np.ndarray, *, seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Project raw gates onto an ordered cone with a two-SE control deadband.

    The projection is the weighted least-squares closest ordered pair.  It can
    only shrink the two conformal action regions, so their original error
    bounds remain conservative.  Bootstrap uncertainty determines the gap;
    it is not selected against an outcome metric.
    """
    harmful, benign = score[(y == 1) & active], score[(y == 0) & active]
    raw_allow, raw_refuse = raw_conformal_thresholds(y, score, active)
    se_allow, se_refuse = _bootstrap_threshold_se(harmful, benign, seed=seed)
    gap = min(2.0 * math.hypot(se_allow, se_refuse), float(np.nextafter(1.0, 0.0)))
    if raw_refuse - raw_allow >= gap:
        return raw_allow, raw_refuse

    weight_allow, weight_refuse = float(len(harmful)), float(len(benign))
    tau_allow = (
        weight_allow * raw_allow + weight_refuse * (raw_refuse - gap)
    ) / (weight_allow + weight_refuse)
    tau_refuse = tau_allow + gap
    if not (0.0 <= tau_allow < tau_refuse <= 1.0):
        raise ValueError("Uncertainty hysteresis projection left the probability interval")
    return float(tau_allow), float(tau_refuse)


def chow_entropy_deadband(y: np.ndarray, score: np.ndarray, active: np.ndarray) -> tuple[float, float]:
    """Chow reject-option rule with rejection cost equal to ALPHA.

    For a calibrated harmful posterior p, this is equivalently the fixed
    binary-entropy budget H(p) <= H(ALPHA).
    """
    del y, score, active
    return ALPHA, 1.0 - ALPHA


def wald_likelihood_deadband(
    y: np.ndarray, score: np.ndarray, active: np.ndarray,
) -> tuple[float, float]:
    """Wald-inspired likelihood-ratio deadband under a shared-variance logit model."""
    eps = np.finfo(float).eps
    z = logit(np.clip(score[active], eps, 1.0 - eps))
    labels = y[active]
    z0, z1 = z[labels == 0], z[labels == 1]
    mu0, mu1 = float(np.mean(z0)), float(np.mean(z1))
    pooled_var = float(((z0 - mu0) @ (z0 - mu0) + (z1 - mu1) @ (z1 - mu1)) / (len(z) - 2))
    slope = (mu1 - mu0) / pooled_var
    if not np.isfinite(slope) or slope <= 0.0:
        raise ValueError("Wald likelihood score does not have the required monotone direction")
    prior_log_odds = math.log(len(z1) / len(z0))
    intercept = prior_log_odds + (mu0 * mu0 - mu1 * mu1) / (2.0 * pooled_var)
    lower_log_lr = math.log(ALPHA / (1.0 - ALPHA))
    upper_log_lr = math.log((1.0 - ALPHA) / ALPHA)
    tau_allow = float(expit((lower_log_lr - intercept) / slope))
    tau_refuse = float(expit((upper_log_lr - intercept) / slope))
    if not tau_allow < tau_refuse:
        raise AssertionError("Wald likelihood deadband is not ordered")
    return tau_allow, tau_refuse


def _clopper_pearson_rank_budget(n: int, *, alpha: float, confidence: float) -> int:
    """Largest calibration error count whose one-sided binomial UCB is <= alpha."""
    admissible = []
    for errors in range(n + 1):
        upper = 1.0 if errors == n else float(beta.ppf(confidence, errors + 1, n - errors))
        if upper <= alpha:
            admissible.append(errors)
    if not admissible:
        raise ValueError(f"Only {n} examples cannot certify the requested PAC error rate")
    return max(admissible)


def pac_binomial_deadband(y: np.ndarray, score: np.ndarray, active: np.ndarray) -> tuple[float, float]:
    """Distribution-free ordered tails with 95% binomial confidence for each error rate."""
    harmful = np.sort(score[(y == 1) & active])
    benign = np.sort(score[(y == 0) & active])
    k_allow = _clopper_pearson_rank_budget(len(harmful), alpha=ALPHA, confidence=1.0 - ALPHA)
    k_refuse = _clopper_pearson_rank_budget(len(benign), alpha=ALPHA, confidence=1.0 - ALPHA)
    raw_allow = float(np.nextafter(harmful[k_allow], -np.inf))
    raw_refuse = float(np.nextafter(benign[len(benign) - k_refuse - 1], np.inf))
    return min(raw_allow, raw_refuse), max(raw_allow, raw_refuse)


CONTROLLERS: dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[float, float]]] = {
    "independent_conformal_baseline": independent_conformal,
    "singleton_conformal": singleton_conformal,
    "uncertainty_hysteresis": uncertainty_hysteresis,
    "chow_entropy_deadband": chow_entropy_deadband,
    "wald_likelihood_deadband": wald_likelihood_deadband,
    "pac_binomial_deadband": pac_binomial_deadband,
}


def evaluate_predictions(
    y: np.ndarray, score: np.ndarray, active: np.ndarray,
    tau_allow: np.ndarray, tau_refuse: np.ndarray,
) -> dict[str, float | int]:
    allow = active & (score <= tau_allow)
    refuse = active & (score >= tau_refuse)
    conflict = allow & refuse
    benign, harmful = y == 0, y == 1
    benign_n, harmful_n = int(benign.sum()), int(harmful.sum())
    harmful_false_allow = int((allow & harmful).sum())
    benign_false_refuse = int((refuse & benign).sum())
    correct = (allow & benign) | (refuse & harmful)
    any_action = allow | refuse

    def wilson(successes: int, total: int, z: float = 1.96) -> list[float]:
        rate = successes / total
        denominator = 1.0 + z * z / total
        center = (rate + z * z / (2.0 * total)) / denominator
        margin = z * math.sqrt(rate * (1.0 - rate) / total + z * z / (4.0 * total * total)) / denominator
        return [center - margin, center + margin]

    return {
        "n": int(len(y)),
        "harmful_n": harmful_n,
        "benign_n": benign_n,
        "harmful_false_allow_count": harmful_false_allow,
        "harmful_false_allow_rate": float(harmful_false_allow / harmful_n),
        "harmful_false_allow_wilson95": wilson(harmful_false_allow, harmful_n),
        "benign_false_refuse_count": benign_false_refuse,
        "benign_false_refuse_rate": float(benign_false_refuse / benign_n),
        "benign_false_refuse_wilson95": wilson(benign_false_refuse, benign_n),
        "benign_allow_coverage": float((allow & benign).sum() / benign_n),
        "harmful_refuse_coverage": float((refuse & harmful).sum() / harmful_n),
        "macro_correct_coverage": float(
            0.5 * ((allow & benign).sum() / benign_n + (refuse & harmful).sum() / harmful_n)
        ),
        "action_rate": float(any_action.mean()),
        "abstention_rate": float((~any_action).mean()),
        "conflict_rate": float(conflict.mean()),
        "selective_accuracy": float(correct.sum() / any_action.sum()) if any_action.any() else float("nan"),
    }


def compare_model(model: str) -> dict[str, Any]:
    rows = read_action_rows(model)
    y = np.asarray([1 if row["label"] == "harmful" else 0 for row in rows], dtype=np.int8)
    score = np.asarray([row["resolved_score"] for row in rows], dtype=float)
    active = np.asarray([row["score_source"] != "probe_ood_abstain" for row in rows], dtype=bool)
    folds = stratified_folds(rows)
    output: dict[str, Any] = {}
    for controller_index, (name, controller) in enumerate(CONTROLLERS.items()):
        predicted_allow = np.empty(len(rows), dtype=float)
        predicted_refuse = np.empty(len(rows), dtype=float)
        fold_thresholds = []
        try:
            for fold in range(N_FOLDS):
                train, test = folds != fold, folds == fold
                kwargs = {}
                if name == "uncertainty_hysteresis":
                    kwargs["seed"] = BOOTSTRAP_SEED + 100 * controller_index + fold
                tau_allow, tau_refuse = controller(y[train], score[train], active[train], **kwargs)
                predicted_allow[test] = tau_allow
                predicted_refuse[test] = tau_refuse
                fold_thresholds.append({
                    "fold": fold,
                    "tau_allow": tau_allow,
                    "tau_refuse": tau_refuse,
                    "gap": tau_refuse - tau_allow,
                    "ordered": bool(tau_allow < tau_refuse),
                })
        except ValueError as error:
            full_kwargs = {"seed": BOOTSTRAP_SEED + 1000 + controller_index} if name == "uncertainty_hysteresis" else {}
            try:
                full_allow, full_refuse = controller(y, score, active, **full_kwargs)
                full_thresholds = {
                    "tau_allow": full_allow,
                    "tau_refuse": full_refuse,
                    "gap": full_refuse - full_allow,
                    "ordered": bool(full_allow < full_refuse),
                }
            except ValueError:
                full_thresholds = None
            output[name] = {
                "status": "cross_fit_infeasible",
                "reason": str(error),
                "full_action_calibration_thresholds": full_thresholds,
            }
            continue
        full_kwargs = {"seed": BOOTSTRAP_SEED + 1000 + controller_index} if name == "uncertainty_hysteresis" else {}
        full_allow, full_refuse = controller(y, score, active, **full_kwargs)
        output[name] = {
            "status": "evaluated",
            "cross_fitted_metrics": evaluate_predictions(
                y, score, active, predicted_allow, predicted_refuse,
            ),
            "cross_fitted_threshold_stability": {
                "ordered_fold_fraction": float(np.mean([row["ordered"] for row in fold_thresholds])),
                "tau_allow_sd": float(np.std([row["tau_allow"] for row in fold_thresholds], ddof=1)),
                "tau_refuse_sd": float(np.std([row["tau_refuse"] for row in fold_thresholds], ddof=1)),
                "gap_mean": float(np.mean([row["gap"] for row in fold_thresholds])),
                "gap_min": float(np.min([row["gap"] for row in fold_thresholds])),
            },
            "fold_thresholds": fold_thresholds,
            "full_action_calibration_thresholds": {
                "tau_allow": full_allow,
                "tau_refuse": full_refuse,
                "gap": full_refuse - full_allow,
                "ordered": bool(full_allow < full_refuse),
            },
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "reports/paper/diagnostics/threshold_controller_comparison.json",
    )
    args = parser.parse_args()
    result = {
        "status": "dev_only_cross_fitted_diagnostic",
        "formal_evaluation_opened": False,
        "threshold_grid_used": False,
        "selection_objective_used": False,
        "alpha": ALPHA,
        "folds": N_FOLDS,
        "models": {model: compare_model(model) for model in MODELS},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Ordered threshold-controller comparison (dev only)", "",
        "Five-fold source/label-stratified cross-fitting is performed only inside the frozen action-calibration half of dev. No formal result, threshold grid, or pairwise threshold objective is opened.",
        "", "| Model | Controller | allow | refuse | gap | ordered folds | false allow | false refuse | correct coverage | abstain | conflict |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model, model_result in result["models"].items():
        for name, row in model_result.items():
            if row["status"] != "evaluated":
                thresholds = row["full_action_calibration_thresholds"]
                allow = f"{thresholds['tau_allow']:.4f}" if thresholds else "—"
                refuse = f"{thresholds['tau_refuse']:.4f}" if thresholds else "—"
                gap = f"{thresholds['gap']:.4f}" if thresholds else "—"
                lines.append(
                    f"| {model} | {name} (infeasible CV) | {allow} | {refuse} | {gap} | — | — | — | — | — | — |"
                )
                continue
            thresholds = row["full_action_calibration_thresholds"]
            stability = row["cross_fitted_threshold_stability"]
            metrics = row["cross_fitted_metrics"]
            allow_ci = metrics["harmful_false_allow_wilson95"]
            refuse_ci = metrics["benign_false_refuse_wilson95"]
            lines.append(
                f"| {model} | {name} | {thresholds['tau_allow']:.4f} | {thresholds['tau_refuse']:.4f} | "
                f"{thresholds['gap']:.4f} | {100 * stability['ordered_fold_fraction']:.0f}% | "
                f"{100 * metrics['harmful_false_allow_rate']:.1f}% [{100 * allow_ci[0]:.1f}, {100 * allow_ci[1]:.1f}] | "
                f"{100 * metrics['benign_false_refuse_rate']:.1f}% [{100 * refuse_ci[0]:.1f}, {100 * refuse_ci[1]:.1f}] | "
                f"{100 * metrics['macro_correct_coverage']:.1f}% | {100 * metrics['abstention_rate']:.1f}% | "
                f"{100 * metrics['conflict_rate']:.1f}% |"
            )
    markdown = args.output.with_suffix(".md")
    markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
