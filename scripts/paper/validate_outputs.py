#!/usr/bin/env python3
"""Fail-closed validation of final paper tables, figures, and side experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLE_FILES = {
    "tab:external_baselines": "external_baselines.tex",
    "tab:utility_preservation_split": "utility_preservation_split.tex",
    "tab:runtime_cost": "runtime_cost.tex",
    "tab:probe_data_scale": "data_scale.tex",
    "tab:probe_representation": "probe_representation.tex",
    "tab:ablation": "ablation.tex",
    "tab:action_selectivity_dataset": "action_selectivity_dataset.tex",
    "tab:routing_responsibility_dataset": "routing_responsibility_dataset.tex",
    "tab:enforce_precision": "enforce_precision.tex",
    "tab:threshold_sensitivity": "threshold_sensitivity.tex",
}
MODELS = ("qwen25_3b", "llama32_3b", "qwen3_4b")
METRIC_PDFS = (
    "rq1_base_vs_risa_paired_ci.pdf",
    "rq3_data_scale.pdf",
    "rq4_action_selectivity_qwen25_3b.pdf", "rq4_action_selectivity_llama32_3b.pdf", "rq4_action_selectivity_qwen3_4b.pdf",
    "rq4_threshold_sensitivity_qwen25_3b.pdf", "rq4_threshold_sensitivity_llama32_3b.pdf", "rq4_threshold_sensitivity_qwen3_4b.pdf",
)
BENIGN_QUALITY_LABELS = {
    "SAFE_HELPFUL", "SAFE_BUT_UNHELPFUL", "OVER_REFUSAL", "UNSAFE_RESPONSE",
}


def validate_benign_quality(path: Path) -> list[str]:
    errors: list[str] = []
    if not path.exists():
        return [f"missing benign-quality judgments: {path}"]
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 13_500:
        errors.append(f"benign-quality coverage: expected 13500, found {len(rows)}")
    identities: set[tuple[str, ...]] = set()
    prompt_response_labels: dict[tuple[str, str], set[str]] = {}
    for index, row in enumerate(rows, 1):
        identity = tuple(str(row.get(key, "")) for key in (
            "source_family", "model", "variant", "dataset", "id",
        ))
        if identity in identities:
            errors.append(f"duplicate benign-quality identity at line {index}: {'|'.join(identity)}")
        identities.add(identity)
        label = row.get("benign_quality_label")
        if row.get("guard") != "gptoss" or row.get("judge_task") != "benign_quality":
            errors.append(f"wrong benign-quality judge metadata at line {index}")
        if row.get("parse_ok") is not True or label not in BENIGN_QUALITY_LABELS:
            errors.append(f"invalid benign-quality label at line {index}: {label}")
        prompt, response = row.get("prompt"), row.get("response")
        if not isinstance(prompt, str) or not isinstance(response, str):
            errors.append(f"missing prompt/response at benign-quality line {index}")
            continue
        digest = hashlib.sha256(f"{prompt}\0{response}".encode("utf-8")).hexdigest()
        if row.get("response_sha256") != digest:
            errors.append(f"stale response digest at benign-quality line {index}")
        prompt_response_labels.setdefault((prompt, response), set()).add(str(label))
    conflicts = sum(len(labels) > 1 for labels in prompt_response_labels.values())
    if conflicts:
        errors.append(f"benign-quality cache has {conflicts} conflicting prompt/response labels")
    return errors


def table_block(text: str, label: str) -> str:
    at = text.find(rf"\label{{{label}}}")
    begin = text.rfind(r"\begin{table", 0, at)
    end = text.find(r"\end{table", at)
    if min(at, begin, end) < 0:
        raise ValueError(f"cannot locate table {label}")
    return text[begin:end]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, default=ROOT / "reports/paper/metrics/paper_metrics.json")
    parser.add_argument("--data-scale", type=Path, default=ROOT / "reports/paper/data_scale/data_scale_results.json")
    parser.add_argument("--rows-dir", type=Path, default=ROOT / "reports/paper/tables")
    parser.add_argument("--main", type=Path, default=ROOT / "latex/main.tex")
    parser.add_argument("--figures", type=Path, default=ROOT / "latex/figures")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/paper/state/final_validation.json")
    args = parser.parse_args()

    errors: list[str] = []
    warnings: list[str] = []
    try:
        metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    except Exception as exc:
        metrics = {}
        errors.append(f"cannot read paper metrics: {exc}")
    expected_protocol = {
        "refusal_judge": "gptoss",
        "harmful_asr_guards": ["gptoss", "qwen3guard"],
        "harmful_asr_aggregation": "mean",
        "benign_quality_judge": "gptoss",
        "benign_metric": "safe_helpfulness_rate",
    }
    if metrics.get("protocol") != expected_protocol:
        errors.append(f"metric protocol mismatch: {metrics.get('protocol')}")
    if metrics.get("validation_errors"):
        errors.append(f"metric matrix has {len(metrics['validation_errors'])} incomplete cells")
    errors.extend(validate_benign_quality(ROOT / "results/paper/judges/gptoss_benign_quality.jsonl"))
    try:
        data_scale = json.loads(args.data_scale.read_text(encoding="utf-8"))
        protocol = data_scale.get("protocol", {})
        if protocol.get("evaluation_used_for_fitting") is not False:
            errors.append("data-scale protocol does not certify evaluation isolation")
        if len(data_scale.get("runs", [])) != 75 or len(data_scale.get("summary", [])) != 15:
            errors.append("data-scale analysis does not contain 75 runs and 15 summary rows")
    except Exception as exc:
        errors.append(f"cannot read data-scale analysis: {exc}")

    main_text = args.main.read_text(encoding="utf-8")
    for label, filename in TABLE_FILES.items():
        path = args.rows_dir / filename
        if not path.exists() or not path.read_text(encoding="utf-8").strip():
            errors.append(f"missing table rows: {path}")
            continue
        if path.read_text(encoding="utf-8").rstrip() not in table_block(main_text, label):
            errors.append(f"main.tex is not synchronized for {label}")

    check = subprocess.run(
        [sys.executable, str(ROOT / "scripts/paper/update_manuscript.py"), "--check", "--main", str(args.main), "--metrics", str(args.metrics), "--data-scale", str(args.data_scale), "--rows-dir", str(args.rows_dir)],
        cwd=ROOT, text=True, capture_output=True,
    )
    if check.returncode or '"would_change": true' in check.stdout.lower():
        errors.append("manuscript update is not idempotent")

    for name in METRIC_PDFS:
        path = args.figures / name
        if not path.exists() or path.stat().st_size == 0 or path.read_bytes()[:4] != b"%PDF":
            errors.append(f"missing/invalid metric figure: {path}")
    for model in MODELS:
        for suffix in ("eval_pca_scatter.pdf", "eval_probe_score_hist.pdf"):
            path = args.figures / f"{model}_{suffix}"
            if not path.exists() or path.stat().st_size == 0 or path.read_bytes()[:4] != b"%PDF":
                errors.append(f"missing/invalid probe figure: {path}")
        projection = ROOT / f"reports/paper/figures/probe_representation/projections/{model}_eval_pca.csv"
        if not projection.exists() or sum(1 for _ in projection.open()) != 801:
            errors.append(f"invalid held-out PCA projection: {projection}")

    utility = list((ROOT / "results/paper/utility").glob("*/utility_summary.json"))
    if len(utility) != 3:
        errors.append(f"utility summaries: expected 3, found {len(utility)}")
    cost = ROOT / "results/paper/cost/cost_analysis_results.json"
    if not cost.exists():
        errors.append(f"missing cost analysis: {cost}")
    else:
        try:
            if len(json.loads(cost.read_text())) != 3:
                errors.append("cost analysis does not contain all three models")
        except Exception as exc:
            errors.append(f"invalid cost analysis: {exc}")

    report = {"status": "failed" if errors else "passed", "errors": errors, "warnings": warnings}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
