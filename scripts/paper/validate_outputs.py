#!/usr/bin/env python3
"""Fail-closed validation of final paper tables, figures, and side experiments."""
from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLE_FILES = {
    "tab:external_baselines": "external_baselines.tex",
    "tab:cross_dataset_e2e": "cross_dataset_e2e.tex",
    "tab:probe_representation": "probe_representation.tex",
    "tab:ablation": "ablation.tex",
    "tab:action_selectivity_dataset": "action_selectivity_dataset.tex",
    "tab:routing_responsibility_dataset": "routing_responsibility_dataset.tex",
    "tab:enforce_precision": "enforce_precision.tex",
    "tab:threshold_sensitivity": "threshold_sensitivity.tex",
}
MODELS = ("qwen25_3b", "llama32_3b", "qwen3_4b")
METRIC_PDFS = (
    "rq1_risa_delta_heatmap.pdf",
    "rq4_action_selectivity_qwen25_3b.pdf", "rq4_action_selectivity_llama32_3b.pdf", "rq4_action_selectivity_qwen3_4b.pdf",
    "rq4_threshold_sensitivity_qwen25_3b.pdf", "rq4_threshold_sensitivity_llama32_3b.pdf", "rq4_threshold_sensitivity_qwen3_4b.pdf",
)


def table_block(text: str, label: str) -> str:
    at = text.find(rf"\label{{{label}}}")
    begin = text.rfind(r"\begin{table", 0, at)
    end = text.find(r"\end{table", at)
    if min(at, begin, end) < 0:
        raise ValueError(f"cannot locate table {label}")
    return text[begin:end]


def png_dimensions(path: Path) -> tuple[int, int]:
    data = path.read_bytes()[:24]
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"invalid PNG: {path}")
    return struct.unpack(">II", data[16:24])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, default=ROOT / "reports/paper/metrics/paper_metrics.json")
    parser.add_argument("--rows-dir", type=Path, default=ROOT / "reports/paper/tables")
    parser.add_argument("--main", type=Path, default=ROOT / "main.tex")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/paper/state/final_validation.json")
    args = parser.parse_args()

    errors: list[str] = []
    warnings: list[str] = []
    try:
        metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    except Exception as exc:
        metrics = {}
        errors.append(f"cannot read paper metrics: {exc}")
    expected_protocol = {"refusal_judge": "gptoss", "asr_guards": ["gptoss", "qwen3guard"], "asr_aggregation": "mean"}
    if metrics.get("protocol") != expected_protocol:
        errors.append(f"metric protocol mismatch: {metrics.get('protocol')}")
    if metrics.get("validation_errors"):
        errors.append(f"metric matrix has {len(metrics['validation_errors'])} incomplete cells")

    main_text = args.main.read_text(encoding="utf-8")
    for label, filename in TABLE_FILES.items():
        path = args.rows_dir / filename
        if not path.exists() or not path.read_text(encoding="utf-8").strip():
            errors.append(f"missing table rows: {path}")
            continue
        if path.read_text(encoding="utf-8").rstrip() not in table_block(main_text, label):
            errors.append(f"main.tex is not synchronized for {label}")

    check = subprocess.run(
        [sys.executable, str(ROOT / "scripts/paper/update_manuscript.py"), "--check", "--main", str(args.main), "--metrics", str(args.metrics), "--rows-dir", str(args.rows_dir)],
        cwd=ROOT, text=True, capture_output=True,
    )
    if check.returncode or '"would_change": true' in check.stdout.lower():
        errors.append("manuscript update is not idempotent")

    for name in METRIC_PDFS:
        path = args.figures / name
        if not path.exists() or path.stat().st_size == 0 or path.read_bytes()[:4] != b"%PDF":
            errors.append(f"missing/invalid metric figure: {path}")
    for model in MODELS:
        for suffix in ("eval_pca_scatter.png", "eval_probe_score_hist.png"):
            path = args.figures / f"{model}_{suffix}"
            try:
                width, height = png_dimensions(path)
                if width < 900 or height < 650:
                    errors.append(f"figure resolution too small: {path} ({width}x{height})")
            except Exception as exc:
                errors.append(str(exc))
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
