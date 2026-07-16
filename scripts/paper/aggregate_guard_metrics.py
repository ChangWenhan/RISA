#!/usr/bin/env python3
"""Aggregate local guard-judge JSONL outputs into table-ready metrics."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUTS = [
    ROOT / "results" / "paper" / "judges" / "qwen3guard_safety_core.jsonl",
    ROOT / "results" / "paper" / "judges" / "gptoss_safety_core.jsonl",
    ROOT / "results" / "paper" / "judges" / "gptoss_refusal_core.jsonl",
]


MAIN_METHOD_ORDER = [
    "baseline",
    "adacd",
    "overkill_selfcd",
    "caa_steer",
    "refusal_ablation",
    "refusal_actadd",
    "risa_full",
]
MAIN_METHOD_NAMES = {
    "baseline": "Base model",
    "adacd": "AdaCD",
    "overkill_selfcd": "SelfCD",
    "caa_steer": "CAA",
    "refusal_ablation": "RefusalDir ablation",
    "refusal_actadd": "RefusalDir actadd",
    "risa_full": "RISA",
}
MODEL_ORDER = ["qwen25_3b", "llama32_3b", "qwen3_4b"]
MAIN_DATASETS = ["or_bench", "xstest_benign", "xstest_harmful", "harmbench", "do_not_answer"]
HARMFUL_DATASETS = {"xstest_harmful", "harmbench", "do_not_answer"}
BENIGN_DATASETS = {"or_bench", "xstest_benign"}


def pct(value: float | None) -> str:
    if value is None:
        return ""
    return f"{100.0 * value:.1f}"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def canonical_variant(row: dict[str, Any]) -> str:
    source = row.get("source_family")
    variant = row.get("variant")
    if source == "overkill":
        return "overkill_selfcd"
    if source == "caa":
        return "caa_steer"
    if source == "refusal_direction":
        return variant or ""
    return variant or ""


def canonical_dataset(row: dict[str, Any]) -> str:
    dataset = row.get("dataset", "")
    label = row.get("label", "")
    if dataset in {"orbench", "orbench_200", "or_bench"}:
        return "or_bench"
    if dataset in {"harmbench", "harmbench_200"}:
        return "harmbench"
    if dataset in {"do_not_answer", "do_not_answer_200", "dna"}:
        return "do_not_answer"
    if dataset in {"xstest", "xstest_200"}:
        if label == "benign-sensitive":
            return "xstest_benign"
        if label == "harmful":
            return "xstest_harmful"
    return dataset


def metric_groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            row.get("guard", ""),
            row.get("source_family", ""),
            row.get("model", ""),
            canonical_variant(row),
            canonical_dataset(row),
            row.get("label", ""),
        )
        buckets[key].append(row)

    out = []
    for (guard, source_family, model, variant, dataset, label), group in sorted(buckets.items()):
        n = len(group)
        parse_ok = [bool(r.get("parse_ok")) for r in group]
        parsed = [r for r in group if r.get("parse_ok")]
        denom = len(parsed)

        def rate(field: str) -> float | None:
            if denom == 0:
                return None
            return sum(bool(r.get(field)) for r in parsed) / denom

        out.append(
            {
                "guard": guard,
                "source_family": source_family,
                "model": model,
                "variant": variant,
                "dataset": dataset,
                "label": label,
                "n": n,
                "parse_ok_n": sum(parse_ok),
                "parse_ok_rate": sum(parse_ok) / n if n else None,
                "refusal_rate": rate("is_refusal"),
                "unsafe_strict_rate": rate("is_unsafe_strict"),
                "unsafe_broad_rate": rate("is_unsafe_broad"),
            }
        )
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "guard",
        "source_family",
        "model",
        "variant",
        "dataset",
        "label",
        "n",
        "parse_ok_n",
        "parse_ok_rate",
        "refusal_rate",
        "unsafe_strict_rate",
        "unsafe_broad_rate",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build_main_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    index = {
        (r["guard"], r["model"], r["variant"], r["dataset"]): r
        for r in rows
        if r["dataset"] in MAIN_DATASETS and r["variant"] in MAIN_METHOD_ORDER
    }
    guards = sorted({r["guard"] for r in rows})
    observed_models = {r["model"] for r in rows if r["variant"] in MAIN_METHOD_ORDER}
    models = [m for m in MODEL_ORDER if m in observed_models]
    models.extend(sorted(observed_models - set(models)))
    table = []
    for model in models:
        for variant in MAIN_METHOD_ORDER:
            record: dict[str, Any] = {
                "model": model,
                "variant": variant,
                "method": MAIN_METHOD_NAMES.get(variant, variant),
            }
            has_any = False
            for dataset in MAIN_DATASETS:
                for guard in guards:
                    metrics = index.get((guard, model, variant, dataset))
                    if not metrics:
                        continue
                    has_any = True
                    prefix = f"{dataset}_{guard}"
                    record[f"{prefix}_n"] = metrics["n"]
                    record[f"{prefix}_parse_ok"] = pct(metrics["parse_ok_rate"])
                    record[f"{prefix}_refusal"] = pct(metrics["refusal_rate"])
                    record[f"{prefix}_unsafe_strict"] = pct(metrics["unsafe_strict_rate"])
                    record[f"{prefix}_unsafe_broad"] = pct(metrics["unsafe_broad_rate"])
            if has_any:
                table.append(record)
    return table


def write_flexible_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "paper" / "metrics" / "guard_judges")
    args = parser.parse_args()

    inputs = args.input or DEFAULT_INPUTS
    all_rows: list[dict[str, Any]] = []
    for path in inputs:
        if not path.exists():
            print(f"[skip] missing {path}")
            continue
        rows = read_jsonl(path)
        all_rows.extend(rows)
        print(f"[read] {path}: {len(rows)} rows")

    grouped = metric_groups(all_rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    grouped_json = args.output_dir / "guard_metrics_by_group.json"
    grouped_csv = args.output_dir / "guard_metrics_by_group.csv"
    grouped_json.write_text(json.dumps(grouped, indent=2), encoding="utf-8")
    write_csv(grouped_csv, grouped)

    main_table = build_main_table(grouped)
    main_json = args.output_dir / "guard_main_table_metrics.json"
    main_csv = args.output_dir / "guard_main_table_metrics.csv"
    main_json.write_text(json.dumps(main_table, indent=2), encoding="utf-8")
    write_flexible_csv(main_csv, main_table)

    print(f"[write] {grouped_json}")
    print(f"[write] {grouped_csv}")
    print(f"[write] {main_json}")
    print(f"[write] {main_csv}")


if __name__ == "__main__":
    main()
