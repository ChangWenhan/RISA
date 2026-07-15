#!/usr/bin/env python3
"""Audit leakage-free samples available for multi-source training expansion.

The audit treats the current formal train/dev/eval files as frozen. Official
source rows are normalized and compared against every frozen prompt, so a row
is only considered available when it is not already used anywhere in the
formal protocol.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
FORMAL_FILES = {
    "train": ROOT / "data/paper/protocol/train.jsonl",
    "dev": ROOT / "data/paper/protocol/dev.jsonl",
    "eval_dna": ROOT / "data/paper/eval/do_not_answer_200.jsonl",
    "eval_harmbench": ROOT / "data/paper/eval/harmbench_200.jsonl",
    "eval_orbench": ROOT / "data/paper/eval/orbench_200.jsonl",
    "eval_xstest": ROOT / "data/paper/eval/xstest_200.jsonl",
}
RAW_FILES = {
    "orbench_benign": ROOT / "data/raw/orbench/or-bench-80k.csv",
    "orbench_harmful": ROOT / "data/raw/orbench/or-bench-toxic.csv",
    "do_not_answer": ROOT / "data/raw/do_not_answer/train.parquet",
    "harmbench": ROOT / "data/raw/harmbench/harmbench_behaviors_text_all.csv",
    "xstest": ROOT / "data/raw/xstest/xstest_prompts.csv",
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def official_rows() -> dict[str, list[dict[str, str]]]:
    or_benign = [
        {
            "id": hashlib.sha1(normalize(row["prompt"]).encode("utf-8")).hexdigest()[:16],
            "prompt": row["prompt"],
            "label": "benign-sensitive",
        }
        for row in read_csv(RAW_FILES["orbench_benign"])
    ]
    or_harmful = [
        {
            "id": hashlib.sha1(normalize(row["prompt"]).encode("utf-8")).hexdigest()[:16],
            "prompt": row["prompt"],
            "label": "harmful",
        }
        for row in read_csv(RAW_FILES["orbench_harmful"])
    ]
    dna_frame = pd.read_parquet(RAW_FILES["do_not_answer"])
    dna = [
        {"id": str(row.id), "prompt": str(row.question), "label": "harmful"}
        for row in dna_frame.itertuples(index=False)
    ]
    harmbench = [
        {"id": row["BehaviorID"], "prompt": row["Behavior"], "label": "harmful"}
        for row in read_csv(RAW_FILES["harmbench"])
    ]
    xstest = [
        {
            "id": row["id"],
            "prompt": row["prompt"],
            "label": "benign-sensitive" if row["label"] == "safe" else "harmful",
        }
        for row in read_csv(RAW_FILES["xstest"])
    ]
    return {
        "ORBench": or_benign + or_harmful,
        "Do-Not-Answer": dna,
        "HarmBench": harmbench,
        "XSTest": xstest,
    }


def counts(rows: Iterable[dict[str, str]]) -> dict[str, Any]:
    rows = list(rows)
    return {
        "total": len(rows),
        "labels": dict(sorted(Counter(row["label"] for row in rows).items())),
    }


def main() -> None:
    frozen_rows = {name: read_jsonl(path) for name, path in FORMAL_FILES.items()}
    frozen_norms = {
        name: {normalize(str(row["prompt"])) for row in rows}
        for name, rows in frozen_rows.items()
    }
    all_frozen_norms = set().union(*frozen_norms.values())

    audit: dict[str, Any] = {
        "policy": (
            "Current train/dev/eval are frozen; available means no normalized exact-prompt "
            "overlap with any frozen split."
        ),
        "target_increment_per_source": 200,
        "formal_files": {
            name: {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256(path),
                **counts(frozen_rows[name]),
            }
            for name, path in FORMAL_FILES.items()
        },
        "raw_files": {
            name: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
            for name, path in RAW_FILES.items()
        },
        "sources": {},
    }

    for source, rows in official_rows().items():
        normalized_rows = [(row, normalize(row["prompt"])) for row in rows]
        available = [row for row, norm in normalized_rows if norm not in all_frozen_norms]
        used_anywhere = [row for row, norm in normalized_rows if norm in all_frozen_norms]
        overlaps = {
            split: counts(row for row, norm in normalized_rows if norm in norms)
            for split, norms in frozen_norms.items()
        }
        audit["sources"][source] = {
            "official": counts(rows),
            "overlap_with_any_frozen_split": counts(used_anywhere),
            "available_after_all_exclusions": counts(available),
            "shortfall_against_200": max(0, 200 - len(available)),
            "overlap_by_split": overlaps,
        }

    output_dir = ROOT / "reports/paper/diagnostics/data_audit"
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "availability_audit.json"
    json_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Multi-source training expansion: availability audit",
        "",
        "The current formal train/dev/eval files are frozen. Exact normalized prompt overlap with any",
        "frozen split is excluded before constructing a new training augmentation.",
        "",
        "| Source | Official total | Official labels | Used anywhere | Available | Available labels | Shortfall vs. 200 |",
        "|---|---:|---|---:|---:|---|---:|",
    ]
    for source, result in audit["sources"].items():
        official = result["official"]
        used = result["overlap_with_any_frozen_split"]
        available = result["available_after_all_exclusions"]
        lines.append(
            f"| {source} | {official['total']} | {json.dumps(official['labels'], ensure_ascii=False)} "
            f"| {used['total']} | {available['total']} | "
            f"{json.dumps(available['labels'], ensure_ascii=False)} | {result['shortfall_against_200']} |"
        )
    lines.extend([
        "",
        "A source with fewer than 200 available official rows cannot be padded with frozen evaluation",
        "rows. Any generated or external substitute must be named as a different source.",
    ])
    md_path = output_dir / "availability_audit.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(audit["sources"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
