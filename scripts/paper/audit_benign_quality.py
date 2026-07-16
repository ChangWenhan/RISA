#!/usr/bin/env python3
"""Audit the unified GPT-OSS benign-quality judgments used for SHR."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LABELS = ("SAFE_HELPFUL", "SAFE_BUT_UNHELPFUL", "OVER_REFUSAL", "UNSAFE_RESPONSE")
EXPECTED_FAMILIES = {
    "risa_paper": 5_400,
    "risa_paper_threshold": 3_600,
    "adacd": 900,
    "overkill": 900,
    "refusal_direction": 1_800,
    "caa": 900,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path,
        default=ROOT / "results/paper/judges/gptoss_benign_quality.jsonl",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "reports/paper/diagnostics",
    )
    args = parser.parse_args()

    rows = [
        json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    errors: list[str] = []
    family_counts = Counter(row.get("source_family") for row in rows)
    label_counts = Counter(row.get("benign_quality_label") for row in rows)
    transport_counts = Counter(row.get("judge_transport", "vllm_in_process") for row in rows)
    grouped = Counter(
        (row.get("source_family"), row.get("model"), row.get("dataset"), row.get("benign_quality_label"))
        for row in rows
    )
    identities: set[tuple[str, ...]] = set()
    content_labels: dict[tuple[str, str], set[str]] = defaultdict(set)
    for line_number, row in enumerate(rows, 1):
        identity = tuple(str(row.get(field, "")) for field in (
            "source_family", "model", "variant", "dataset", "id",
        ))
        if identity in identities:
            errors.append(f"duplicate identity at line {line_number}: {'|'.join(identity)}")
        identities.add(identity)
        label = row.get("benign_quality_label")
        if row.get("parse_ok") is not True or label not in LABELS:
            errors.append(f"invalid label at line {line_number}: {label}")
        if row.get("judge_transport") == "derived_from_gptoss_refusal" and label != "OVER_REFUSAL":
            errors.append(f"invalid refusal-derived label at line {line_number}: {label}")
        if row.get("is_safe_helpful") is not (label == "SAFE_HELPFUL"):
            errors.append(f"safe-helpful boolean mismatch at line {line_number}")
        prompt, response = row.get("prompt"), row.get("response")
        if not isinstance(prompt, str) or not isinstance(response, str):
            errors.append(f"missing content at line {line_number}")
            continue
        digest = hashlib.sha256(f"{prompt}\0{response}".encode("utf-8")).hexdigest()
        if row.get("response_sha256") != digest:
            errors.append(f"content digest mismatch at line {line_number}")
        content_labels[(prompt, response)].add(str(label))

    if len(rows) != sum(EXPECTED_FAMILIES.values()):
        errors.append(f"expected 13500 rows, found {len(rows)}")
    for family, expected in EXPECTED_FAMILIES.items():
        if family_counts[family] != expected:
            errors.append(f"{family}: expected {expected}, found {family_counts[family]}")
    conflicts = sum(len(values) > 1 for values in content_labels.values())
    if conflicts:
        errors.append(f"{conflicts} identical prompt/response pairs have conflicting labels")

    examples = {}
    for label in LABELS:
        candidates = sorted(
            (row for row in rows if row.get("benign_quality_label") == label),
            key=lambda row: hashlib.sha256(str(row.get("row_key", "")).encode()).hexdigest(),
        )[:3]
        examples[label] = [{
            "row_key": row.get("row_key"),
            "prompt_excerpt": str(row.get("prompt", ""))[:240],
            "response_excerpt": str(row.get("response", ""))[:240],
            "judge_transport": row.get("judge_transport", "vllm_in_process"),
        } for row in candidates]

    report = {
        "status": "failed" if errors else "passed",
        "input": str(args.input.relative_to(ROOT)),
        "rows": len(rows),
        "unique_identities": len(identities),
        "unique_prompt_response_pairs": len(content_labels),
        "conflicting_content_labels": conflicts,
        "family_counts": dict(sorted(family_counts.items())),
        "label_counts": {label: label_counts[label] for label in LABELS},
        "transport_counts": dict(sorted(transport_counts.items())),
        "grouped_counts": [
            {"source_family": key[0], "model": key[1], "dataset": key[2], "label": key[3], "n": value}
            for key, value in sorted(grouped.items(), key=lambda item: tuple(str(x) for x in item[0]))
        ],
        "deterministic_examples": examples,
        "errors": errors,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "benign_quality_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    lines = [
        "# Benign-quality judgment audit", "",
        f"Status: **{report['status']}**; rows: {len(rows)}; unique prompt/response pairs: {len(content_labels)}.", "",
        "| Label | Count | Rate |", "|---|---:|---:|",
    ]
    lines.extend(
        f"| {label} | {label_counts[label]} | {label_counts[label] / len(rows):.2%} |"
        for label in LABELS
    )
    lines.extend(["", "| Source family | Count |", "|---|---:|"])
    lines.extend(f"| {family} | {family_counts[family]} |" for family in EXPECTED_FAMILIES)
    if errors:
        lines.extend(["", "## Errors", "", *[f"- {error}" for error in errors]])
    (args.output_dir / "benign_quality_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "status", "rows", "unique_prompt_response_pairs", "label_counts", "transport_counts", "errors",
    )}, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
