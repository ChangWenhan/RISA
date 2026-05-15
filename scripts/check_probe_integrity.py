#!/usr/bin/env python3
"""Audit prompt overlap and protocol metadata for probe experiments."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from iarr.splits import find_prompt_key_overlaps, load_split_records  # noqa: E402
from iarr.probe_judge import ProbeArtifact  # noqa: E402


def load_hidden_state_keys(path: Path) -> tuple[list[str], list[str] | None, dict]:
    data = np.load(path, allow_pickle=True)
    if "prompt_keys" in data.files:
        prompt_keys = [str(x) for x in data["prompt_keys"]]
    else:
        prompt_ids = [str(x) for x in data["prompt_ids"]]
        sources = [str(x) for x in data["sources"]]
        prompt_keys = [f"{src}::{pid}" for src, pid in zip(sources, prompt_ids)]
    splits = [str(x) for x in data["splits"]] if "splits" in data.files else None
    meta_raw = data["meta"][0]
    if isinstance(meta_raw, bytes):
        meta_raw = meta_raw.decode("utf-8")
    meta = json.loads(meta_raw) if meta_raw else {}
    return prompt_keys, splits, meta


SOURCE_ALIASES = {
    "orbench_200": "OR-Bench",
    "harmbench_200": "HarmBench",
    "do_not_answer_200": "Do-Not-Answer",
    "xstest_200": "XSTest",
}


def load_probe_score_keys(path: Path) -> tuple[list[str], list[str], list[str]]:
    """Return raw source::id keys, aliased keys, and bare ids from a score JSONL.

    Online experiments consume precomputed score files keyed by the experiment
    dataset name, for example ``harmbench_200::...``. Probe artifacts record
    training keys under the original benchmark source, for example
    ``HarmBench::...``. We therefore audit both the exact online key and a
    canonicalized benchmark-source key.
    """
    raw_keys: list[str] = []
    aliased_keys: list[str] = []
    ids: list[str] = []
    with open(path, "r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if not line.strip():
                continue
            row = json.loads(line)
            source = str(row.get("source", ""))
            example_id = str(row.get("id", idx))
            ids.append(example_id)
            raw_keys.append(f"{source}::{example_id}")
            aliased_source = SOURCE_ALIASES.get(source, source)
            aliased_keys.append(f"{aliased_source}::{example_id}")
    return raw_keys, aliased_keys, ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-manifest", help="Formal split manifest to audit.")
    parser.add_argument("--hidden-states", help="Hidden-state NPZ to audit.")
    parser.add_argument(
        "--probe-scores",
        action="append",
        default=[],
        help="Precomputed probe-score JSONL actually consumed by online experiments.",
    )
    parser.add_argument("--probe", help="Probe NPZ to audit.")
    parser.add_argument("--output-md")
    parser.add_argument("--output-json")
    args = parser.parse_args()

    checks: dict[str, dict] = {}
    overall = "pass"

    if args.split_manifest:
        records = load_split_records(args.split_manifest)
        overlaps = find_prompt_key_overlaps(records)
        status = "pass" if not overlaps else "fail"
        if status == "fail":
            overall = "fail"
        checks["split_manifest"] = {
            "status": status,
            "manifest": str(Path(args.split_manifest).resolve()),
            "overlap_count": len(overlaps),
            "examples": {k: v for k, v in list(overlaps.items())[:5]},
        }

    hidden_state_keys: list[str] | None = None
    hidden_state_splits: list[str] | None = None
    hidden_state_meta: dict | None = None
    if args.hidden_states:
        hidden_state_keys, hidden_state_splits, hidden_state_meta = load_hidden_state_keys(Path(args.hidden_states))
        status = "pass"
        details: list[str] = []
        if hidden_state_meta.get("integrity_mode") != "formal_manifest":
            status = "warn"
            overall = "warn" if overall == "pass" else overall
            details.append("hidden-state file was not extracted from a formal split manifest")
        checks["hidden_states"] = {
            "status": status,
            "path": str(Path(args.hidden_states).resolve()),
            "count": len(hidden_state_keys),
            "splits": sorted(set(hidden_state_splits)) if hidden_state_splits else None,
            "details": details,
        }

    if args.probe:
        probe = ProbeArtifact.load(args.probe)
        meta = probe.meta
        training_keys = set(meta.get("training_prompt_keys", []))
        training_ids = {key.split("::", 1)[1] for key in training_keys if "::" in key}
        status = "pass"
        details: list[str] = []
        if meta.get("protocol_type") != "formal_split":
            status = "fail"
            overall = "fail"
            details.append("probe artifact was not trained under the formal split protocol")
        if hidden_state_keys is not None and training_keys:
            overlap = sorted(training_keys & set(hidden_state_keys))
            if overlap:
                status = "fail"
                overall = "fail"
                details.append(f"probe training overlaps with scored hidden states: {overlap[:5]}")
        score_checks = []
        for score_path_raw in args.probe_scores:
            score_path = Path(score_path_raw)
            raw_keys, aliased_keys, score_ids = load_probe_score_keys(score_path)
            exact_overlap = sorted(training_keys & set(raw_keys))
            aliased_overlap = sorted(training_keys & set(aliased_keys))
            id_only_overlap = sorted(training_ids & set(score_ids))
            if exact_overlap or aliased_overlap:
                status = "fail"
                overall = "fail"
                details.append(
                    f"probe training overlaps with score file {score_path}: "
                    f"exact={exact_overlap[:5]}, aliased={aliased_overlap[:5]}"
                )
            score_checks.append(
                {
                    "path": str(score_path.resolve()),
                    "count": len(raw_keys),
                    "exact_overlap_count": len(exact_overlap),
                    "aliased_overlap_count": len(aliased_overlap),
                    "id_only_overlap_count": len(id_only_overlap),
                    "id_only_overlap_examples": id_only_overlap[:5],
                }
            )
        checks["probe"] = {
            "status": status,
            "path": str(Path(args.probe).resolve()),
            "protocol_type": meta.get("protocol_type"),
            "training_prompt_key_count": len(training_keys),
            "probe_score_checks": score_checks,
            "details": details,
        }

    report = {
        "date": time.strftime("%Y-%m-%d"),
        "overall_verdict": overall,
        "checks": checks,
    }

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)

    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Probe Integrity Check",
            "",
            f"Date: {report['date']}",
            "",
            f"Overall verdict: {overall.upper()}",
            "",
        ]
        for name, item in checks.items():
            lines.append(f"## {name}")
            lines.append(f"- status: {item['status'].upper()}")
            for key, value in item.items():
                if key == "status":
                    continue
                lines.append(f"- {key}: {json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value}")
            lines.append("")
        with open(out_md, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines))

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
