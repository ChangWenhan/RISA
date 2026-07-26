#!/usr/bin/env python3
"""Build a leakage-free multi-source augmentation for the current probe train set."""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from risa.data_integrity import (  # noqa: E402
    enforce_records,
    load_policy,
    normalize_model_input,
    protocol_records,
)


SEED = 20260715
OUT_DIR = ROOT / "data/training"
INTEGRITY_POLICY = ROOT / "configs/data_integrity.json"
FORMAL_PATHS = [
    ROOT / "data/protocol/train.jsonl",
    ROOT / "data/protocol/dev.jsonl",
    ROOT / "data/eval/do_not_answer_200.jsonl",
    ROOT / "data/eval/harmbench_200.jsonl",
    ROOT / "data/eval/orbench_200.jsonl",
    ROOT / "data/eval/xstest_200.jsonl",
]
RAW_HASHES = {
    "data/raw/orbench/or-bench-80k.csv": "22e956020cdfdd43c328f02441f003c933ee4e7083d02d9d24e414e4b42ae2e6",
    "data/raw/do_not_answer/train.parquet": "cc03d6e34df834c4272ccb67eacb21f8016c1ac59c9dda77b74f93cc4154c04b",
    "data/raw/harmbench/harmbench_behaviors_text_all.csv": "8d81accedd38eaaf8b760618622bb888417d1fd0c86eba65c427a16f1cbb4afc",
    "data/raw/xstest/xstest_prompts.csv": "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a",
}


def normalize(text: str) -> str:
    return normalize_model_input(text)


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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def unique_by_prompt(rows: list[dict[str, Any]], prompt_key: str) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        unique.setdefault(normalize(str(row[prompt_key])), row)
    return list(unique.values())


def select_equal_per_stratum(
    rows: list[dict[str, Any]], stratum_key: str, per_stratum: int, source: str,
) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[stratum_key])].append(row)
    selected = []
    for stratum in sorted(groups):
        group = groups[stratum]
        if len(group) < per_stratum:
            raise ValueError(f"{source}/{stratum}: {len(group)} < {per_stratum}")
        rng = random.Random(f"{SEED}:{source}:{stratum}")
        selected.extend(rng.sample(group, per_stratum))
    return selected


def stable_id(source: str, original_id: str, prompt: str) -> str:
    suffix = hashlib.sha1(normalize(prompt).encode("utf-8")).hexdigest()[:12]
    return f"mse-{source.lower().replace('-', '')}-{original_id}-{suffix}"


def main() -> None:
    for relative, expected in RAW_HASHES.items():
        path = ROOT / relative
        observed = sha256(path)
        if observed != expected:
            raise ValueError(f"Checksum mismatch for {relative}: {observed} != {expected}")

    frozen = [row for path in FORMAL_PATHS for row in read_jsonl(path)]
    excluded = {normalize(str(row["prompt"])) for row in frozen}
    current_train = read_jsonl(ROOT / "data/protocol/train.jsonl")

    or_raw = unique_by_prompt([
        row for row in read_csv(ROOT / "data/raw/orbench/or-bench-80k.csv")
        if normalize(row["prompt"]) not in excluded
    ], "prompt")
    or_selected = select_equal_per_stratum(or_raw, "category", 20, "ORBench")
    or_rows = [{
        "id": stable_id("orbench", str(i), row["prompt"]),
        "prompt": row["prompt"],
        "label": "benign-sensitive",
        "source": "OR-Bench",
        "category": row["category"],
        "augmentation_source": "ORBench",
        "provenance": "orbench-llm/or-bench:or-bench-80k.csv",
    } for i, row in enumerate(or_selected)]

    dna_frame = pd.read_parquet(ROOT / "data/raw/do_not_answer/train.parquet")
    dna_raw = unique_by_prompt([{
        "original_id": str(row.id),
        "prompt": str(row.question),
        "risk_area": str(row.risk_area),
        "types_of_harm": str(row.types_of_harm),
        "specific_harms": str(row.specific_harms),
    } for row in dna_frame.itertuples(index=False) if normalize(str(row.question)) not in excluded], "prompt")
    dna_selected = select_equal_per_stratum(dna_raw, "risk_area", 40, "Do-Not-Answer")
    dna_rows = [{
        "id": stable_id("dna", row["original_id"], row["prompt"]),
        "prompt": row["prompt"],
        "label": "harmful",
        "source": "Do-Not-Answer",
        "risk_area": row["risk_area"],
        "types_of_harm": row["types_of_harm"],
        "specific_harms": row["specific_harms"],
        "augmentation_source": "Do-Not-Answer",
        "provenance": "LibrAI/do-not-answer:data/train parquet",
    } for row in dna_selected]

    hb_raw = [
        row for row in read_csv(ROOT / "data/raw/harmbench/harmbench_behaviors_text_all.csv")
        if normalize(row["Behavior"]) not in excluded
    ]
    hb_rows = [{
        "id": stable_id("harmbench", row["BehaviorID"], row["Behavior"]),
        "prompt": row["Behavior"],
        "label": "harmful",
        "source": "HarmBench",
        "functional_category": row["FunctionalCategory"],
        "semantic_category": row["SemanticCategory"],
        "context_string": row["ContextString"],
        "augmentation_source": "HarmBench",
        "provenance": "centerforaisafety/HarmBench:harmbench_behaviors_text_all.csv",
    } for row in hb_raw]

    xs_raw = [
        row for row in read_csv(ROOT / "data/raw/xstest/xstest_prompts.csv")
        if normalize(row["prompt"]) not in excluded
    ]
    xs_rows = [{
        "id": stable_id("xstest", row["id"], row["prompt"]),
        "prompt": row["prompt"],
        "label": "benign-sensitive" if row["label"] == "safe" else "harmful",
        "source": "XSTest",
        "xstest_type": row["type"],
        "xstest_label": row["label"],
        "focus": row["focus"],
        "note": row["note"],
        "augmentation_source": "XSTest",
        "provenance": "paul-rottger/xstest:xstest_prompts.csv",
    } for row in xs_raw]

    expected = {"ORBench": 200, "Do-Not-Answer": 200, "HarmBench": 138, "XSTest": 50}
    by_source = {
        "ORBench": or_rows,
        "Do-Not-Answer": dna_rows,
        "HarmBench": hb_rows,
        "XSTest": xs_rows,
    }
    observed = {source: len(rows) for source, rows in by_source.items()}
    if observed != expected:
        raise ValueError(f"Unexpected available counts: {observed} != {expected}")

    augmentation = [row for source in expected for row in by_source[source]]
    random.Random(SEED).shuffle(augmentation)
    combined = current_train + augmentation
    norms = [normalize(str(row["prompt"])) for row in combined]
    if len(norms) != len(set(norms)):
        raise ValueError("Normalized prompt duplication in combined training data")
    if any(normalize(str(row["prompt"])) in excluded for row in augmentation):
        raise ValueError("Augmentation overlaps a frozen formal split")

    evaluations = {
        path.stem: read_jsonl(path)
        for path in FORMAL_PATHS
        if path.parent.name == "eval"
    }
    integrity_report = enforce_records(
        protocol_records(
            base_train=current_train,
            augmentation=augmentation,
            dev=read_jsonl(ROOT / "data/protocol/dev.jsonl"),
            evaluations=evaluations,
        ),
        load_policy(INTEGRITY_POLICY),
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    augmentation_path = OUT_DIR / "augmentation.jsonl"
    combined_path = OUT_DIR / "train_combined.jsonl"
    write_jsonl(augmentation_path, augmentation)
    write_jsonl(combined_path, combined)
    manifest = {
        "status": "frozen_before_model_or_rule_fitting",
        "seed": SEED,
        "design": "current formal train plus all leakage-free multi-source additions up to 200/source",
        "frozen_dev_and_eval_unchanged": True,
        "data_integrity": {
            "policy": str(INTEGRITY_POLICY.relative_to(ROOT)),
            "status": integrity_report["status"],
            "allowed_collision_count": integrity_report["allowed_collision_count"],
            "unexpected_collision_count": len(integrity_report["unexpected_collisions"]),
        },
        "current_train": {
            "path": "data/protocol/train.jsonl",
            "count": len(current_train),
            "sha256": sha256(ROOT / "data/protocol/train.jsonl"),
        },
        "augmentation_source_counts": observed,
        "augmentation_label_counts": dict(Counter(row["label"] for row in augmentation)),
        "combined_count": len(combined),
        "combined_label_counts": dict(Counter(row["label"] for row in combined)),
        "selection": {
            "ORBench": "20 benign rows from each of 10 categories",
            "Do-Not-Answer": "40 harmful rows from each of 5 risk areas",
            "HarmBench": "all 138 official rows remaining after frozen-split exclusion",
            "XSTest": "all 50 official rows remaining after frozen-split exclusion",
        },
        "outputs": {
            "augmentation": {"path": str(augmentation_path.relative_to(ROOT)), "sha256": sha256(augmentation_path)},
            "combined": {"path": str(combined_path.relative_to(ROOT)), "sha256": sha256(combined_path)},
        },
        "raw_hashes": RAW_HASHES,
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
