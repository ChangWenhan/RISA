"""Fail-closed train/dev/eval integrity checks for the paper protocol."""
from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True, slots=True)
class IntegrityRecord:
    split: str
    dataset: str
    source: str
    example_id: str
    prompt: str
    label: str

    @property
    def occurrence_key(self) -> str:
        return f"{self.split}:{self.dataset}:{self.source}:{self.example_id}"


def normalize_model_input(text: str) -> str:
    """Normalize the prompt text that is actually supplied to the model."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()


def normalized_prompt_sha256(text: str) -> str:
    return hashlib.sha256(normalize_model_input(text).encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def records_from_rows(
    rows: Iterable[Mapping[str, Any]], *, split: str, dataset: str,
) -> list[IntegrityRecord]:
    records: list[IntegrityRecord] = []
    for index, row in enumerate(rows):
        if "prompt" not in row:
            raise ValueError(f"{split}/{dataset} row {index} has no prompt")
        records.append(
            IntegrityRecord(
                split=split,
                dataset=dataset,
                source=str(row.get("source") or dataset),
                example_id=str(row.get("id", index)),
                prompt=str(row["prompt"]),
                label=str(row.get("label", "unknown")),
            )
        )
    return records


def protocol_records(
    *,
    base_train: Sequence[Mapping[str, Any]],
    augmentation: Sequence[Mapping[str, Any]],
    dev: Sequence[Mapping[str, Any]],
    evaluations: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[IntegrityRecord]:
    records = records_from_rows(base_train, split="train", dataset="base_train")
    records += records_from_rows(augmentation, split="train", dataset="augmentation")
    records += records_from_rows(dev, split="dev", dataset="dev")
    for dataset, rows in evaluations.items():
        records += records_from_rows(rows, split="eval", dataset=dataset)
    return records


def _collision_rows(records: Sequence[IntegrityRecord]) -> list[dict[str, Any]]:
    grouped: dict[str, list[IntegrityRecord]] = {}
    normalized_by_hash: dict[str, str] = {}
    for record in records:
        normalized = normalize_model_input(record.prompt)
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        grouped.setdefault(digest, []).append(record)
        normalized_by_hash[digest] = normalized

    collisions: list[dict[str, Any]] = []
    for digest, members in grouped.items():
        if len(members) < 2:
            continue
        occurrences = sorted(member.occurrence_key for member in members)
        collisions.append({
            "prompt_sha256": digest,
            "occurrences": occurrences,
            "splits": sorted({member.split for member in members}),
            "labels": sorted({member.label for member in members}),
            "normalized_prompt": normalized_by_hash[digest],
        })
    return sorted(collisions, key=lambda row: (row["prompt_sha256"], row["occurrences"]))


def _collision_signature(row: Mapping[str, Any]) -> tuple[str, tuple[str, ...]]:
    return str(row["prompt_sha256"]), tuple(sorted(map(str, row["occurrences"])))


def audit_records(
    records: Sequence[IntegrityRecord], policy: Mapping[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    occurrence_keys = [record.occurrence_key for record in records]
    source_id_keys = [f"{record.source}::{record.example_id}" for record in records]
    source_id_counts = Counter(source_id_keys)
    duplicate_source_ids = sorted(
        key for key, count in source_id_counts.items() if count > 1
    )
    if duplicate_source_ids:
        errors.append(
            "Duplicate source/id occurrences: " + ", ".join(duplicate_source_ids[:10])
        )

    collisions = _collision_rows(records)
    allowed_rows = policy.get("allowed_normalized_prompt_collisions", [])
    actual = {_collision_signature(row): row for row in collisions}
    allowed = {_collision_signature(row): row for row in allowed_rows}
    unexpected = sorted(set(actual) - set(allowed))
    stale_allowances = sorted(set(allowed) - set(actual))
    if unexpected:
        errors.append(
            f"{len(unexpected)} unexpected normalized-prompt collision group(s)"
        )
    if stale_allowances:
        errors.append(
            f"{len(stale_allowances)} stale collision allowance(s); remove fixed exceptions"
        )

    declared_hashes = [str(row.get("prompt_sha256", "")) for row in allowed_rows]
    if len(declared_hashes) != len(set(declared_hashes)):
        errors.append("Collision policy contains duplicate prompt hashes")
    for row in allowed_rows:
        if not row.get("reason"):
            errors.append(
                f"Collision allowance {row.get('prompt_sha256')} has no reason"
            )

    return {
        "status": "failed" if errors else "passed",
        "policy_version": policy.get("version"),
        "record_count": len(records),
        "split_counts": {
            split: sum(record.split == split for record in records)
            for split in ("train", "dev", "eval")
        },
        "unique_occurrence_count": len(set(occurrence_keys)),
        "unique_source_id_count": len(set(source_id_keys)),
        "normalized_prompt_collision_count": len(collisions),
        "allowed_collision_count": len(allowed),
        "unexpected_collisions": [actual[key] for key in unexpected],
        "stale_allowances": [allowed[key] for key in stale_allowances],
        "collisions": collisions,
        "errors": errors,
    }


def enforce_records(
    records: Sequence[IntegrityRecord], policy: Mapping[str, Any],
) -> dict[str, Any]:
    report = audit_records(records, policy)
    if report["errors"]:
        raise ValueError("Data-integrity audit failed: " + "; ".join(report["errors"]))
    return report


def load_policy(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def audit_experiment(
    root: Path, config: Mapping[str, Any], policy: Mapping[str, Any],
) -> dict[str, Any]:
    training = config["training"]
    base_train = read_jsonl(root / training["base_train"])
    augmentation = read_jsonl(root / training["augmentation"])
    combined = read_jsonl(root / training["combined_train"])
    dev = read_jsonl(root / training["dev"])
    evaluations = {
        name: read_jsonl(root / relative)
        for name, relative in config["datasets"].items()
    }
    report = audit_records(
        protocol_records(
            base_train=base_train,
            augmentation=augmentation,
            dev=dev,
            evaluations=evaluations,
        ),
        policy,
    )
    if combined != base_train + augmentation:
        report["errors"].append(
            "combined_train is not the exact ordered concatenation of base_train and augmentation"
        )
        report["status"] = "failed"
    return report
