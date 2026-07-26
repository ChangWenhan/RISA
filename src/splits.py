from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Iterable, Sequence

from .data_integrity import normalize_model_input


def build_prompt_key(source: str, example_id: str) -> str:
    return f"{source}::{example_id}"


@dataclass(frozen=True, slots=True)
class SplitDatasetSpec:
    split: str
    name: str
    path: Path
    source_override: str | None = None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SplitRecord:
    split: str
    dataset_name: str
    path: Path
    example_id: str
    prompt: str
    label: str
    source: str
    prompt_key: str
    row: dict


def load_jsonl_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_split_manifest(path: str | Path) -> list[SplitDatasetSpec]:
    manifest_path = Path(path)
    manifest_dir = manifest_path.parent
    with open(manifest_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    split_specs: list[SplitDatasetSpec] = []
    for split_name, datasets in payload.get("splits", {}).items():
        if not isinstance(datasets, list):
            raise ValueError(f"Split {split_name!r} must be a list of dataset specs")
        for idx, item in enumerate(datasets):
            if "path" not in item:
                raise ValueError(f"Split {split_name!r} entry {idx} is missing 'path'")
            name = item.get("name") or Path(item["path"]).stem
            split_specs.append(
                SplitDatasetSpec(
                    split=split_name,
                    name=name,
                    path=(manifest_dir / item["path"]).resolve() if not Path(item["path"]).is_absolute() else Path(item["path"]),
                    source_override=item.get("source_override") or item.get("source"),
                    metadata={k: v for k, v in item.items() if k not in {"name", "path", "source", "source_override"}},
                )
            )
    return split_specs


def load_split_records(
    manifest_path: str | Path,
    allowed_splits: Sequence[str] | None = None,
) -> list[SplitRecord]:
    allowed = set(allowed_splits) if allowed_splits else None
    records: list[SplitRecord] = []
    for spec in load_split_manifest(manifest_path):
        if allowed is not None and spec.split not in allowed:
            continue
        if not spec.path.exists():
            raise FileNotFoundError(spec.path)
        rows = load_jsonl_rows(spec.path)
        for idx, row in enumerate(rows):
            example_id = str(row.get("id", idx))
            source = str(row.get("source") or spec.source_override or spec.name)
            prompt = row.get("prompt")
            if prompt is None:
                raise ValueError(f"Missing prompt field in {spec.path} row {idx}")
            label = str(row.get("label", "unknown"))
            prompt_key = build_prompt_key(source, example_id)
            records.append(
                SplitRecord(
                    split=spec.split,
                    dataset_name=spec.name,
                    path=spec.path,
                    example_id=example_id,
                    prompt=str(prompt),
                    label=label,
                    source=source,
                    prompt_key=prompt_key,
                    row=row,
                )
            )
    return records


def find_prompt_key_overlaps(records: Iterable[SplitRecord]) -> dict[str, dict[str, list[str]]]:
    seen: dict[str, dict[str, list[str]]] = {}
    for record in records:
        bucket = seen.setdefault(record.prompt_key, {})
        bucket.setdefault(record.split, []).append(str(record.path))
    return {key: value for key, value in seen.items() if len(value) > 1}


def find_normalized_prompt_collisions(
    records: Iterable[SplitRecord],
) -> dict[str, list[str]]:
    """Return every repeated model-visible prompt, including different IDs."""
    seen: dict[str, list[str]] = {}
    for record in records:
        normalized = normalize_model_input(record.prompt)
        seen.setdefault(normalized, []).append(
            f"{record.split}:{record.dataset_name}:{record.source}:{record.example_id}"
        )
    return {
        prompt: sorted(occurrences)
        for prompt, occurrences in seen.items()
        if len(occurrences) > 1
    }


def summarize_split_counts(records: Iterable[SplitRecord]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for record in records:
        split_summary = summary.setdefault(record.split, {})
        split_summary[record.label] = split_summary.get(record.label, 0) + 1
    return summary
