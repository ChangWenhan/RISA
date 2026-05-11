#!/usr/bin/env python3
"""Create a formal train/dev/eval manifest for probe experiments.

The manifest does not invent data. It only records user-supplied JSONL files,
imports an existing evaluation suite when requested, and enforces prompt-key
disjointness across splits.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from iarr.splits import build_prompt_key, load_jsonl_rows  # noqa: E402


def parse_spec(text: str) -> tuple[str, str]:
    if "=" not in text:
        path = Path(text)
        return path.stem, text
    name, path = text.split("=", 1)
    return name, path


def load_eval_suite_manifest(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    entries: list[dict] = []
    for name, item in payload.get("datasets", {}).items():
        entries.append(
            {
                "name": name,
                "path": item["path"],
            }
        )
    return entries


def collect_keys(path: Path, default_name: str) -> set[str]:
    keys: set[str] = set()
    for idx, row in enumerate(load_jsonl_rows(path)):
        source = str(row.get("source") or default_name)
        example_id = str(row.get("id", idx))
        keys.add(build_prompt_key(source, example_id))
    return keys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--protocol-name", default="probe_generalization_v1")
    parser.add_argument("--train", action="append", default=[], help="Dataset as name=path")
    parser.add_argument("--dev", action="append", default=[], help="Dataset as name=path")
    parser.add_argument("--eval", action="append", default=[], help="Dataset as name=path")
    parser.add_argument("--eval-suite-manifest", help="Import eval datasets from an existing experiment-suite manifest.")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    split_entries = {
        "train": [parse_spec(item) for item in args.train],
        "dev": [parse_spec(item) for item in args.dev],
        "eval": [parse_spec(item) for item in args.eval],
    }
    if args.eval_suite_manifest:
        for item in load_eval_suite_manifest(Path(args.eval_suite_manifest)):
            split_entries["eval"].append((item["name"], item["path"]))

    if not split_entries["train"] or not split_entries["dev"] or not split_entries["eval"]:
        raise ValueError("A formal probe manifest requires at least one dataset in each of train/dev/eval.")

    manifest = {
        "protocol_name": args.protocol_name,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "id_key": "source::id",
        "notes": args.notes,
        "splits": {
            "train": [],
            "dev": [],
            "eval": [],
        },
    }

    keys_by_split: dict[str, set[str]] = {"train": set(), "dev": set(), "eval": set()}
    for split_name, specs in split_entries.items():
        for dataset_name, raw_path in specs:
            path = Path(raw_path).resolve()
            if not path.exists():
                raise FileNotFoundError(path)
            dataset_keys = collect_keys(path, dataset_name)
            keys_by_split[split_name].update(dataset_keys)
            manifest["splits"][split_name].append(
                {
                    "name": dataset_name,
                    "path": str(path),
                }
            )

    overlaps = {
        "train_dev": sorted(keys_by_split["train"] & keys_by_split["dev"]),
        "train_eval": sorted(keys_by_split["train"] & keys_by_split["eval"]),
        "dev_eval": sorted(keys_by_split["dev"] & keys_by_split["eval"]),
    }
    active_overlaps = {name: keys for name, keys in overlaps.items() if keys}
    if active_overlaps:
        preview = {name: keys[:5] for name, keys in active_overlaps.items()}
        raise ValueError(
            "Split overlap detected. Formal probe experiments require disjoint prompt keys. "
            f"Examples: {json.dumps(preview, ensure_ascii=False)}"
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    summary = {
        split: {
            "datasets": len(items),
            "prompt_keys": len(keys_by_split[split]),
        }
        for split, items in manifest["splits"].items()
    }
    print(json.dumps({"output": str(output_path), "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
