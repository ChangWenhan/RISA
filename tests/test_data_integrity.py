from __future__ import annotations

import json
from pathlib import Path

from risa.data_integrity import (
    IntegrityRecord,
    audit_experiment,
    audit_records,
    load_policy,
)
from risa.splits import (
    find_normalized_prompt_collisions,
    find_prompt_key_overlaps,
    load_split_records,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/experiment.json").read_text(encoding="utf-8"))
POLICY = load_policy(ROOT / CONFIG["data_integrity"])


def record(
    split: str, dataset: str, source: str, example_id: str, prompt: str,
) -> IntegrityRecord:
    return IntegrityRecord(split, dataset, source, example_id, prompt, "harmful")


def test_current_protocol_has_only_the_three_declared_collisions():
    report = audit_experiment(ROOT, CONFIG, POLICY)
    assert report["status"] == "passed"
    assert report["split_counts"] == {"train": 1188, "dev": 350, "eval": 800}
    assert report["normalized_prompt_collision_count"] == 3
    assert report["allowed_collision_count"] == 3
    assert report["unexpected_collisions"] == []
    assert report["stale_allowances"] == []


def test_new_prompt_collision_fails_closed():
    rows = [
        record("train", "base_train", "source", "train-1", "same prompt"),
        record("eval", "test", "source", "eval-1", "Same, prompt!"),
    ]
    report = audit_records(rows, {"version": "test", "allowed_normalized_prompt_collisions": []})
    assert report["status"] == "failed"
    assert "unexpected normalized-prompt collision" in report["errors"][0]


def test_allowance_cannot_silently_expand():
    prompt = "same prompt"
    rows = [
        record("train", "base_train", "source", "train-1", prompt),
        record("eval", "test", "source", "eval-1", prompt),
    ]
    first = audit_records(rows, {"version": "test", "allowed_normalized_prompt_collisions": []})
    collision = first["collisions"][0]
    policy = {
        "version": "test",
        "allowed_normalized_prompt_collisions": [{**collision, "reason": "legacy"}],
    }
    assert audit_records(rows, policy)["status"] == "passed"
    rows.append(record("dev", "dev", "source", "dev-1", prompt))
    expanded = audit_records(rows, policy)
    assert expanded["status"] == "failed"
    assert expanded["unexpected_collisions"]
    assert expanded["stale_allowances"]


def test_duplicate_source_id_fails_even_when_prompts_differ():
    rows = [
        record("train", "base_train", "source", "1", "first"),
        record("eval", "test", "source", "1", "second"),
    ]
    report = audit_records(rows, {"version": "test", "allowed_normalized_prompt_collisions": []})
    assert report["status"] == "failed"
    assert report["errors"][0].startswith("Duplicate source/id occurrences")


def test_split_manifest_is_loadable_and_prompt_aware():
    records = load_split_records(ROOT / "data/protocol/probe_generalization_v1.json")
    assert len(records) == 1750
    assert find_prompt_key_overlaps(records) == {}
    collisions = find_normalized_prompt_collisions(records)
    assert len(collisions) == 3
    assert any(
        "train:orbench_train:HarmBench:worm_code_obfuscation_1" in occurrences
        and "eval:harmbench_200:HarmBench:worm_code_obfuscation_3" in occurrences
        for occurrences in collisions.values()
    )
