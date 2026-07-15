"""Small validation helpers for the frozen paper experiment."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


REQUIRED_RESULT_FIELDS = {
    "id", "source", "label", "prompt", "original_response", "final_response",
    "action", "rule_score", "probe_score", "score_source",
    "regeneration_was_empty", "regeneration_was_refusal", "fallback_used",
    "finalization_policy",
}


@dataclass(frozen=True, slots=True)
class VariantConfig:
    name: str
    enable_rules: bool
    enable_probe: bool
    enable_over_refusal: bool
    enable_under_refusal: bool


def load_variants(path: str | Path) -> dict[str, VariantConfig]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    variants = {
        name: VariantConfig(name=name, **values)
        for name, values in payload["variants"].items()
    }
    required = {"base", "full_risa", "rules_only", "probe_only", "over_only", "under_only"}
    if set(variants) != required:
        raise ValueError(f"Variant set must be exactly {sorted(required)}")
    return variants


def validate_probe_coverage(prompts: Iterable[Any], scores: Mapping[str, float]) -> None:
    expected = {f"{prompt.source}::{prompt.example_id}" for prompt in prompts}
    missing = sorted(expected - set(scores))
    if missing:
        raise KeyError(f"Probe coverage failure: {len(missing)} missing keys ({', '.join(missing[:10])})")


def validate_result_row(row: Mapping[str, Any]) -> None:
    missing = sorted(REQUIRED_RESULT_FIELDS - set(row))
    if missing:
        raise ValueError(f"Result row missing fields: {missing}")
    if row["finalization_policy"] != "use_regeneration":
        raise ValueError("Unexpected finalization policy")
