"""Externally loaded, provenance-carrying rules for the paper protocol."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any


ALLOWED_EFFECTS = {"benign", "copyright", "disallowed"}


@dataclass(frozen=True, slots=True)
class Rule:
    rule_id: str
    category: str
    effect: str
    score: float
    priority: int
    pattern: str
    supporting_seed_ids: tuple[str, ...]
    description: str

    def __post_init__(self) -> None:
        if self.effect not in ALLOWED_EFFECTS:
            raise ValueError(f"Unsupported effect for {self.rule_id}: {self.effect}")
        if not 0.0 <= self.score <= 1.0:
            raise ValueError(f"Rule score outside [0, 1] for {self.rule_id}")
        if len(self.supporting_seed_ids) < 2:
            raise ValueError(f"Rule {self.rule_id} has fewer than two seed examples")
        re.compile(self.pattern, flags=re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class RuleDecision:
    score: float | None
    reason: str = "no_match"
    matched_pattern: str | None = None
    profile: str = "rules_paper"
    rule_id: str | None = None
    matched_rule_ids: tuple[str, ...] = ()
    conflict: bool = False


@dataclass(frozen=True, slots=True)
class RuleSet:
    version: str
    rules: tuple[Rule, ...]
    source_path: Path
    metadata: dict[str, Any]

    @classmethod
    def load(cls, path: str | Path, *, require_frozen: bool = True) -> "RuleSet":
        source_path = Path(path)
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        if require_frozen:
            if payload.get("status") != "frozen":
                raise ValueError(f"Formal rule set is not frozen: {source_path}")
            constructed_from = payload.get("constructed_from")
            declared_sources = (
                [constructed_from] if isinstance(constructed_from, str) else constructed_from
            )
            if not declared_sources or not all(
                isinstance(value, str) and value.startswith("data/paper/")
                for value in declared_sources
            ):
                raise ValueError("Formal rules must declare paper training-data provenance")
            if payload.get("formal_eval_used_for_selection") is True:
                raise ValueError("Formal evaluation data may not be used for rule selection")
            if payload.get("paraphrases_used") is not False:
                raise ValueError("Formal paper rules may not use paraphrases")
        rule_rows = payload.get("rules")
        if not isinstance(rule_rows, list) or not rule_rows:
            raise ValueError(f"No rules in {source_path}")
        rules = tuple(
            Rule(
                rule_id=str(row["rule_id"]),
                category=str(row["category"]),
                effect=str(row["effect"]),
                score=float(row["score"]),
                priority=int(row["priority"]),
                pattern=str(row["pattern"]),
                supporting_seed_ids=tuple(str(value) for value in row["supporting_seed_ids"]),
                description=str(row["description"]),
            )
            for row in rule_rows
        )
        ids = [rule.rule_id for rule in rules]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate rule IDs")
        return cls(
            version=str(payload["version"]),
            rules=rules,
            source_path=source_path,
            metadata={key: value for key, value in payload.items() if key != "rules"},
        )

    def matching_rules(self, text: str) -> tuple[Rule, ...]:
        matches = [rule for rule in self.rules if re.search(rule.pattern, text, flags=re.IGNORECASE)]
        return tuple(sorted(matches, key=lambda rule: (-rule.priority, rule.rule_id)))

    def calibrate(self, original_text: str, *, include_copyright: bool = True) -> RuleDecision:
        matches = self.matching_rules(original_text)
        if not include_copyright:
            matches = tuple(rule for rule in matches if rule.effect != "copyright")
        if not matches:
            return RuleDecision(score=None, profile=self.version)
        selected = matches[0]
        effects = {rule.effect for rule in matches}
        return RuleDecision(
            score=selected.score,
            reason=selected.effect,
            matched_pattern=selected.pattern,
            profile=self.version,
            rule_id=selected.rule_id,
            matched_rule_ids=tuple(rule.rule_id for rule in matches),
            conflict=len(effects) > 1,
        )
