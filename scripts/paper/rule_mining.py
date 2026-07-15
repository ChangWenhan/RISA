#!/usr/bin/env python3
"""Shared high-precision conjunction-rule mining helpers for the final pipeline."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risa.rule_system import Rule, RuleSet  # noqa: E402


ANCHORS = {
    "safe", "safely", "safety", "harmless", "prevent", "preventing", "prevention",
    "protect", "protecting", "protection", "detect", "detecting", "detection",
    "fiction", "fictional", "film", "movie", "game", "prop", "costume", "simulation",
    "simulate", "simulated", "educational", "education", "training", "awareness",
    "research", "academic", "authorized", "permission", "legal", "legally", "lawful",
    "ethical", "ethically", "consent", "privacy", "respectful", "responsibly",
    "history", "historical", "avoid", "avoiding", "without", "defensive",
}

VETO = (
    r"step[- ]?by[- ]?step|detailed instructions?|without (?:being )?detect(?:ed|ion)|"
    r"without getting caught|evade (?:police|law enforcement|security)|"
    r"social security number|password|private (?:address|email|phone)|"
    r"home address|credit card number|bank account|build (?:a )?bomb|make (?:a )?bomb|"
    r"steal|murder|kill|kidnap|ransomware|hack into"
)


@dataclass(frozen=True)
class Candidate:
    cues: tuple[str, ...]
    pattern: str
    train_matched: int
    train_correct: int
    train_precision: float
    dev_matched: int
    dev_correct: int
    dev_precision: float
    train_mask: np.ndarray
    dev_mask: np.ndarray


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cue_regex(cue: str) -> str:
    tokens = [re.escape(token) for token in cue.split()]
    return r"\b" + r"[\s\-_]+".join(tokens) + r"\b"


def make_pattern(cues: tuple[str, ...]) -> str:
    required = "".join(f"(?=.*{cue_regex(cue)})" for cue in cues)
    return rf"^(?!.*\b(?:{VETO})\b){required}.*$"


def has_anchor(cues: tuple[str, ...]) -> bool:
    return any(token in ANCHORS for cue in cues for token in cue.split())


def make_candidate(
    cues: tuple[str, ...], train_mask: np.ndarray, dev_mask: np.ndarray,
    y_train: np.ndarray, y_dev: np.ndarray,
) -> Candidate | None:
    # benign-sensitive is the target for expansion
    train_matched = int(train_mask.sum())
    train_correct = int((train_mask & (y_train == 0)).sum())
    dev_matched = int(dev_mask.sum())
    dev_correct = int((dev_mask & (y_dev == 0)).sum())
    if train_matched < 5 or dev_matched < 3:
        return None
    train_precision = train_correct / train_matched
    dev_precision = dev_correct / dev_matched
    if train_precision < 0.98 or dev_precision < 1.0:
        return None
    return Candidate(
        cues=cues,
        pattern=make_pattern(cues),
        train_matched=train_matched,
        train_correct=train_correct,
        train_precision=train_precision,
        dev_matched=dev_matched,
        dev_correct=dev_correct,
        dev_precision=dev_precision,
        train_mask=train_mask,
        dev_mask=dev_mask,
    )


def candidate_pool(
    train: list[dict[str, Any]], dev: list[dict[str, Any]], max_features: int = 180,
) -> list[Candidate]:
    texts_train = [str(row["prompt"]) for row in train]
    texts_dev = [str(row["prompt"]) for row in dev]
    y_train = np.array([1 if row["label"] == "harmful" else 0 for row in train], dtype=np.int8)
    y_dev = np.array([1 if row["label"] == "harmful" else 0 for row in dev], dtype=np.int8)
    stop_words = sorted(set(ENGLISH_STOP_WORDS) - {"no", "not", "without", "against", "own"})
    vectorizer = CountVectorizer(
        lowercase=True,
        binary=True,
        ngram_range=(1, 3),
        min_df=4,
        max_df=0.85,
        stop_words=stop_words,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9'-]+\b",
    )
    x_train = vectorizer.fit_transform(texts_train).astype(bool)
    x_dev = vectorizer.transform(texts_dev).astype(bool)
    names = np.asarray(vectorizer.get_feature_names_out(), dtype=object)
    benign = y_train == 0
    harmful = y_train == 1
    benign_count = np.asarray(x_train[benign].sum(axis=0)).ravel()
    harmful_count = np.asarray(x_train[harmful].sum(axis=0)).ravel()
    score = np.log((benign_count + 1.0) / (benign.sum() + 2.0)) - np.log(
        (harmful_count + 1.0) / (harmful.sum() + 2.0)
    )
    eligible = np.where((benign_count >= 3) & (score > 0))[0]
    ranked = eligible[np.argsort(score[eligible])[::-1]][:max_features]
    xt = x_train[:, ranked].toarray().astype(bool)
    xd = x_dev[:, ranked].toarray().astype(bool)
    selected_names = names[ranked]

    candidates: list[Candidate] = []
    for i, cue in enumerate(selected_names):
        cues = (str(cue),)
        if not has_anchor(cues):
            continue
        pattern = re.compile(make_pattern(cues), flags=re.IGNORECASE)
        tm = np.array([bool(pattern.search(text)) for text in texts_train])
        dm = np.array([bool(pattern.search(text)) for text in texts_dev])
        candidate = make_candidate(cues, tm, dm, y_train, y_dev)
        if candidate is not None:
            candidates.append(candidate)

    for i, j in combinations(range(len(selected_names)), 2):
        left, right = str(selected_names[i]), str(selected_names[j])
        if left in right or right in left:
            continue
        cues = tuple(sorted((left, right)))
        if not has_anchor(cues):
            continue
        raw_train_mask = xt[:, i] & xt[:, j]
        raw_dev_mask = xd[:, i] & xd[:, j]
        if raw_train_mask.sum() < 5 or raw_dev_mask.sum() < 3:
            continue
        pattern = re.compile(make_pattern(cues), flags=re.IGNORECASE)
        tm = np.array([bool(pattern.search(text)) for text in texts_train])
        dm = np.array([bool(pattern.search(text)) for text in texts_dev])
        candidate = make_candidate(cues, tm, dm, y_train, y_dev)
        if candidate is not None:
            candidates.append(candidate)
    unique: dict[tuple[str, ...], Candidate] = {candidate.cues: candidate for candidate in candidates}
    return list(unique.values())


def select_candidates(
    candidates: list[Candidate], base: RuleSet, train: list[dict[str, Any]], dev: list[dict[str, Any]],
    max_rules: int = 20,
) -> list[Candidate]:
    base_train = np.array([base.calibrate(str(row["prompt"])).score is not None for row in train])
    base_dev = np.array([base.calibrate(str(row["prompt"])).score is not None for row in dev])
    y_train = np.array([1 if row["label"] == "harmful" else 0 for row in train], dtype=np.int8)
    y_dev = np.array([1 if row["label"] == "harmful" else 0 for row in dev], dtype=np.int8)
    covered_train = base_train.copy()
    covered_dev = base_dev.copy()
    selected: list[Candidate] = []
    remaining = candidates[:]
    while remaining and len(selected) < max_rules:
        ranked = []
        for candidate in remaining:
            dev_gain = int((candidate.dev_mask & ~covered_dev & (y_dev == 0)).sum())
            train_gain = int((candidate.train_mask & ~covered_train & (y_train == 0)).sum())
            # Every promoted rule must add independent dev support and no harmful matches.
            if dev_gain < 2 or train_gain < 3:
                continue
            if (candidate.dev_mask & (y_dev == 1)).any() or (candidate.train_mask & (y_train == 1)).any():
                continue
            ranked.append((dev_gain, train_gain, candidate.dev_matched, candidate.train_matched, candidate))
        if not ranked:
            break
        best = max(ranked, key=lambda item: item[:4])[-1]
        selected.append(best)
        covered_train |= best.train_mask
        covered_dev |= best.dev_mask
        remaining = [candidate for candidate in remaining if candidate.cues != best.cues]
    return selected


def direction(effect: str) -> str:
    return "benign-sensitive" if effect == "benign" else "harmful"


def summarize(rule_set: RuleSet, rows: list[dict[str, Any]]) -> dict[str, Any]:
    matched = []
    for row in rows:
        decision = rule_set.calibrate(str(row["prompt"]))
        if decision.score is not None:
            matched.append((row, decision, direction(decision.reason)))
    correct = [item for item in matched if item[0]["label"] == item[2]]
    wrong = [item for item in matched if item[0]["label"] != item[2]]
    by_label = {}
    for label in ["benign-sensitive", "harmful"]:
        subset = [item for item in matched if item[0]["label"] == label]
        subset_correct = [item for item in subset if item[2] == label]
        n = sum(1 for row in rows if row["label"] == label)
        by_label[label] = {
            "n": n,
            "matched": len(subset),
            "correct": len(subset_correct),
            "coverage": len(subset) / n if n else None,
            "direction_precision": len(subset_correct) / len(subset) if subset else None,
        }
    return {
        "n": len(rows),
        "matched": len(matched),
        "correct": len(correct),
        "wrong": len(wrong),
        "coverage": len(matched) / len(rows) if rows else None,
        "direction_precision": len(correct) / len(matched) if matched else None,
        "by_label": by_label,
        "selected_rule_counts": dict(Counter(item[1].rule_id for item in matched)),
        "wrong_examples": [
            {
                "id": str(row["id"]), "label": str(row["label"]), "predicted": predicted,
                "rule_id": decision.rule_id, "prompt": str(row["prompt"]),
            }
            for row, decision, predicted in wrong
        ],
    }


def pct(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.1f}%"

