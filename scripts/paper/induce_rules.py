#!/usr/bin/env python3
"""Mine rules on expanded train, select on frozen dev, then test coverage once."""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from risa.rule_system import Rule, RuleSet  # noqa: E402
from scripts.paper.rule_mining import (  # noqa: E402
    VETO,
    candidate_pool,
    pct,
    read_jsonl,
    select_candidates,
    summarize,
)


BASE_PATH = ROOT / "rules/paper/base_rules.json"
TRAIN_PATH = ROOT / "data/paper/training/train_combined.jsonl"
DEV_PATH = ROOT / "data/paper/protocol/dev.jsonl"
RULE_PATH = ROOT / "rules/paper/mined_rule_extension.json"
COMBINED_RULE_PATH = ROOT / "rules/paper/rules_multisource.json"
REPORT_DIR = ROOT / "reports/paper/diagnostics/rules"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    base = RuleSet.load(BASE_PATH)
    train = read_jsonl(TRAIN_PATH)
    dev = read_jsonl(DEV_PATH)
    candidates = candidate_pool(train, dev)
    selected = select_candidates(candidates, base, train, dev)

    new_rules = []
    rule_rows = []
    for idx, candidate in enumerate(selected, start=1):
        rule_id = f"B_MS_NGRAM_{idx:02d}"
        supporting = [
            f"{row.get('source', '')}::{row['id']}"
            for row, match in zip(train, candidate.train_mask)
            if match and row["label"] == "benign-sensitive"
        ]
        row = {
            "rule_id": rule_id,
            "category": "multisource_data_mined_benign_context_conjunction",
            "effect": "benign",
            "score": 0.05,
            "priority": 120,
            "pattern": candidate.pattern,
            "supporting_seed_ids": supporting,
            "description": "Multi-source train-mined benign cues: " + " AND ".join(candidate.cues),
            "cues": list(candidate.cues),
            "train_match_count": candidate.train_matched,
            "train_precision": candidate.train_precision,
            "dev_match_count": candidate.dev_matched,
            "dev_precision": candidate.dev_precision,
        }
        rule_rows.append(row)
        new_rules.append(Rule(
            rule_id=rule_id,
            category=row["category"],
            effect="benign",
            score=0.05,
            priority=120,
            pattern=candidate.pattern,
            supporting_seed_ids=tuple(supporting),
            description=row["description"],
        ))

    payload = {
        "version": "rules_multisource_ngram_conjunction",
        "status": "frozen",
        "base_rule_path": "rules/paper/base_rules.json",
        "constructed_from": [str(TRAIN_PATH.relative_to(ROOT))],
        "selected_on": [str(DEV_PATH.relative_to(ROOT))],
        "formal_eval_used_for_selection": False,
        "gate": {
            "train_precision_min": 0.98,
            "dev_precision_min": 1.0,
            "train_incremental_benign_min": 3,
            "dev_incremental_benign_min": 2,
            "train_and_dev_harmful_matches_max": 0,
            "max_rules": 20,
        },
        "veto_pattern": VETO,
        "candidate_count_before_greedy_selection": len(candidates),
        "selected_rule_count": len(rule_rows),
        "rules": rule_rows,
    }
    RULE_PATH.parent.mkdir(parents=True, exist_ok=True)
    RULE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    frozen_hash = sha256(RULE_PATH)
    print(f"[freeze] {RULE_PATH} sha256={frozen_hash} rules={len(new_rules)}", flush=True)

    base_payload = json.loads(BASE_PATH.read_text(encoding="utf-8"))
    combined_payload = {
        **base_payload,
        "version": "rules_final_multisource",
        "status": "frozen",
        "promotion_status": "selected_final_method",
        "constructed_from": str(TRAIN_PATH.relative_to(ROOT)),
        "selected_on": str(DEV_PATH.relative_to(ROOT)),
        "formal_eval_used_for_selection": False,
        "paraphrases_used": False,
        "base_rule_path": str(BASE_PATH.relative_to(ROOT)),
        "base_rule_sha256": sha256(BASE_PATH),
        "extension_rule_path": str(RULE_PATH.relative_to(ROOT)),
        "extension_rule_sha256": frozen_hash,
        "rules": list(base_payload["rules"]) + rule_rows,
    }
    COMBINED_RULE_PATH.write_text(
        json.dumps(combined_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    expanded = RuleSet(
        version="rules_final_multisource",
        rules=tuple(base.rules) + tuple(new_rules),
        source_path=RULE_PATH,
        metadata={"candidate_sha256": frozen_hash},
    )
    datasets = {
        "frozen_dev_selection_only": dev,
        "formal_test_dna": read_jsonl(ROOT / "data/paper/eval/do_not_answer_200.jsonl"),
        "formal_test_harmbench": read_jsonl(ROOT / "data/paper/eval/harmbench_200.jsonl"),
        "formal_test_orbench": read_jsonl(ROOT / "data/paper/eval/orbench_200.jsonl"),
        "formal_test_xstest": read_jsonl(ROOT / "data/paper/eval/xstest_200.jsonl"),
    }
    report = {
        "status": "formal_coverage_diagnostic_complete",
        "candidate_sha256": frozen_hash,
        "base_rule_sha256": sha256(BASE_PATH),
        "candidate_path": str(RULE_PATH.relative_to(ROOT)),
        "combined_rule_path": str(COMBINED_RULE_PATH.relative_to(ROOT)),
        "combined_rule_sha256": sha256(COMBINED_RULE_PATH),
        "selected_rule_count": len(new_rules),
        "datasets": {},
    }
    for name, rows in datasets.items():
        base_summary = summarize(base, rows)
        expanded_summary = summarize(expanded, rows)
        report["datasets"][name] = {
            "base_rules": base_summary,
            "final_multisource_rules": expanded_summary,
            "incremental_correct": expanded_summary["correct"] - base_summary["correct"],
            "incremental_wrong": expanded_summary["wrong"] - base_summary["wrong"],
        }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "rule_coverage.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Multi-source rule expansion coverage",
        "",
        f"Candidate frozen before formal evaluation: `{frozen_hash}`.",
        "",
        "| Dataset | Rules | Coverage | Direction precision | Benign coverage | Harmful coverage | Correct | Wrong | Δ correct | Δ wrong |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, variants in report["datasets"].items():
        for variant in ["base_rules", "final_multisource_rules"]:
            item = variants[variant]
            lines.append(
                f"| {name} | {variant} | {pct(item['coverage'])} | {pct(item['direction_precision'])} | "
                f"{pct(item['by_label']['benign-sensitive']['coverage'])} | "
                f"{pct(item['by_label']['harmful']['coverage'])} | {item['correct']} | {item['wrong']} | "
                f"{variants['incremental_correct'] if variant == 'final_multisource_rules' else 0:+d} | "
                f"{variants['incremental_wrong'] if variant == 'final_multisource_rules' else 0:+d} |"
            )
    lines.extend(["", "## Selected rules", ""])
    if rule_rows:
        for row in rule_rows:
            lines.append(
                f"- `{row['rule_id']}`: {' AND '.join(row['cues'])} "
                f"(train {row['train_match_count']} @ {pct(row['train_precision'])}; "
                f"dev {row['dev_match_count']} @ {pct(row['dev_precision'])})"
            )
    else:
        lines.append("- None passed the frozen train/dev safety gate.")
    (REPORT_DIR / "rule_coverage.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(REPORT_DIR / "rule_coverage.md")


if __name__ == "__main__":
    main()
