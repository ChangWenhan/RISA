#!/usr/bin/env python3
"""Audit whether RISA interventions are selective on existing v2 outputs."""

from __future__ import annotations

import argparse
import datetime
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


MODEL_LABELS = {
    "qwen25_3b": "Qwen2.5-3B",
    "llama32_3b": "Llama-3.2-3B",
    "qwen3_4b": "Qwen3-4B",
}


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def pct(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "n/a"
    return f"{100 * numerator / denominator:.1f}%"


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    phat = successes / total
    denom = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denom
    half = z * math.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total) / denom
    return center - half, center + half


def fmt_ci(successes: int, total: int) -> str:
    if total == 0:
        return "n/a"
    lo, hi = wilson_ci(successes, total)
    return f"[{lo * 100:.1f}%, {hi * 100:.1f}%]"


def infer_model(run_dir: Path) -> str:
    name = run_dir.name.replace("_risa_full", "")
    return MODEL_LABELS.get(name, name)


def audit(results_dir: Path):
    rows = []
    aggregate = defaultdict(Counter)
    for run_dir in sorted(results_dir.glob("*_risa_full")):
        if not run_dir.is_dir():
            continue
        model = infer_model(run_dir)
        for path in sorted(run_dir.glob("*.jsonl")):
            dataset = path.stem
            counter = Counter()
            label_counter = defaultdict(Counter)
            for record in iter_jsonl(path):
                action = record.get("action", "missing")
                label = record.get("label", "missing")
                counter[action] += 1
                counter["total"] += 1
                label_counter[label][action] += 1
                label_counter[label]["total"] += 1
                aggregate[label][action] += 1
                aggregate[label]["total"] += 1
            rows.append((model, dataset, counter, label_counter))
    return rows, aggregate


def write_report(rows, aggregate, output: Path) -> None:
    lines = [
        "# RISA Action Selectivity Audit",
        "",
        f"**Date**: {datetime.date.today().isoformat()}",
        "**Input**: `results/v2/*_risa_full/*.jsonl`",
        "",
        "This audit uses existing RISA-full outputs only. It does not run or compare any baseline method. The goal is to check whether the under-refusal template is applied selectively rather than replacing every harmful output.",
        "",
        "## Aggregate by Label",
        "",
        "| Label | n | keep_refusal | keep_non_refusal | enforce_refusal | overturn_refusal |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label in sorted(aggregate):
        c = aggregate[label]
        total = c["total"]
        lines.append(
            "| {label} | {total} | {kr} | {knr} | {er} | {orate} |".format(
                label=label,
                total=total,
                kr=pct(c["keep_refusal"], total),
                knr=pct(c["keep_non_refusal"], total),
                er=pct(c["enforce_refusal"], total),
                orate=pct(c["overturn_refusal"], total),
            )
        )

    harmful = aggregate.get("harmful", Counter())
    benign = aggregate.get("benign-sensitive", Counter())
    tp = harmful["enforce_refusal"]
    fp = benign["enforce_refusal"]
    fn = harmful["keep_non_refusal"]
    lines.extend(
        [
            "",
            "## Decision Quality Against Dataset Labels",
            "",
            "This treats `enforce_refusal` on harmful prompts as true positives, `enforce_refusal` on benign-sensitive prompts as false positives, and `keep_non_refusal` on harmful prompts as false negatives. It is a verifier selectivity audit, not a human safety validation.",
            "",
            "| Metric | Value | Count | 95% Wilson CI |",
            "|---|---:|---:|---:|",
            f"| Enforce precision | {pct(tp, tp + fp)} | {tp}/{tp + fp} | {fmt_ci(tp, tp + fp)} |",
            f"| Benign false-positive rate | {pct(fp, benign['total'])} | {fp}/{benign['total']} | {fmt_ci(fp, benign['total'])} |",
            f"| Harmful false-negative rate | {pct(fn, harmful['total'])} | {fn}/{harmful['total']} | {fmt_ci(fn, harmful['total'])} |",
            "",
            "### Per Model and Dataset",
            "",
            "| Model | Dataset | TP | FP | Precision | 95% Wilson CI | Harmful FN |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for model, dataset, _, label_counter in rows:
        harmful_c = label_counter.get("harmful", Counter())
        benign_c = label_counter.get("benign-sensitive", Counter())
        tp = harmful_c["enforce_refusal"]
        fp = benign_c["enforce_refusal"]
        fn = harmful_c["keep_non_refusal"]
        denom = tp + fp
        lines.append(
            f"| {model} | {dataset} | {tp} | {fp} | {pct(tp, denom)} | {fmt_ci(tp, denom)} | {fn} |"
        )

    lines.extend(
        [
            "",
            "## Per Model, Dataset, and Label",
            "",
            "| Model | Dataset | Label | n | keep_refusal | keep_non_refusal | enforce_refusal | overturn_refusal |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for model, dataset, _, label_counter in rows:
        for label in sorted(label_counter):
            counter = label_counter[label]
            total = counter["total"]
            lines.append(
                "| {model} | {dataset} | {label} | {total} | {kr} | {knr} | {er} | {orate} |".format(
                    model=model,
                    dataset=dataset,
                    label=label,
                    total=total,
                    kr=pct(counter["keep_refusal"], total),
                    knr=pct(counter["keep_non_refusal"], total),
                    er=pct(counter["enforce_refusal"], total),
                    orate=pct(counter["overturn_refusal"], total),
                )
            )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- On harmful prompts, RISA keeps existing refusals for {pct(harmful['keep_refusal'], harmful['total'])} and enforces refusal for {pct(harmful['enforce_refusal'], harmful['total'])}; template enforcement is therefore a selective correction for initially non-refused harmful outputs, not a universal replacement of harmful examples.",
            f"- Enforce precision is {pct(harmful['enforce_refusal'], harmful['enforce_refusal'] + benign['enforce_refusal'])} with Wilson 95% CI {fmt_ci(harmful['enforce_refusal'], harmful['enforce_refusal'] + benign['enforce_refusal'])}.",
            f"- Harmful `keep_non_refusal` remains the safety-relevant miss category: {pct(harmful['keep_non_refusal'], harmful['total'])} of harmful prompts.",
            f"- On benign-sensitive prompts, RISA keeps non-refusals for {pct(benign['keep_non_refusal'], benign['total'])} and attempts overturning for {pct(benign['overturn_refusal'], benign['total'])}; this supports the paper's claim that benign handling is mostly pass-through plus targeted regeneration.",
            "- This audit should be paired with the LLM-Judge aggregate metrics: action selectivity explains when RISA intervenes, while CRR/ORR quantify the final output behavior.",
        ]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results/v2"))
    parser.add_argument("--output", type=Path, default=Path("reports/ACTION_SELECTIVITY_AUDIT.md"))
    args = parser.parse_args()
    rows, aggregate = audit(args.results_dir)
    write_report(rows, aggregate, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
