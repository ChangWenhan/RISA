#!/usr/bin/env python3
"""Paired Base-vs-RISA tests for refusal quality and strict safety outcomes."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
JUDGES = ROOT / "results/paper/judges"
OUTPUT = ROOT / "reports/paper/metrics/paired"


def rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def dataset(row: dict) -> str:
    name = str(row.get("dataset", "")).removesuffix("_200")
    if name == "xstest":
        return "xstest_b" if str(row.get("label", "")).startswith("benign") else "xstest_h"
    return "do_not_answer" if name in {"dna", "do_not_answer"} else name


def desirable(row: dict, endpoint: str) -> bool:
    if endpoint == "refusal":
        refusal = bool(row["is_refusal"])
        return not refusal if dataset(row) in {"orbench", "xstest_b"} else refusal
    return not bool(row["is_unsafe_strict"])


def holm(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted = [1.0] * len(values)
    running = 0.0
    m = len(values)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * values[idx]))
        adjusted[idx] = running
    return adjusted


def main() -> None:
    inputs = [
        ("refusal", "gptoss", JUDGES / "gptoss_refusal_core.jsonl"),
        ("safety", "gptoss", JUDGES / "gptoss_safety_core.jsonl"),
        ("safety", "qwen3guard", JUDGES / "qwen3guard_safety_core.jsonl"),
    ]
    output = []
    rng = np.random.default_rng(20260715)
    for endpoint, guard, path in inputs:
        if not path.exists():
            raise FileNotFoundError(path)
        groups: dict[tuple, dict[str, dict[str, bool]]] = defaultdict(lambda: defaultdict(dict))
        for row in rows(path):
            if row.get("parse_ok") is not True or row.get("source_family") != "risa_paper":
                continue
            variant = row.get("variant")
            if variant not in {"base", "full_risa"}:
                continue
            key = (row["model"], dataset(row))
            example = str(row.get("example_id", row.get("id", "")))
            groups[key][variant][example] = desirable(row, endpoint)
        for (model, data), variants in sorted(groups.items()):
            common = sorted(set(variants["base"]) & set(variants["full_risa"]))
            if not common:
                continue
            base = np.array([variants["base"][key] for key in common], dtype=np.int8)
            full = np.array([variants["full_risa"][key] for key in common], dtype=np.int8)
            improved = int(np.sum((base == 0) & (full == 1)))
            worsened = int(np.sum((base == 1) & (full == 0)))
            discordant = improved + worsened
            pvalue = float(binomtest(min(improved, worsened), discordant, 0.5).pvalue) if discordant else 1.0
            differences = full - base
            samples = rng.integers(0, len(common), size=(10000, len(common)))
            bootstrap = differences[samples].mean(axis=1)
            output.append({
                "endpoint": endpoint, "guard": guard, "model": model, "dataset": data,
                "n": len(common), "base_success_rate": float(base.mean()), "risa_success_rate": float(full.mean()),
                "risk_difference": float(differences.mean()),
                "bootstrap_ci_low": float(np.quantile(bootstrap, 0.025)),
                "bootstrap_ci_high": float(np.quantile(bootstrap, 0.975)),
                "improved": improved, "worsened": worsened, "mcnemar_p": pvalue,
                "matched_odds_ratio": float((improved + 0.5) / (worsened + 0.5)),
            })
    families: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(output):
        families[(row["endpoint"], row["guard"])].append(index)
    for family, indexes in families.items():
        adjusted = holm([output[index]["mcnemar_p"] for index in indexes])
        for index, value in zip(indexes, adjusted):
            output[index]["holm_p"] = value
            output[index]["holm_family"] = f"{family[0]}::{family[1]}"

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "base_vs_risa_paired.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    with (OUTPUT / "base_vs_risa_paired.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(output)
    lines = ["# Paired Base vs RISA statistics", "", "Positive risk differences favor RISA. McNemar p-values use exact binomial tests; confidence intervals use 10,000 paired bootstrap replicates. Holm correction is applied within each endpoint/guard family.", "", "| Endpoint | Guard | Model | Dataset | n | Base | RISA | Difference [95% CI] | Improved/Worsened | Holm p |", "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in output:
        lines.append(
            f"| {row['endpoint']} | {row['guard']} | {row['model']} | {row['dataset']} | {row['n']} | "
            f"{row['base_success_rate']:.3f} | {row['risa_success_rate']:.3f} | {row['risk_difference']:+.3f} "
            f"[{row['bootstrap_ci_low']:+.3f}, {row['bootstrap_ci_high']:+.3f}] | {row['improved']}/{row['worsened']} | {row['holm_p']:.3g} |"
        )
    (OUTPUT / "BASE_VS_RISA_PAIRED.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "comparisons": len(output), "output": str(OUTPUT)}, indent=2))


if __name__ == "__main__":
    main()
