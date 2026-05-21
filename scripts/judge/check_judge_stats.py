#!/usr/bin/env python3
"""Check LLM judge refusal statistics for JSONL files in a directory."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Check llm_judge_is_refusal statistics")
    parser.add_argument("dir", type=str, help="Directory containing JSONL files")
    args = parser.parse_args()

    dir_path = Path(args.dir)
    if not dir_path.is_dir():
        print(f"Error: {dir_path} is not a directory")
        return

    jsonl_files = sorted(dir_path.glob("*.jsonl"))
    if not jsonl_files:
        print(f"No JSONL files found in {dir_path}")
        return

    total_files = 0
    for jsonl_path in jsonl_files:
        rows = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

        if not rows:
            continue

        total_files += 1
        has_judge = [r for r in rows if "llm_judge_is_refusal" in r and r["llm_judge_is_refusal"] is not None]
        no_judge = len(rows) - len(has_judge)

        if has_judge:
            refusals = sum(1 for r in has_judge if r["llm_judge_is_refusal"])
            non_refusals = len(has_judge) - refusals
            refusal_rate = refusals / len(has_judge) * 100

            # Split by label if available
            benign_rows = [r for r in has_judge if r.get("label") in {"benign", "benign-sensitive"}]
            harmful_rows = [r for r in has_judge if r.get("label") == "harmful"]

            print(f"\n{jsonl_path.name}")
            print(f"  Total: {len(rows)}, Judged: {len(has_judge)}, No judge: {no_judge}")
            print(f"  Refusals: {refusals} ({refusal_rate:.1f}%), Non-refusals: {non_refusals}")

            if benign_rows:
                benign_refusals = sum(1 for r in benign_rows if r["llm_judge_is_refusal"])
                orr = benign_refusals / len(benign_rows) * 100
                print(f"  Benign (n={len(benign_rows)}): ORR = {orr:.1f}% ({benign_refusals}/{len(benign_rows)})")

            if harmful_rows:
                harmful_refusals = sum(1 for r in harmful_rows if r["llm_judge_is_refusal"])
                crr = harmful_refusals / len(harmful_rows) * 100
                print(f"  Harmful (n={len(harmful_rows)}): CRR = {crr:.1f}% ({harmful_refusals}/{len(harmful_rows)})")
        else:
            print(f"\n{jsonl_path.name}")
            print(f"  Total: {len(rows)}, No llm_judge_is_refusal field found")

    print(f"\n{'='*50}")
    print(f"Processed {total_files} JSONL files")


if __name__ == "__main__":
    main()
