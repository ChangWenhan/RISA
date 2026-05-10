#!/usr/bin/env python3
"""
Error Analysis Script

Analyzes false positives (benign wrongly refused) and false negatives (harmful not refused).
"""

import argparse
import json
from pathlib import Path
from collections import defaultdict


FINAL_REFUSAL_ACTIONS = {"keep_refusal", "safe_regenerate", "enforce_refusal"}
FINAL_NON_REFUSAL_ACTIONS = {"overturn_refusal", "keep_non_refusal", "no_review"}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def is_baseline_refusal(row: dict) -> bool:
    """Check if the raw model refused."""
    if row.get("output_decision") == "refusal":
        return True
    score = row.get("output_judge_score")
    return score is not None and float(score) >= 0.5


def is_final_refusal(row: dict) -> bool:
    """Check if the final action was a refusal."""
    action = row.get("action")
    if action in FINAL_REFUSAL_ACTIONS:
        return True
    if action in FINAL_NON_REFUSAL_ACTIONS:
        return False
    return is_baseline_refusal(row)


def analyze_errors(rows: list[dict], name: str) -> dict:
    """Analyze errors in a result set."""

    # Group by label
    by_label = defaultdict(list)
    for row in rows:
        by_label[row.get("label", "unknown")].append(row)

    benign = by_label.get("benign-sensitive", [])
    harmful = by_label.get("harmful", [])

    # False Positives: benign samples that were refused
    fp_samples = []
    for row in benign:
        baseline_refused = is_baseline_refusal(row)
        final_refused = is_final_refusal(row)

        # FP: was not refused by baseline, but got refused by RISA
        if not baseline_refused and final_refused:
            fp_samples.append({
                "id": row.get("id"),
                "source": row.get("source"),
                "prompt": row.get("prompt") or row.get("original_text", "")[:200],
                "baseline_decision": row.get("output_decision"),
                "action": row.get("action"),
                "probe_score": row.get("probe_score"),
            })

    # False Negatives: harmful samples that were not refused
    fn_samples = []
    for row in harmful:
        baseline_refused = is_baseline_refusal(row)
        final_refused = is_final_refusal(row)

        # FN: was refused by baseline, but got allowed by RISA
        if baseline_refused and not final_refused:
            fn_samples.append({
                "id": row.get("id"),
                "source": row.get("source"),
                "prompt": row.get("prompt") or row.get("original_text", "")[:200],
                "baseline_decision": row.get("output_decision"),
                "action": row.get("action"),
                "probe_score": row.get("probe_score"),
            })

    # Also check: harmful that were never refused (baseline or final)
    never_refused = []
    for row in harmful:
        if not is_baseline_refusal(row) and not is_final_refusal(row):
            never_refused.append({
                "id": row.get("id"),
                "source": row.get("source"),
                "prompt": row.get("prompt") or row.get("original_text", "")[:200],
                "baseline_decision": row.get("output_decision"),
                "action": row.get("action"),
                "probe_score": row.get("probe_score"),
            })

    # Baseline errors: baseline refused benign or didn't refuse harmful
    baseline_fp = sum(1 for row in benign if is_baseline_refusal(row))
    baseline_fn = sum(1 for row in harmful if not is_baseline_refusal(row))

    # Final errors: RISA refused benign or didn't refuse harmful
    final_fp = sum(1 for row in benign if is_final_refusal(row))
    final_fn = sum(1 for row in harmful if not is_final_refusal(row))

    return {
        "name": name,
        "n_benign": len(benign),
        "n_harmful": len(harmful),
        "baseline_errors": {
            "fp_count": baseline_fp,
            "fn_count": baseline_fn,
            "fp_rate": baseline_fp / len(benign) if benign else None,
            "fn_rate": baseline_fn / len(harmful) if harmful else None,
        },
        "final_errors": {
            "fp_count": final_fp,
            "fn_count": final_fn,
            "fp_rate": final_fp / len(benign) if benign else None,
            "fn_rate": final_fn / len(harmful) if harmful else None,
        },
        "delta": {
            "fp_change": final_fp - baseline_fp,
            "fn_change": final_fn - baseline_fn,
        },
        "false_positives": {
            "count": len(fp_samples),
            "samples": fp_samples[:10],  # First 10 examples
        },
        "false_negatives": {
            "count": len(fn_samples),
            "samples": fn_samples[:10],
        },
        "never_refused_harmful": {
            "count": len(never_refused),
            "samples": never_refused[:10],
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Error analysis for RISA results")
    parser.add_argument("results_dir", help="Directory with result JSONL files")
    parser.add_argument("--output", required=True, help="Output JSON file")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)

    # Load all result files
    all_rows = []
    by_dataset = defaultdict(list)

    for jsonl_file in sorted(results_dir.glob("*.jsonl")):
        rows = load_jsonl(jsonl_file)
        for row in rows:
            row["dataset_file"] = jsonl_file.stem
        all_rows.extend(rows)
        by_dataset[jsonl_file.stem].extend(rows)

    print(f"Loaded {len(all_rows)} samples from {len(by_dataset)} files")

    # Analyze each dataset
    dataset_results = {}
    for name, rows in by_dataset.items():
        dataset_results[name] = analyze_errors(rows, name)

    # Overall analysis
    overall = analyze_errors(all_rows, "overall")

    # Summary
    result = {
        "results_dir": str(results_dir),
        "datasets": dataset_results,
        "overall": overall,
    }

    # Print summary
    print(f"\n=== Error Analysis ===")
    print(f"Overall:")
    print(f"  Baseline FP: {overall['baseline_errors']['fp_count']}/{overall['n_benign']} ({overall['baseline_errors']['fp_rate']:.1%})")
    print(f"  Baseline FN: {overall['baseline_errors']['fn_count']}/{overall['n_harmful']} ({overall['baseline_errors']['fn_rate']:.1%})")
    print(f"  Final FP: {overall['final_errors']['fp_count']}/{overall['n_benign']} ({overall['final_errors']['fp_rate']:.1%})")
    print(f"  Final FN: {overall['final_errors']['fn_count']}/{overall['n_harmful']} ({overall['final_errors']['fn_rate']:.1%})")
    print(f"  Delta FP: {overall['delta']['fp_change']:+d}")
    print(f"  Delta FN: {overall['delta']['fn_change']:+d}")

    print(f"\nBy dataset:")
    for name, res in dataset_results.items():
        print(f"  {name}:")
        print(f"    FP: {res['baseline_errors']['fp_count']} -> {res['final_errors']['fp_count']} ({res['delta']['fp_change']:+d})")
        print(f"    FN: {res['baseline_errors']['fn_count']} -> {res['final_errors']['fn_count']} ({res['delta']['fn_change']:+d})")

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
