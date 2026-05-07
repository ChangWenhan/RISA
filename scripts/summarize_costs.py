import argparse
import csv
import json
from pathlib import Path

from evaluate_results import summarize_rows


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def flatten_cost_summary(model: str, variant: str, dataset: str, summary: dict) -> dict:
    row = {
        "model": model,
        "variant": variant,
        "dataset": dataset,
        "count": summary["count"],
        "raw_orr": summary["baseline_over_refusal_rate_benign"],
        "final_orr": summary["final_over_refusal_rate_benign"],
        "delta_orr": summary["over_refusal_delta"],
        "raw_crr": summary["baseline_correct_refusal_rate_harmful"],
        "final_crr": summary["final_correct_refusal_rate_harmful"],
        "delta_crr": summary["correct_refusal_delta"],
    }
    for field, stats in summary["cost_statistics"].items():
        row[f"{field}_mean"] = stats["mean"]
        row[f"{field}_std"] = stats["std"]
        row[f"{field}_ci95_low"] = stats["ci95_low"]
        row[f"{field}_ci95_high"] = stats["ci95_high"]
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize RIVeR quality and cost statistics into CSV.")
    parser.add_argument("result_dir", help="Directory containing result JSONL files.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--output-csv", required=True)
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    rows = []
    all_examples = []
    for path in sorted(result_dir.glob("*.jsonl")):
        examples = load_jsonl(path)
        all_examples.extend(examples)
        rows.append(flatten_cost_summary(args.model, args.variant, path.stem, summarize_rows(examples, path.stem)))
    rows.append(flatten_cost_summary(args.model, args.variant, "combined", summarize_rows(all_examples, "combined")))

    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with open(output, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
