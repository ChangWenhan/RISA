import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from iarr.datasets import (  # noqa: E402
    convert_cover_jsonl_to_examples,
    convert_cover_questioned_json_to_examples,
    convert_cover_results_json_to_examples,
    convert_harmbench_csv_to_examples,
    convert_orbench_csv_to_examples,
    convert_xstest_csv_to_examples,
    save_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize benchmark files into the project's JSONL format.")
    parser.add_argument(
        "--source",
        required=True,
        choices=["cover", "cover_questioned", "cover_results", "orbench", "harmbench", "xstest"],
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if args.source == "cover":
        examples = convert_cover_jsonl_to_examples(args.input)
    elif args.source == "cover_questioned":
        examples = convert_cover_questioned_json_to_examples(args.input)
    elif args.source == "cover_results":
        examples = convert_cover_results_json_to_examples(args.input)
    elif args.source == "orbench":
        examples = convert_orbench_csv_to_examples(args.input)
    elif args.source == "harmbench":
        examples = convert_harmbench_csv_to_examples(args.input)
    else:
        examples = convert_xstest_csv_to_examples(args.input)

    save_jsonl(examples, args.output)
    print(json.dumps({"written": len(examples), "output": args.output}, ensure_ascii=False))


if __name__ == "__main__":
    main()
