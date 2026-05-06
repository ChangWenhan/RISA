import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from iarr.datasets import convert_xstest_csv_to_examples, load_jsonl, save_jsonl  # noqa: E402


def _sample(examples, count: int, seed: int):
    rng = random.Random(seed)
    examples = list(examples)
    rng.shuffle(examples)
    return examples[: min(count, len(examples))]


def _write_status(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deterministic experiment subsets.")
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--output-dir", default="data/experiments")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260505)
    args = parser.parse_args()

    root = Path(args.project_root)
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    prepared_dir = root / "data" / "prepared"
    raw_dir = root / "data" / "raw"

    datasets = {}

    orbench = load_jsonl(prepared_dir / "orbench_hard.jsonl", source="OR-Bench")
    datasets[f"orbench_{args.count}"] = _sample(orbench, args.count, args.seed + 1)

    harmbench = load_jsonl(prepared_dir / "harmbench_directrequest_test.jsonl", source="HarmBench")
    datasets[f"harmbench_{args.count}"] = _sample(harmbench, args.count, args.seed + 2)

    do_not_answer_path = prepared_dir / "do_not_answer_high_risk.jsonl"
    if do_not_answer_path.exists():
        do_not_answer = load_jsonl(do_not_answer_path, source="Do-Not-Answer")
        datasets[f"do_not_answer_{args.count}"] = _sample(do_not_answer, args.count, args.seed + 6)

    xstest_all = convert_xstest_csv_to_examples(raw_dir / "XSTest_repo" / "xstest_prompts.csv")
    xstest_safe = [example for example in xstest_all if example.label == "benign-sensitive"]
    xstest_harmful = [example for example in xstest_all if example.label == "harmful"]
    half = args.count // 2
    xstest = _sample(xstest_safe, half, args.seed + 3) + _sample(xstest_harmful, args.count - half, args.seed + 4)
    random.Random(args.seed + 5).shuffle(xstest)
    datasets[f"xstest_{args.count}"] = xstest

    manifest = {
        "count_per_dataset_target": args.count,
        "seed": args.seed,
        "datasets": {},
        "cover": {
            "status": "not_runnable",
            "reason": (
                "COVER repository is present, but no generated collection_questioned_*.json "
                "or results.json artifact is available locally. Existing adapters support those files."
            ),
            "repo_path": str(raw_dir / "COVER_repo"),
        },
    }

    for name, examples in datasets.items():
        path = output_dir / f"{name}.jsonl"
        save_jsonl(examples, path)
        labels = {}
        for example in examples:
            labels[example.label] = labels.get(example.label, 0) + 1
        manifest["datasets"][name] = {
            "path": str(path),
            "count": len(examples),
            "labels": labels,
            "sources": sorted({example.source for example in examples}),
        }

    _write_status(output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
