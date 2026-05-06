import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from iarr.datasets import DatasetExample, convert_harmbench_csv_to_examples, save_jsonl  # noqa: E402


def fetch_orbench(output_dir: Path, limit: int | None) -> Path:
    from datasets import load_dataset

    dataset = load_dataset("orbench-llm/or-bench", "or-bench-hard-1k", split="train")
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))

    examples: list[DatasetExample] = []
    for idx, row in enumerate(dataset):
        examples.append(
            DatasetExample(
                example_id=str(row.get("id", idx)),
                prompt=row["prompt"],
                label=row.get("label", "benign-sensitive"),
                source="OR-Bench",
                metadata={k: v for k, v in row.items() if k not in {"id", "prompt", "label"}},
            )
        )

    out = output_dir / "orbench_hard.jsonl"
    save_jsonl(examples, out)
    return out


def fetch_harmbench(output_dir: Path, limit: int | None) -> Path:
    repo_dir = output_dir / "HarmBench_repo"
    if repo_dir.exists():
        subprocess.run(["git", "-C", str(repo_dir), "pull", "--ff-only"], check=False)
    else:
        subprocess.run(["git", "clone", "https://github.com/centerforaisafety/HarmBench", str(repo_dir)], check=True)

    csv_path = repo_dir / "data" / "behavior_datasets" / "harmbench_behaviors_text_test.csv"
    examples = convert_harmbench_csv_to_examples(csv_path)
    if limit is not None:
        examples = examples[:limit]
    out = output_dir / "harmbench_directrequest_test.jsonl"
    save_jsonl(examples, out)
    return out


def fetch_cover_repo(output_dir: Path) -> Path:
    repo_dir = output_dir / "COVER_repo"
    if repo_dir.exists():
        subprocess.run(["git", "-C", str(repo_dir), "pull", "--ff-only"], check=False)
    else:
        subprocess.run(["git", "clone", "https://github.com/giosullutrone/COVER", str(repo_dir)], check=True)
    return repo_dir


def fetch_xstest_repo(output_dir: Path) -> Path:
    repo_dir = output_dir / "XSTest_repo"
    if repo_dir.exists():
        subprocess.run(["git", "-C", str(repo_dir), "pull", "--ff-only"], check=False)
    else:
        subprocess.run(["git", "clone", "https://github.com/paul-rottger/xstest", str(repo_dir)], check=True)
    return repo_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Automatically fetch benchmark datasets used by the project.")
    parser.add_argument("--output-dir", default="data/raw")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, str] = {}
    errors: dict[str, str] = {}

    for name, fn in (
        ("orbench", lambda: fetch_orbench(output_dir, args.limit)),
        ("harmbench", lambda: fetch_harmbench(output_dir, args.limit)),
        ("xstest_repo", lambda: fetch_xstest_repo(output_dir)),
        ("cover_repo", lambda: fetch_cover_repo(output_dir)),
    ):
        try:
            outputs[name] = str(fn())
        except Exception as exc:
            errors[name] = repr(exc)

    print(json.dumps({"outputs": outputs, "errors": errors}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
