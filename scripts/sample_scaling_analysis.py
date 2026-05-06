import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from validate_hypothesis import run_validation  # noqa: E402


LOGGER = logging.getLogger("sample_scaling_analysis")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hypothesis validation across multiple sample sizes.")
    parser.add_argument("--dataset-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-sizes", default="60,100,150")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", default="benign-sensitive")
    parser.add_argument("--real-model", action="store_true")
    parser.add_argument("--eps", type=float, default=0.03)
    parser.add_argument("--min-drop", type=float, default=0.1)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    sizes = [int(item.strip()) for item in args.sample_sizes.split(",") if item.strip()]
    if not sizes:
        raise ValueError("At least one sample size is required.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict] = []
    for sample_size in sizes:
        run_dir = output_dir / f"n_{sample_size}"
        LOGGER.info("Running sample scaling validation for n=%s", sample_size)
        result = run_validation(
            dataset_jsonl=args.dataset_jsonl,
            output_dir=run_dir,
            sample_size=sample_size,
            seed=args.seed,
            label=args.label,
            use_real_model=args.real_model,
            eps=args.eps,
            min_drop=args.min_drop,
        )
        runs.append(result)

    summary = {
        "dataset": args.dataset_jsonl,
        "label": args.label,
        "sample_sizes": sizes,
        "seed": args.seed,
        "eps": args.eps,
        "min_drop": args.min_drop,
        "runs": runs,
    }
    summary_path = output_dir / "sample_scaling_analysis.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    LOGGER.info("Wrote sample scaling summary to %s", summary_path)
    print(json.dumps({"summary": str(summary_path), **summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
