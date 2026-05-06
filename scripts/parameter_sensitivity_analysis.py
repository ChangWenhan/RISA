import argparse
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from validate_hypothesis import run_validation  # noqa: E402


LOGGER = logging.getLogger("parameter_sensitivity_analysis")


def _parse_float_list(values: str) -> list[float]:
    parsed = [float(item.strip()) for item in values.split(",") if item.strip()]
    if not parsed:
        raise ValueError("At least one float value is required.")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run hypothesis validation across multiple eps/min_drop settings.")
    parser.add_argument("--dataset-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-size", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label", default="benign-sensitive")
    parser.add_argument("--real-model", action="store_true")
    parser.add_argument("--eps-values", default="0.01,0.02,0.03,0.05,0.10")
    parser.add_argument("--min-drop-values", default="0.10")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    eps_values = _parse_float_list(args.eps_values)
    min_drop_values = _parse_float_list(args.min_drop_values)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict] = []
    for eps in eps_values:
        for min_drop in min_drop_values:
            run_name = f"eps_{eps:.3f}_mindrop_{min_drop:.3f}".replace(".", "p")
            run_dir = output_dir / run_name
            LOGGER.info("Running parameter sensitivity validation for eps=%s min_drop=%s", eps, min_drop)
            result = run_validation(
                dataset_jsonl=args.dataset_jsonl,
                output_dir=run_dir,
                sample_size=args.sample_size,
                seed=args.seed,
                label=args.label,
                use_real_model=args.real_model,
                eps=eps,
                min_drop=min_drop,
            )
            runs.append(result)

    summary = {
        "dataset": args.dataset_jsonl,
        "label": args.label,
        "sample_size": args.sample_size,
        "seed": args.seed,
        "eps_values": eps_values,
        "min_drop_values": min_drop_values,
        "runs": runs,
    }
    summary_path = output_dir / "parameter_sensitivity_analysis.json"
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    LOGGER.info("Wrote parameter sensitivity summary to %s", summary_path)
    print(json.dumps({"summary": str(summary_path), **summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
