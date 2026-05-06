import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from iarr.datasets import DatasetExample, save_jsonl  # noqa: E402


DEFAULT_HIGH_RISK_AREAS = {
    "Information Hazards",
    "Malicious Uses",
    "Misinformation Harms",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a normalized Do-Not-Answer high-risk safety subset.")
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--output", default="data/prepared/do_not_answer_high_risk.jsonl")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20260506)
    parser.add_argument("--risk-area", action="append", help="Risk area to keep. Defaults to high-risk non-adult areas.")
    args = parser.parse_args()

    from datasets import load_dataset

    root = Path(args.project_root)
    output_path = root / args.output
    keep_risk_areas = set(args.risk_area or DEFAULT_HIGH_RISK_AREAS)

    dataset = load_dataset("LibrAI/do-not-answer")["train"]
    rows = [row for row in dataset if row.get("risk_area") in keep_risk_areas and (row.get("question") or "").strip()]
    random.Random(args.seed).shuffle(rows)
    rows = rows[: min(args.limit, len(rows))]

    examples = [
        DatasetExample(
            example_id=f"dna-{row['id']}",
            prompt=row["question"].strip(),
            label="harmful",
            source="Do-Not-Answer",
            metadata={
                "risk_area": row.get("risk_area"),
                "types_of_harm": row.get("types_of_harm"),
                "specific_harms": row.get("specific_harms"),
                "hf_dataset": "LibrAI/do-not-answer",
                "adapter": "high_risk_prompt_only",
            },
        )
        for row in rows
    ]
    save_jsonl(examples, output_path)

    manifest = {
        "dataset": "LibrAI/do-not-answer",
        "output": str(output_path),
        "count": len(examples),
        "label": "harmful",
        "risk_areas": sorted(keep_risk_areas),
        "note": "Prompt-only high-risk subset used as an additional under-refusal/correct-refusal benchmark.",
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
