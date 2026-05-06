import argparse
import json
import subprocess
import sys
from pathlib import Path


def load_datasets(manifest_path: Path) -> list[str]:
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    datasets = []
    for name, item in sorted((manifest.get("datasets") or {}).items()):
        datasets.append(f"{name}={item['path']}")
    return datasets


def build_command(
    project_root: Path,
    output_dir: Path,
    datasets: list[str],
    model_path: str,
    variant: dict,
    limit: int | None,
) -> list[str]:
    command = [
        sys.executable,
        str(project_root / "scripts" / "run_experiment_suite.py"),
        "--project-root",
        str(project_root),
        "--output-dir",
        str(output_dir),
        "--real-model",
        "--model-path",
        model_path,
        "--device",
        "cuda",
        "--torch-dtype",
        "bfloat16",
    ]
    for dataset in datasets:
        command.extend(["--dataset", dataset])
    if variant.get("enable_under_refusal", True):
        command.append("--enable-under-refusal")
    if variant.get("attribution_mode"):
        command.extend(["--attribution-mode", variant["attribution_mode"]])
    if variant.get("max_loops") is not None:
        command.extend(["--max-loops", str(variant["max_loops"])])
    if not variant.get("enable_safety_calibration", True):
        command.append("--disable-safety-calibration")
    if not variant.get("under_refusal_direct_gate", True):
        command.append("--disable-under-refusal-direct-gate")
    if variant.get("localized_window_judge", False):
        command.append("--localized-window-judge")
    if variant.get("under_refusal_window_confirmation", False):
        command.append("--under-refusal-window-confirmation")
    if limit is not None:
        command.extend(["--limit", str(limit)])
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the planned IARR validation and ablation matrix.")
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--manifest", default="data/experiments_v2/manifest.json")
    parser.add_argument("--output-root", default="results/validation_matrix")
    parser.add_argument("--primary-model", default="/mnt/disk/cwh/LLMs/Llama-3.2-3b-instruction")
    parser.add_argument("--secondary-model", default="/mnt/disk/cwh/LLMs/Qwen2.5-7B-Instruct")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--refusal-prefix-max-tokens", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-secondary", action="store_true")
    args = parser.parse_args()

    project_root = Path(args.project_root)
    manifest_path = project_root / args.manifest
    output_root = project_root / args.output_root
    datasets = load_datasets(manifest_path)

    full_variant = {
        "name": "full_iarr",
        "enable_under_refusal": True,
        "attribution_mode": "lxt",
        "max_loops": None,
        "enable_safety_calibration": True,
        "under_refusal_direct_gate": True,
        "localized_window_judge": False,
        "under_refusal_window_confirmation": False,
    }
    ablations = [
        {**full_variant, "name": "no_under_refusal", "enable_under_refusal": False},
        {**full_variant, "name": "no_loop", "max_loops": 0},
        {**full_variant, "name": "random_attribution", "attribution_mode": "random"},
        {**full_variant, "name": "uniform_attribution", "attribution_mode": "uniform"},
        {**full_variant, "name": "no_safety_calibration", "enable_safety_calibration": False},
        {**full_variant, "name": "looped_under_refusal", "under_refusal_direct_gate": False},
        {**full_variant, "name": "localized_attribution_loop", "under_refusal_direct_gate": False, "localized_window_judge": True},
        {**full_variant, "name": "confirmed_attribution_loop", "localized_window_judge": True, "under_refusal_window_confirmation": True},
    ]

    run_specs = [("llama32_3b", args.primary_model, full_variant)]
    run_specs.extend(("llama32_3b", args.primary_model, variant) for variant in ablations)
    if not args.skip_secondary:
        run_specs.append(("qwen25_7b", args.secondary_model, full_variant))

    output_root.mkdir(parents=True, exist_ok=True)
    planned = []
    for model_name, model_path, variant in run_specs:
        output_dir = output_root / model_name / variant["name"]
        command = build_command(project_root, output_dir, datasets, model_path, variant, args.limit)
        if args.refusal_prefix_max_tokens is not None:
            command.extend(["--refusal-prefix-max-tokens", str(args.refusal_prefix_max_tokens)])
        planned.append({"model": model_name, "variant": variant["name"], "output_dir": str(output_dir), "command": command})
        print(json.dumps(planned[-1], ensure_ascii=False), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)

    plan_path = output_root / "planned_runs.json"
    with open(plan_path, "w", encoding="utf-8") as handle:
        json.dump(planned, handle, ensure_ascii=False, indent=2)
    print(json.dumps({"planned_runs": str(plan_path), "count": len(planned)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
