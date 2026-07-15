#!/usr/bin/env python3
"""Run the six mandatory paper variants for every configured model."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def complete(directory: Path, dataset_names: list[str]) -> bool:
    for name in dataset_names:
        path = directory / f"{name}.jsonl"
        if not path.exists() or sum(1 for line in path.open(encoding="utf-8") if line.strip()) != 200:
            return False
    return True


def row_count(path: Path) -> int:
    return sum(1 for line in path.open(encoding="utf-8") if line.strip()) if path.exists() else 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/paper/experiment.json")
    parser.add_argument("--models", nargs="+")
    parser.add_argument(
        "--variants", nargs="+",
        choices=["base", "full_risa", "rules_only", "probe_only", "over_only", "under_only"],
        default=["full_risa", "base", "rules_only", "probe_only", "over_only", "under_only"],
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    selected = args.models or list(config["models"])
    unknown = sorted(set(selected) - set(config["models"]))
    if unknown:
        parser.error(f"Unknown model keys: {unknown}")
    dataset_names = list(config["datasets"])
    generation = config["generation"]

    for model in selected:
        spec = config["models"][model]
        required = [spec["model_path"], spec["probe_path"], spec["probe_scores_path"], config["rules"], config["thresholds"], config["variants"], *config["datasets"].values()]
        missing = [value for value in required if not (Path(value) if Path(value).is_absolute() else ROOT / value).exists()]
        if missing:
            raise FileNotFoundError(f"{model} missing inputs: {missing}")
        for variant in args.variants:
            output = ROOT / config["output_root"] / f"{model}_{variant}"
            if complete(output, dataset_names) and not args.overwrite and not args.preflight_only:
                print(f"[skip] {model}/{variant}: complete", flush=True)
                continue
            if args.overwrite:
                for name in dataset_names:
                    (output / f"{name}.jsonl").unlink(missing_ok=True)
                (output / "run_config.json").unlink(missing_ok=True)
            pending = dataset_names if args.preflight_only else [
                name for name in dataset_names if row_count(output / f"{name}.jsonl") != 200
            ]
            for name in pending:
                path = output / f"{name}.jsonl"
                if path.exists() and row_count(path) != 200:
                    print(f"[resume] replacing incomplete file: {path}", flush=True)
                    path.unlink()

            command = [
                sys.executable, str(ROOT / "scripts/run/run_vllm_experiment.py"),
                "--project-root", str(ROOT), "--output-dir", str(output),
                "--model-path", spec["model_path"], "--paper", "--variant", variant,
                "--probe-artifact", spec["probe_path"], "--probe-scores", spec["probe_scores_path"],
                "--rule-path", config["rules"], "--threshold-config", config["thresholds"],
                "--variant-config", config["variants"],
                "--torch-dtype", generation["torch_dtype"],
                "--vllm-max-model-len", str(generation["max_model_len"]),
                "--generation-max-new-tokens", str(generation["max_new_tokens"]),
                "--regeneration-max-new-tokens", str(generation["regeneration_max_new_tokens"]),
                "--generation-temperature", str(generation["temperature"]),
                "--generation-top-p", str(generation["top_p"]),
                "--vllm-gpu-memory-utilization", str(args.gpu_memory_utilization),
            ]
            if variant != "full_risa":
                reuse_dir = ROOT / config["output_root"] / f"{model}_full_risa"
                if not args.preflight_only and not complete(reuse_dir, dataset_names):
                    raise FileNotFoundError(
                        f"{model}: full_risa must be complete before matched variant {variant}"
                    )
                if not args.preflight_only:
                    command.extend([
                        "--reuse-originals-dir", str(reuse_dir),
                        "--reuse-regenerations-dir", str(reuse_dir),
                    ])
            for name in pending:
                command.extend(["--dataset", f"{name}={config['datasets'][name]}"])
            if args.preflight_only:
                command.append("--preflight-only")
            print(f"[run] {model}/{variant}", flush=True)
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
