#!/usr/bin/env python3
"""Run the six mandatory paper variants for every configured model."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def complete(directory: Path, dataset_names: list[str]) -> bool:
    for name in dataset_names:
        path = directory / f"{name}.jsonl"
        if not path.exists() or sum(1 for line in path.open(encoding="utf-8") if line.strip()) != 200:
            return False
    return True


def fresh_run_config(
    directory: Path, *, model: str, variant: str, model_path: str,
    derived_thresholds: dict, probe_path: Path, probe_scores_path: Path,
) -> bool:
    path = directory / "run_config.json"
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    if (
        payload.get("protocol") != "paper"
        or payload.get("variant") != variant
        or payload.get("model_path") != model_path
    ):
        return False
    if variant == "base":
        return True
    runtime = payload.get("config", {})
    threshold_match = (
        payload.get("threshold_model_key") == model
        and abs(float(runtime.get("tau_allow", -1)) - float(derived_thresholds["tau_allow"])) < 1e-12
        and abs(float(runtime.get("tau_refuse", -1)) - float(derived_thresholds["tau_refuse"])) < 1e-12
    )
    if not threshold_match:
        return False
    if variant == "rules_only":
        return True
    return (
        payload.get("probe_artifact_sha256") == file_sha256(probe_path)
        and payload.get("probe_scores_sha256") == file_sha256(probe_scores_path)
    )


def row_count(path: Path) -> int:
    return sum(1 for line in path.open(encoding="utf-8") if line.strip()) if path.exists() else 0


def requires_matched_full_run(variant: str) -> bool:
    """Only derived comparison variants depend on Full-RISA responses.

    Full-RISA is the source run and must be able to start in an empty output
    directory.  Base and every ablation are materialized afterwards from its
    aligned original responses and available regenerations.
    """
    return variant != "full_risa"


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
    parser.add_argument("--reuse-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    selected = args.models or list(config["models"])
    unknown = sorted(set(selected) - set(config["models"]))
    if unknown:
        parser.error(f"Unknown model keys: {unknown}")
    dataset_names = list(config["datasets"])
    generation = config["generation"]
    threshold_payload = json.loads((ROOT / config["thresholds"]).read_text(encoding="utf-8"))

    for model in selected:
        spec = config["models"][model]
        required = [spec["model_path"], spec["probe_path"], spec["probe_scores_path"], config["rules"], config["thresholds"], config["variants"], *config["datasets"].values()]
        missing = [value for value in required if not (Path(value) if Path(value).is_absolute() else ROOT / value).exists()]
        if missing:
            raise FileNotFoundError(f"{model} missing inputs: {missing}")
        for variant in args.variants:
            output = ROOT / config["output_root"] / f"{model}_{variant}"
            is_complete = complete(output, dataset_names)
            is_fresh = fresh_run_config(
                output, model=model, variant=variant, model_path=spec["model_path"],
                derived_thresholds=threshold_payload["derived_by_model"][model],
                probe_path=ROOT / spec["probe_path"],
                probe_scores_path=ROOT / spec["probe_scores_path"],
            )
            stale_config = (output / "run_config.json").exists() and not is_fresh
            if is_complete and not args.overwrite and not args.preflight_only:
                if is_fresh:
                    print(f"[skip] {model}/{variant}: complete and configuration-matched", flush=True)
                    continue
                print(f"[stale] {model}/{variant}: complete rows but mismatched run configuration", flush=True)
            if args.overwrite:
                for name in dataset_names:
                    (output / f"{name}.jsonl").unlink(missing_ok=True)
                (output / "run_config.json").unlink(missing_ok=True)
            pending = dataset_names if args.preflight_only or stale_config else [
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
                "--threshold-model-key", model,
                "--variant-config", config["variants"],
                "--torch-dtype", generation["torch_dtype"],
                "--vllm-max-model-len", str(generation["max_model_len"]),
                "--vllm-max-num-seqs", str(generation["max_num_seqs"]),
                "--generation-max-new-tokens", str(generation["max_new_tokens"]),
                "--regeneration-max-new-tokens", str(generation["regeneration_max_new_tokens"]),
                "--generation-temperature", str(generation["temperature"]),
                "--generation-top-p", str(generation["top_p"]),
                "--vllm-gpu-memory-utilization", str(args.gpu_memory_utilization),
            ]
            if not args.preflight_only and requires_matched_full_run(variant):
                full_dir = ROOT / config["output_root"] / f"{model}_full_risa"
                if not complete(full_dir, dataset_names):
                    raise FileNotFoundError(
                        f"{model}: full_risa must be complete before matched variant {variant}"
                    )
                # A variant can contain regenerations that Full-RISA did not need
                # (for example when rules override a probe-only decision). Preserve
                # that historical cache first, then fall back to the aligned full run.
                regeneration_dir = output if complete(output, dataset_names) else full_dir
                command.extend([
                    "--reuse-originals-dir", str(full_dir),
                    "--reuse-regenerations-dir", str(regeneration_dir),
                ])
                if regeneration_dir != full_dir:
                    command.extend([
                        "--additional-reuse-regenerations-dir", str(full_dir),
                    ])
                if args.reuse_only:
                    command.append("--reuse-only")
            for name in pending:
                command.extend(["--dataset", f"{name}={config['datasets'][name]}"])
            if args.preflight_only:
                command.append("--preflight-only")
            print(f"[run] {model}/{variant}", flush=True)
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
