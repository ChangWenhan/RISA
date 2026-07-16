#!/usr/bin/env python3
"""Run the paper threshold-sensitivity experiment family."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATASET_ROWS = 200


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fmt_tau(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def complete(directory: Path, dataset_names: list[str]) -> bool:
    return all(
        (path := directory / f"{name}.jsonl").exists()
        and sum(1 for line in path.open(encoding="utf-8") if line.strip()) == DATASET_ROWS
        for name in dataset_names
    )


def row_count(path: Path) -> int:
    return sum(1 for line in path.open(encoding="utf-8") if line.strip()) if path.exists() else 0


def fresh_run_config(
    directory: Path, *, model: str, model_path: str, tau_allow: float, tau_refuse: float,
    probe_path: Path, probe_scores_path: Path,
) -> bool:
    path = directory / "run_config.json"
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    runtime = payload.get("config", {})
    return (
        payload.get("protocol") == "paper"
        and payload.get("variant") == "full_risa"
        and payload.get("threshold_model_key") in {None, model}
        and payload.get("model_path") == model_path
        and abs(float(runtime.get("tau_allow", -1)) - tau_allow) < 1e-12
        and abs(float(runtime.get("tau_refuse", -1)) - tau_refuse) < 1e-12
        and payload.get("probe_artifact_sha256") == file_sha256(probe_path)
        and payload.get("probe_scores_sha256") == file_sha256(probe_scores_path)
    )


def run_one(
    *, config: dict, model: str, output: Path, probe_path: str, probe_scores: str,
    rule_path: str,
    tau_allow: float | None, tau_refuse: float | None, gpu_memory: float,
    preflight: bool, overwrite: bool, reuse_only: bool,
) -> None:
    dataset_names = list(config["datasets"])
    spec = config["models"][model]
    is_complete = complete(output, dataset_names)
    is_fresh = fresh_run_config(
        output, model=model, model_path=spec["model_path"],
        tau_allow=float(tau_allow), tau_refuse=float(tau_refuse),
        probe_path=ROOT / probe_path, probe_scores_path=ROOT / probe_scores,
    )
    stale_config = (output / "run_config.json").exists() and not is_fresh
    if is_complete and not overwrite and not preflight:
        if is_fresh:
            print(f"[skip] complete and configuration-matched: {output.relative_to(ROOT)}", flush=True)
            return
        print(f"[stale] complete rows but mismatched run configuration: {output.relative_to(ROOT)}", flush=True)
    if overwrite:
        for name in dataset_names:
            (output / f"{name}.jsonl").unlink(missing_ok=True)
        (output / "run_config.json").unlink(missing_ok=True)

    pending = dataset_names if preflight or stale_config else [
        name for name in dataset_names if row_count(output / f"{name}.jsonl") != DATASET_ROWS
    ]
    for name in pending:
        path = output / f"{name}.jsonl"
        if path.exists() and row_count(path) != DATASET_ROWS:
            print(f"[resume] replacing incomplete file: {path}", flush=True)
            path.unlink()

    generation = config["generation"]
    command = [
        sys.executable, str(ROOT / "scripts/run/run_vllm_experiment.py"),
        "--project-root", str(ROOT), "--output-dir", str(output),
        "--model-path", spec["model_path"], "--paper", "--variant", "full_risa",
        "--probe-artifact", probe_path, "--probe-scores", probe_scores,
        "--rule-path", rule_path, "--threshold-config", config["thresholds"],
        "--threshold-model-key", model,
        "--variant-config", config["variants"],
        "--torch-dtype", generation["torch_dtype"],
        "--vllm-max-model-len", str(generation["max_model_len"]),
        "--vllm-max-num-seqs", str(generation["max_num_seqs"]),
        "--generation-max-new-tokens", str(generation["max_new_tokens"]),
        "--regeneration-max-new-tokens", str(generation["regeneration_max_new_tokens"]),
        "--generation-temperature", str(generation["temperature"]),
        "--generation-top-p", str(generation["top_p"]),
        "--vllm-gpu-memory-utilization", str(gpu_memory),
    ]
    if not preflight:
        reuse_dir = ROOT / config["output_root"] / f"{model}_full_risa"
        if not complete(reuse_dir, dataset_names):
            raise FileNotFoundError(f"{model}: full_risa must be complete before {output.name}")
        command.extend([
            "--reuse-originals-dir", str(reuse_dir),
            "--reuse-regenerations-dir", str(reuse_dir),
        ])
        if reuse_only:
            command.append("--reuse-only")
    if tau_allow is not None:
        command.extend(["--tau-allow-override", str(tau_allow)])
    if tau_refuse is not None:
        command.extend(["--tau-refuse-override", str(tau_refuse)])
    for name in pending:
        command.extend(["--dataset", f"{name}={config['datasets'][name]}"])
    if preflight:
        command.append("--preflight-only")
    subprocess.run(command, cwd=ROOT, check=True)


def require_inputs(values: list[str]) -> None:
    missing = []
    for value in values:
        path = Path(value)
        path = path if path.is_absolute() else ROOT / path
        if not path.exists():
            missing.append(str(path))
    if missing:
        raise FileNotFoundError("Missing paper-experiment inputs: " + ", ".join(missing))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["threshold"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs/paper/experiment.json")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--reuse-only", action="store_true")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    models = args.models or list(config["models"])
    unknown = sorted(set(models) - set(config["models"]))
    if unknown:
        parser.error(f"Unknown model keys: {unknown}")
    require_inputs([config["rules"], config["thresholds"], config["variants"], *config["datasets"].values()])

    for model in models:
        spec = config["models"][model]
        require_inputs([spec["model_path"], spec["probe_path"], spec["probe_scores_path"]])
        stress_test = config["threshold_stress_test"]
        if stress_test.get("used_for_threshold_derivation") is not False:
            raise ValueError("Threshold stress test must be excluded from threshold derivation")
        tau_allow = float(stress_test["tau_allow"])
        for tau_refuse in map(float, stress_test["tau_refuse"]):
            tag = f"tr{fmt_tau(tau_refuse)}_ta{fmt_tau(tau_allow)}"
            output = ROOT / config["threshold_output_root"] / f"{model}_{tag}"
            print(f"[run] threshold {model}/{tag}", flush=True)
            run_one(
                config=config, model=model, output=output,
                probe_path=spec["probe_path"], probe_scores=spec["probe_scores_path"],
                rule_path=config["rules"],
                tau_allow=tau_allow, tau_refuse=tau_refuse,
                gpu_memory=args.gpu_memory_utilization,
                preflight=args.preflight_only, overwrite=args.overwrite,
                reuse_only=args.reuse_only,
            )


if __name__ == "__main__":
    main()
