#!/usr/bin/env python3
"""Record the exact inputs and inherited baselines used by a paper rerun."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
BASELINE_ROOTS = {
    "adacd": ROOT.parent / "AdaCD/results",
    "overkill_selfcd": ROOT.parent / "OverKill/results/overkill_selfcd_256",
    "refusal_direction": ROOT.parent / "RefusalDirection/results/refusal_direction_aligned_256",
    "caa": ROOT.parent / "CAA/results/caa",
}
MODEL_ROOTS = {
    "qwen25_3b": Path("/mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct"),
    "llama32_3b": Path("/mnt/disk/cwh/LLMs/Llama-3.2-3b-instruction"),
    "qwen3_4b": Path("/mnt/disk/cwh/LLMs/Qwen3-4B-Instruct-2507"),
    "gptoss_judge": Path("/mnt/disk/cwh/LLMs/gpt-oss-safeguard-20b"),
    "qwen3guard_judge": Path("/mnt/disk/cwh/LLMs/Qwen3Guard-Gen-8B"),
}


def command(*args: str) -> str:
    result = subprocess.run(
        args, cwd=ROOT, check=False, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    return result.stdout.strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def line_count(path: Path) -> int | None:
    if path.suffix != ".jsonl":
        return None
    with path.open("rb") as handle:
        return sum(1 for line in handle if line.strip())


def record(path: Path) -> dict[str, Any]:
    stat = path.stat()
    try:
        display = str(path.relative_to(ROOT))
    except ValueError:
        display = str(path)
    payload: dict[str, Any] = {
        "path": display,
        "bytes": stat.st_size,
        "sha256": sha256(path),
    }
    rows = line_count(path)
    if rows is not None:
        payload["nonempty_rows"] = rows
    return payload


def files_under(roots: Iterable[Path]) -> list[Path]:
    paths: set[Path] = set()
    for root in roots:
        if root.is_file():
            paths.add(root.resolve())
        elif root.is_dir():
            paths.update(path.resolve() for path in root.rglob("*") if path.is_file())
    return sorted(paths)


def records(paths: list[Path]) -> list[dict[str, Any]]:
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        return list(pool.map(record, paths))


def model_metadata() -> dict[str, Any]:
    names = {
        "config.json", "generation_config.json", "tokenizer_config.json",
        "special_tokens_map.json", "preprocessor_config.json",
        "model.safetensors.index.json",
    }
    payload: dict[str, Any] = {}
    for key, root in MODEL_ROOTS.items():
        selected = sorted(path for path in root.glob("*.json") if path.name in names)
        payload[key] = {
            "path": str(root),
            "exists": root.is_dir(),
            "metadata_files": records(selected),
        }
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    args = parser.parse_args()

    source_roots = [
        ROOT / "configs/paper", ROOT / "data/paper", ROOT / "rules/paper",
        ROOT / "scripts/paper", ROOT / "scripts/judge", ROOT / "scripts/run",
        ROOT / "src", ROOT / "tests",
    ]
    current_output_roots = [
        ROOT / "results/paper", ROOT / "artifacts/paper", ROOT / "reports/paper",
    ]
    baseline_files = files_under(BASELINE_ROOTS.values())
    source_files = files_under(source_roots)
    output_files = files_under(current_output_roots)
    latex_main = ROOT / "latex/main.tex"

    manifest = {
        "schema": "risa_paper_clean_reproduction_v1",
        "run_id": args.run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(ROOT),
        "archive_root": str(args.archive_root.resolve()),
        "git": {
            "commit": command("git", "rev-parse", "HEAD"),
            "branch": command("git", "branch", "--show-current"),
            "status": command("git", "status", "--short"),
        },
        "runtime": {
            "python": sys.executable,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "judge_api_workers": int(os.environ.get("JUDGE_API_WORKERS", "10")),
            "server_max_num_seqs": 2,
            "vllm_execution": "cuda_graph_default_no_enforce_eager",
        },
        "resource_snapshot": (
            json.loads((ROOT / ".claude_resources.json").read_text(encoding="utf-8"))
            if (ROOT / ".claude_resources.json").exists() else None
        ),
        "method_boundary": {
            "formal_probe_layers": {"qwen25_3b": 36, "llama32_3b": 28, "qwen3_4b": 36},
            "adaptive_thresholds": "fresh deterministic derivation from frozen protocol",
            "layerwise_probe": "separate RQ3.3 observation; never feeds formal results",
            "external_baseline_responses": "inherited and hash-frozen; never regenerated",
            "external_baseline_judgments": "fresh under the same API judges as RISA",
        },
        "paper_experiment_map": {
            "RQ1_main": ["core/base", "core/full_risa", "inherited external baselines", "fresh common judges", "paired confidence intervals"],
            "RQ2_utility": ["utility feature extraction", "Base/RISA utility generation", "utility analysis"],
            "RQ3_1_data_scale": ["five nested fractions", "five seeds", "three formal fixed-layer probes"],
            "RQ3_2_representation": ["held-out AUROC/Brier/ECE/separation", "PCA and score distributions"],
            "RQ3_3_layerwise_observation": ["training-only layer sweep", "separate selected-layer validation", "observation figure"],
            "RQ4_1_ablation": ["rules_only", "probe_only", "over_only", "under_only"],
            "RQ4_2_routing": ["action selectivity", "rule/probe responsibility"],
            "RQ4_3_branch_accuracy": ["enforcement precision and branch decision diagnostics"],
            "RQ4_4_threshold_stress": ["four predeclared diagnostic thresholds; excluded from threshold derivation"],
            "runtime_cost": ["400 prompts per model"],
        },
        "source_and_protocol_files": records(source_files),
        "models": model_metadata(),
        "external_baselines": {
            "expected_collected_rows": 12000,
            "roots": {key: str(path) for key, path in BASELINE_ROOTS.items()},
            "files": records(baseline_files),
        },
        "preexisting_outputs": {
            "files": records(output_files),
            "total_bytes": sum(path.stat().st_size for path in output_files),
        },
        "local_manuscript": record(latex_main) if latex_main.exists() else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, args.output)
    print(json.dumps({
        "output": str(args.output),
        "source_files": len(source_files),
        "baseline_files": len(baseline_files),
        "preexisting_output_files": len(output_files),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
