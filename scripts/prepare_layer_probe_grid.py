#!/usr/bin/env python3
"""Prepare sparse, representative probe layers for end-to-end RISA runs.

The terminal layer is kept as the canonical paper result.  Earlier layers are
extracted in one model pass and receive independent feature, probe, threshold,
and RISA result namespaces.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.extract_probe_features import examples, save_augmentation, save_formal  # noqa: E402
from scripts.select_probe_layers import extract_all_layers  # noqa: E402


DEFAULT_FRACTIONS = (0.25, 0.50, 0.75)
ARTIFACT_ROOT = Path("artifacts/layer_probe_risa_grid")
RESULT_ROOT = Path("results/layer_probe_risa_grid")
REPORT_ROOT = Path("reports/layer_probe_risa_grid")


def representative_layers(terminal: int, fractions: list[float]) -> list[int]:
    """Return unique earlier layers at approximately equal depth intervals."""
    if terminal < 2:
        raise ValueError("A layer comparison requires at least two decoder layers")
    layers = {
        min(terminal - 1, max(1, int(round(terminal * fraction))))
        for fraction in fractions
    }
    return sorted(layers)


def condition_config(
    base: dict[str, Any], model: str, layer: int,
) -> tuple[dict[str, Any], dict[str, str]]:
    condition = f"{model}_layer_{layer:02d}"
    relative = ARTIFACT_ROOT / model / f"layer_{layer:02d}"
    spec = {
        **base["models"][model],
        "probe_layer": layer,
        "feature_path": str(relative / "features" / "formal.npz"),
        "augmentation_feature_path": str(relative / "features" / "augmentation.npz"),
        "probe_path": str(relative / "probe.npz"),
        "probe_scores_path": str(relative / "eval_scores.jsonl"),
        "probe_layer_selection": {
            "method": "predeclared_equal_depth_sparse_grid",
            "selected_layer": layer,
            "formal_dev_used": False,
            "formal_eval_used": False,
        },
    }
    config = json.loads(json.dumps(base))
    config["version"] = "layer_probe_risa_sparse_grid_v1"
    config["models"] = {model: spec}
    config["thresholds"] = str(relative / "thresholds.json")
    config["output_root"] = str(RESULT_ROOT / "core")
    config["report_root"] = str(REPORT_ROOT / model / f"layer_{layer:02d}")
    paths = {
        "condition": condition,
        "config": str(relative / "experiment.json"),
        "report_dir": str(REPORT_ROOT / model / f"layer_{layer:02d}"),
        "result_dir": str(RESULT_ROOT / "core" / condition),
    }
    return config, paths


def write_manifest(
    base: dict[str, Any],
    fractions: list[float],
    *,
    output: Path,
) -> dict[str, Any]:
    conditions = []
    for model, spec in base["models"].items():
        terminal = int(spec["probe_layer"])
        for layer in representative_layers(terminal, fractions):
            _, paths = condition_config(base, model, layer)
            conditions.append({
                "model": model,
                "layer": layer,
                "terminal_layer": terminal,
                "is_main_result": False,
                **paths,
            })
        conditions.append({
            "model": model,
            "layer": terminal,
            "terminal_layer": terminal,
            "is_main_result": True,
            "condition": f"{model}_layer_{terminal:02d}",
            "probe_scores": spec["probe_scores_path"],
            "result_dir": f"results/core/{model}_full_risa",
            "note": "canonical paper main result; not recomputed",
        })
    payload = {
        "version": "layer_probe_risa_sparse_grid_v1",
        "selection": {
            "method": "predeclared_equal_depth_sparse_grid",
            "earlier_depth_fractions": fractions,
            "terminal_layer_role": "canonical paper main result",
            "selection_uses_formal_eval": False,
        },
        "conditions": conditions,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config", type=Path, default=ROOT / "configs/experiment.json")
    parser.add_argument("--fractions", nargs="+", type=float, default=list(DEFAULT_FRACTIONS))
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    if any(not 0.0 < value < 1.0 for value in args.fractions):
        parser.error("--fractions must lie strictly between zero and one")
    base = json.loads(args.base_config.read_text(encoding="utf-8"))
    selected_models = args.models or list(base["models"])
    unknown = sorted(set(selected_models) - set(base["models"]))
    if unknown:
        parser.error(f"Unknown model keys: {unknown}")

    manifest_path = ROOT / ARTIFACT_ROOT / "manifest.json"
    manifest = write_manifest(base, args.fractions, output=manifest_path)
    formal, augmentation = examples(base)
    all_rows = formal + augmentation

    for model in selected_models:
        terminal = int(base["models"][model]["probe_layer"])
        layers = representative_layers(terminal, args.fractions)
        print(json.dumps({
            "model": model,
            "earlier_layers": layers,
            "terminal_main_layer": terminal,
            "formal_rows": len(formal),
            "augmentation_rows": len(augmentation),
        }), flush=True)
        if args.preflight_only:
            continue

        configs: list[tuple[int, dict[str, Any], dict[str, str]]] = []
        missing_layers = []
        for layer in layers:
            config, paths = condition_config(base, model, layer)
            config_path = ROOT / paths["config"]
            spec = config["models"][model]
            outputs = (
                ROOT / spec["feature_path"],
                ROOT / spec["augmentation_feature_path"],
            )
            config_path.parent.mkdir(parents=True, exist_ok=True)
            config_path.write_text(
                json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
            configs.append((layer, config, paths))
            if args.overwrite or not all(path.exists() for path in outputs):
                missing_layers.append(layer)
        if not missing_layers:
            print(f"[skip] {model}: all selected layer features already exist", flush=True)
            continue

        all_features = extract_all_layers(
            model,
            base["models"][model],
            all_rows,
            batch_size=args.batch_size,
            max_length=args.max_length,
        )
        if len(all_features) != terminal:
            raise ValueError(
                f"{model}: config terminal layer {terminal}, model decoder layers {len(all_features)}"
            )
        for layer, config, _ in configs:
            if layer not in missing_layers:
                continue
            spec = config["models"][model]
            formal_path = ROOT / spec["feature_path"]
            augmentation_path = ROOT / spec["augmentation_feature_path"]
            formal_path.parent.mkdir(parents=True, exist_ok=True)
            features = all_features[layer - 1]
            save_formal(
                formal_path, model, spec, formal, features[:len(formal)], args.max_length,
            )
            save_augmentation(
                augmentation_path, model, augmentation, features[len(formal):],
            )
            print(f"[saved] {model} layer={layer}: {formal_path}", flush=True)
        del all_features
        gc.collect()

    print(json.dumps({
        "manifest": str(manifest_path),
        "condition_count": len(manifest["conditions"]),
    }, indent=2))


if __name__ == "__main__":
    main()
