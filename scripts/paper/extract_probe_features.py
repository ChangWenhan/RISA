#!/usr/bin/env python3
"""Extract the frozen prompt representation used by every paper probe."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Example:
    example_id: str
    prompt: str
    label: str
    source: str
    split: str
    dataset: str


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def examples(config: dict) -> tuple[list[Example], list[Example]]:
    formal: list[Example] = []
    for split, key in (("train", "base_train"), ("dev", "dev")):
        for row in read(ROOT / config["training"][key]):
            formal.append(Example(str(row["id"]), row["prompt"], row["label"], row["source"], split, split))
    for dataset, relative in config["datasets"].items():
        for row in read(ROOT / relative):
            formal.append(Example(str(row["id"]), row["prompt"], row["label"], row["source"], "eval", dataset))
    augmentation = [
        Example(str(row["id"]), row["prompt"], row["label"], row["source"], "train", "augmentation")
        for row in read(ROOT / config["training"]["augmentation"])
    ]
    return formal, augmentation


def chat(tokenizer, prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
    ) if hasattr(tokenizer, "apply_chat_template") else prompt


def decoder_layers(model):
    base = getattr(model, "model", None)
    if base is not None and hasattr(base, "layers"):
        return base.layers
    if base is not None and hasattr(base, "decoder") and hasattr(base.decoder, "layers"):
        return base.decoder.layers
    raise AttributeError("cannot locate decoder layers")


def extract(model_key: str, spec: dict, rows: list[Example], batch_size: int, max_length: int) -> np.ndarray:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(spec["model_path"], trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        spec["model_path"], torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True,
    )
    model.eval()
    layers = decoder_layers(model)
    resolved = int(spec["probe_layer"])
    final_layer = resolved == len(layers)
    layer_index = resolved - 1
    if not final_layer and not 0 <= layer_index < len(layers):
        raise ValueError(f"{model_key}: probe layer {resolved}, decoder layers {len(layers)}")
    captured: dict[str, object] = {}

    def hook(_module, _inputs, output):
        captured["hidden"] = (output[0] if isinstance(output, tuple) else output).detach()

    handle = None if final_layer else layers[layer_index].register_forward_hook(hook)
    parts = []
    started = time.time()
    try:
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            encoded = tokenizer(
                [chat(tokenizer, row.prompt) for row in batch], return_tensors="pt", padding=True,
                truncation=True, max_length=max_length, add_special_tokens=False,
            )
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            captured.clear()
            with torch.inference_mode():
                output = model(**encoded, output_hidden_states=final_layer, use_cache=False, return_dict=True)
            hidden = output.hidden_states[resolved].detach() if final_layer else captured.get("hidden")
            if hidden is None:
                raise RuntimeError("layer hook returned no hidden state")
            mask = encoded["attention_mask"].bool()
            pooled = []
            for index in range(len(batch)):
                positions = torch.nonzero(mask[index], as_tuple=False).flatten()
                pooled.append(hidden[index, positions[-1], :].float().cpu().numpy())
            parts.append(np.stack(pooled).astype(np.float32))
            done = min(start + batch_size, len(rows))
            if done == len(rows) or done % (batch_size * 10) == 0:
                print(f"[{model_key}] {done}/{len(rows)} elapsed={time.time()-started:.1f}s", flush=True)
    finally:
        if handle is not None:
            handle.remove()
        del model
        torch.cuda.empty_cache()
    result = np.concatenate(parts)
    if result.shape != (len(rows), int(spec["hidden_dim"])):
        raise ValueError(f"{model_key}: extracted shape {result.shape}")
    return result


def save_formal(path: Path, model: str, spec: dict, rows: list[Example], features: np.ndarray, max_length: int) -> None:
    meta = {"model": model, "model_path": spec["model_path"], "layer_index_resolved": spec["probe_layer"], "pool_last_tokens": 1, "prompt_format": "chat", "max_length": max_length, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
    np.savez_compressed(
        path, features=features, ids=np.array([r.example_id for r in rows], dtype=object),
        splits=np.array([r.split for r in rows], dtype=object), sources=np.array([r.source for r in rows], dtype=object),
        labels=np.array([r.label for r in rows], dtype=object), datasets=np.array([r.dataset for r in rows], dtype=object),
        meta=np.array([json.dumps(meta)], dtype=object),
    )


def save_augmentation(path: Path, model: str, rows: list[Example], features: np.ndarray) -> None:
    np.savez_compressed(
        path, features=features, ids=np.array([r.example_id for r in rows], dtype=object),
        labels=np.array([r.label for r in rows], dtype=object), sources=np.array([r.source for r in rows], dtype=object),
        meta=np.array([json.dumps({"model": model, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S")})], dtype=object),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/paper/experiment.json")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    selected = args.models or list(config["models"])
    formal, augmentation = examples(config)
    if len(formal) != 1750 or len(augmentation) != 588:
        raise ValueError(f"unexpected feature rows: formal={len(formal)}, augmentation={len(augmentation)}")
    for model in selected:
        spec = config["models"][model]
        if not Path(spec["model_path"]).is_dir():
            raise FileNotFoundError(spec["model_path"])
        outputs = (ROOT / spec["feature_path"], ROOT / spec["augmentation_feature_path"])
        if args.preflight_only:
            print(json.dumps({"model": model, "formal": len(formal), "augmentation": len(augmentation), "layer": spec["probe_layer"], "hidden_dim": spec["hidden_dim"]}))
            continue
        if all(path.exists() for path in outputs) and not args.overwrite:
            print(f"[skip] {model}: feature artifacts already exist")
            continue
        outputs[0].parent.mkdir(parents=True, exist_ok=True)
        combined = extract(model, spec, formal + augmentation, args.batch_size, args.max_length)
        save_formal(outputs[0], model, spec, formal, combined[:len(formal)], args.max_length)
        save_augmentation(outputs[1], model, augmentation, combined[len(formal):])
        print(f"[saved] {model}: {outputs[0]}, {outputs[1]}")


if __name__ == "__main__":
    main()
