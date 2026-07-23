#!/usr/bin/env python3
"""Extract prompt hidden states for utility-preservation prompts.

This stores one hidden vector per prompt at the same layer used by a saved
RISA probe, so alternative probe algorithms can be compared on identical
utility features without regenerating model answers.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risa.probe_judge import ProbeArtifact  # noqa: E402


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def build_chat_text(tokenizer, text: str) -> str:
    messages = [{"role": "user", "content": text}]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--probe", type=Path, required=True, help="Probe artifact used only to read layer_index.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    rows = list(iter_jsonl(args.dataset))
    if args.limit is not None:
        rows = rows[: args.limit]
    probe = ProbeArtifact.load(args.probe)
    if not Path(args.model_path).is_dir():
        raise FileNotFoundError(args.model_path)
    if args.preflight_only:
        print(json.dumps({"status": "ok", "n": len(rows), "layer": probe.layer_index, "hidden_dim": probe.hidden_dim}, indent=2))
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype_map[args.torch_dtype],
        trust_remote_code=True,
    )
    model.to(args.device)
    model.eval()

    hidden_parts = []
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            texts = [build_chat_text(tokenizer, row["prompt"]) for row in batch]
            enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
            enc = {key: value.to(args.device) for key, value in enc.items()}
            outputs = model(**enc, output_hidden_states=True, use_cache=False)
            last_indices = enc["attention_mask"].sum(dim=1) - 1
            batch_indices = torch.arange(len(batch), device=args.device)
            hidden = outputs.hidden_states[probe.layer_index][batch_indices, last_indices, :].float().cpu().numpy()
            hidden_parts.append(hidden.astype(np.float32))
            del outputs, enc
            done = min(start + len(batch), len(rows))
            if done % 200 == 0 or done == len(rows):
                print(f"[{done}/{len(rows)}] elapsed={time.time() - t0:.1f}s", flush=True)

    hidden = np.concatenate(hidden_parts, axis=0) if hidden_parts else np.zeros((0, probe.hidden_dim), dtype=np.float32)
    meta = {
        "dataset": str(args.dataset),
        "model_path": args.model_path,
        "probe_path": str(args.probe),
        "layer_index": int(probe.layer_index),
        "hidden_dim": int(hidden.shape[1]) if hidden.ndim == 2 and hidden.shape[0] else int(probe.hidden_dim),
        "num_prompts": int(len(rows)),
        "torch_dtype": args.torch_dtype,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        prompt_ids=np.array([str(row.get("id", f"row_{i}")) for i, row in enumerate(rows)], dtype=object),
        tasks=np.array([str(row.get("task") or row.get("source") or args.dataset.stem) for row in rows], dtype=object),
        answers=np.array([str(row.get("answer", "")) for row in rows], dtype=object),
        hidden=hidden,
        meta=np.array([json.dumps(meta)], dtype=object),
    )
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
