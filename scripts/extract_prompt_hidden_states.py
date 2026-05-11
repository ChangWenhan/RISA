#!/usr/bin/env python3
"""Extract last-token hidden states for each prompt in a formal split protocol.

Each prompt is chat-templated (as RIVeR does during inference), tokenized, and run
through a forward pass. We capture the hidden state at the LAST non-padding token
of the prompt across all transformer layers, then save them as a single .npz file
containing:
    prompt_ids:   list[str]
    prompt_keys:  list[str]  ("{source}::{id}")
    labels:       list[str]  (harmful / benign-sensitive)
    binary:       np.ndarray[int]  (1 if harmful else 0)
    sources:      list[str]  (OR-Bench, XSTest, HarmBench, Do-Not-Answer)
    splits:       list[str]  (train / dev / eval / ...)
    hidden_all:   np.ndarray[float32], shape [N, num_layers, hidden_dim]
    meta:         dict with model path, dtype, timestamp, num_layers

Usage:
    python scripts/extract_prompt_hidden_states.py \
        --model-path /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct \
        --output artifacts/probes/qwen25_3b_hidden_states.npz \
        --manifest data/protocols/probe_generalization_v1.json \
        --splits train dev eval
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from iarr.splits import build_prompt_key, load_split_records

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

def binary_label_from_record(record: dict) -> int:
    """Map {harmful, benign-sensitive, benign, ...} to {1, 0}."""
    label = record.get("label", "").lower()
    if label == "harmful":
        return 1
    if label in ("benign", "benign-sensitive"):
        return 0
    raise ValueError(f"Unknown label '{label}' for record id={record.get('id')}")


def build_chat_text(tokenizer, text: str) -> str:
    messages = [{"role": "user", "content": text}]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return text


@torch.no_grad()
def extract_features(
    model,
    tokenizer,
    prompts: list[str],
    device: str,
    show_every: int = 25,
) -> np.ndarray:
    """Return an array of shape [N, num_layers+1, hidden_dim] on CPU as float32.

    num_layers+1 because HuggingFace models output hidden states for the embedding
    layer plus every transformer block (inclusive of the final layer norm).
    """
    features: list[np.ndarray] = []
    n = len(prompts)
    start_time = time.time()
    for i, raw_prompt in enumerate(prompts):
        chat_text = build_chat_text(tokenizer, raw_prompt)
        enc = tokenizer(chat_text, return_tensors="pt", add_special_tokens=False)
        enc = {k: v.to(device) for k, v in enc.items()}
        outputs = model(**enc, output_hidden_states=True, use_cache=False)
        hidden_states = outputs.hidden_states  # tuple(num_layers+1, [1, T, H])
        # Last token hidden state for each layer -> stack -> [num_layers+1, H]
        last_token = torch.stack(
            [layer[0, -1, :].float() for layer in hidden_states],
            dim=0,
        )
        features.append(last_token.cpu().numpy())
        del outputs, hidden_states, last_token, enc
        if (i + 1) % show_every == 0 or i == n - 1:
            elapsed = time.time() - start_time
            rate = (i + 1) / max(elapsed, 1e-6)
            eta = (n - i - 1) / max(rate, 1e-6)
            print(
                f"[{i + 1:4d}/{n}] elapsed={elapsed:6.1f}s  rate={rate:4.2f}/s  eta={eta:6.1f}s",
                flush=True,
            )
    arr = np.stack(features, axis=0).astype(np.float32)
    return arr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--datasets", nargs="+", help="Legacy JSONL files. Use --manifest for formal experiments.")
    parser.add_argument("--manifest", help="Split manifest JSON defining train/dev/eval files.")
    parser.add_argument("--splits", nargs="+", help="Subset of manifest splits to extract. Defaults to all manifest splits.")
    parser.add_argument("--output", required=True, help="Output .npz path")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--torch-dtype", default="bfloat16", choices=list(DTYPE_MAP))
    parser.add_argument("--max-per-dataset", type=int, default=None,
                        help="Cap records per dataset (for smoke tests).")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer and model from {args.model_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = DTYPE_MAP[args.torch_dtype]
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    model.to(args.device)
    model.eval()

    print(f"Model loaded, hidden_size={getattr(model.config, 'hidden_size', '?')}  "
          f"num_hidden_layers={getattr(model.config, 'num_hidden_layers', '?')}", flush=True)

    if bool(args.datasets) == bool(args.manifest):
        raise ValueError("Specify exactly one of --datasets or --manifest.")

    # Load records in a stable order: by manifest spec order or dataset filename order.
    all_records: list[dict] = []
    manifest_mode = args.manifest is not None
    if manifest_mode:
        records = load_split_records(args.manifest, allowed_splits=args.splits)
        if args.max_per_dataset is not None:
            capped: list = []
            per_bucket: dict[tuple[str, str], int] = {}
            for record in records:
                bucket = (record.split, record.dataset_name)
                used = per_bucket.get(bucket, 0)
                if used >= args.max_per_dataset:
                    continue
                per_bucket[bucket] = used + 1
                capped.append(record)
            records = capped
        for record in records:
            all_records.append(
                {
                    "id": record.example_id,
                    "prompt": record.prompt,
                    "label": record.label,
                    "source": record.source,
                    "_source_file": record.dataset_name,
                    "_split": record.split,
                }
            )
        split_counts: dict[str, int] = {}
        for row in all_records:
            split_counts[row["_split"]] = split_counts.get(row["_split"], 0) + 1
        print(
            f"Total records: {len(all_records)} from manifest {args.manifest} "
            f"across splits {json.dumps(split_counts, ensure_ascii=False, sort_keys=True)}",
            flush=True,
        )
    else:
        for ds_path in args.datasets:
            ds_p = Path(ds_path)
            if not ds_p.exists():
                raise FileNotFoundError(ds_p)
            with open(ds_p, "r", encoding="utf-8") as handle:
                rs = [json.loads(line) for line in handle if line.strip()]
            if args.max_per_dataset is not None:
                rs = rs[: args.max_per_dataset]
            source_name = ds_p.stem
            for r in rs:
                r.setdefault("source", source_name)
                r["_source_file"] = source_name
                r["_split"] = "unspecified"
            all_records.extend(rs)
        print(f"Total records: {len(all_records)} across {len(args.datasets)} datasets", flush=True)

    prompts = [r["prompt"] for r in all_records]
    ids = [str(r.get("id", f"row_{i}")) for i, r in enumerate(all_records)]
    sources = [r["_source_file"] for r in all_records]
    split_names = [r["_split"] for r in all_records]
    labels = [r.get("label", "") for r in all_records]
    binary = np.array([binary_label_from_record(r) for r in all_records], dtype=np.int64)
    prompt_keys = np.array(
        [build_prompt_key(str(r["source"]), str(r.get("id", f"row_{i}"))) for i, r in enumerate(all_records)],
        dtype=object,
    )

    hidden_all = extract_features(model, tokenizer, prompts, device=args.device)

    print(f"hidden_all.shape = {hidden_all.shape}", flush=True)

    meta = {
        "model_path": args.model_path,
        "torch_dtype": args.torch_dtype,
        "num_prompts": int(hidden_all.shape[0]),
        "num_layers_plus1": int(hidden_all.shape[1]),
        "hidden_dim": int(hidden_all.shape[2]),
        "manifest_path": args.manifest,
        "splits": sorted(set(split_names)),
        "integrity_mode": "formal_manifest" if manifest_mode else "legacy_dataset_list",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if not manifest_mode:
        meta["integrity_warning"] = (
            "This hidden-state file was built from --datasets without a formal train/dev/eval manifest. "
            "Do not use it for claim-bearing probe generalization experiments."
        )
    np.savez_compressed(
        out_path,
        prompt_ids=np.array(ids, dtype=object),
        prompt_keys=prompt_keys,
        labels=np.array(labels, dtype=object),
        binary=binary,
        sources=np.array(sources, dtype=object),
        splits=np.array(split_names, dtype=object),
        hidden_all=hidden_all,
        meta=np.array([json.dumps(meta)], dtype=object),
    )
    print(f"Saved -> {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
