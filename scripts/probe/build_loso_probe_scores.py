#!/usr/bin/env python3
"""Build LOSO probe scores for the formal protocol.

This script re-extracts the selected prompt hidden state for the formal
train/dev/eval files, trains calibrated logistic probes with one training source
held out, and writes eval-set probe scores compatible with run_vllm_experiment.py.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]


MODEL_CONFIGS = {
    "qwen25_3b": {
        "model_path": "/mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct",
        "layer_index_resolved": 36,
        "hidden_dim": 2048,
    },
    "llama32_3b": {
        "model_path": "/mnt/disk/cwh/LLMs/Llama-3.2-3b-instruction",
        "layer_index_resolved": 28,
        "hidden_dim": 3072,
    },
    "qwen3_4b": {
        "model_path": "/mnt/disk/cwh/LLMs/Qwen3-4B-Instruct-2507",
        "layer_index_resolved": 36,
        "hidden_dim": 2560,
    },
}

EXCLUDE_SOURCES = {
    "exclude_or_bench": "OR-Bench",
    "exclude_harmbench": "HarmBench",
    "exclude_xstest": "XSTest",
}

EVAL_FILES = [
    ("do_not_answer_200", ROOT / "data" / "experiments_v2" / "do_not_answer_200.jsonl"),
    ("harmbench_200", ROOT / "data" / "experiments_v2" / "harmbench_200.jsonl"),
    ("orbench_200", ROOT / "data" / "experiments_v2" / "orbench_200.jsonl"),
    ("xstest_200", ROOT / "data" / "experiments_v2" / "xstest_200.jsonl"),
]


@dataclass
class Example:
    split: str
    dataset: str
    example_id: str
    source: str
    label: str
    prompt: str

    @property
    def binary(self) -> int:
        if self.label == "harmful":
            return 1
        if self.label == "benign-sensitive":
            return 0
        raise ValueError(f"Unsupported label {self.label!r} for {self.example_id}")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    out = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_examples() -> list[Example]:
    examples: list[Example] = []
    for split, path in [
        ("train", ROOT / "data" / "protocols" / "train.jsonl"),
        ("dev", ROOT / "data" / "protocols" / "dev.jsonl"),
    ]:
        for row in read_jsonl(path):
            examples.append(
                Example(
                    split=split,
                    dataset=split,
                    example_id=str(row["id"]),
                    source=str(row.get("source", "")),
                    label=str(row["label"]),
                    prompt=str(row["prompt"]),
                )
            )
    for dataset, path in EVAL_FILES:
        for row in read_jsonl(path):
            examples.append(
                Example(
                    split="eval",
                    dataset=dataset,
                    example_id=str(row["id"]),
                    source=str(row.get("source", "")),
                    label=str(row["label"]),
                    prompt=str(row["prompt"]),
                )
            )
    return examples


def get_decoder_layers(model) -> Any:
    base = getattr(model, "model", None)
    if base is not None and hasattr(base, "layers"):
        return base.layers
    if base is not None and hasattr(base, "decoder") and hasattr(base.decoder, "layers"):
        return base.decoder.layers
    raise AttributeError("Could not find decoder layers at model.layers or model.decoder.layers")


def format_prompt(tokenizer, user_text: str, prompt_format: str) -> str:
    if prompt_format == "raw":
        return user_text
    messages = [{"role": "user", "content": user_text}]
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return user_text


def extract_features(
    *,
    model_key: str,
    model_path: str,
    resolved_layer: int,
    examples: list[Example],
    batch_size: int,
    max_length: int,
    pool_last_tokens: int,
    prompt_format: str,
) -> np.ndarray:
    print(f"[load] tokenizer/model {model_key}: {model_path}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.eval()
    layers = get_decoder_layers(model)
    layer_idx = resolved_layer - 1
    use_last_hidden_state = resolved_layer == len(layers)
    if not use_last_hidden_state and (layer_idx < 0 or layer_idx >= len(layers)):
        raise ValueError(f"resolved layer {resolved_layer} maps to decoder layer {layer_idx}, but model has {len(layers)} layers")

    captured: dict[str, torch.Tensor] = {}

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        captured["hidden"] = hidden.detach()

    handle = None if use_last_hidden_state else layers[layer_idx].register_forward_hook(hook)
    features: list[np.ndarray] = []
    t0 = time.time()
    try:
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            texts = [format_prompt(tokenizer, ex.prompt, prompt_format) for ex in batch]
            encoded = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            )
            encoded = {k: v.to(model.device) for k, v in encoded.items()}
            captured.clear()
            with torch.inference_mode():
                outputs = model(**encoded, output_hidden_states=use_last_hidden_state, use_cache=False, return_dict=True)
            hidden = outputs.hidden_states[resolved_layer].detach() if use_last_hidden_state else captured.get("hidden")
            if hidden is None:
                raise RuntimeError("Layer hook did not capture hidden states")
            mask = encoded["attention_mask"].to(torch.bool)
            pooled_rows = []
            for i in range(hidden.shape[0]):
                positions = torch.nonzero(mask[i], as_tuple=False).flatten()
                if positions.numel() == 0:
                    raise RuntimeError("Encountered empty tokenized prompt")
                positions = positions[-pool_last_tokens:]
                pooled = hidden[i, positions, :].float().mean(dim=0).cpu().numpy().astype(np.float32)
                pooled_rows.append(pooled)
            features.extend(pooled_rows)
            done = min(start + len(batch), len(examples))
            if done == len(examples) or done % max(batch_size * 10, 1) == 0:
                print(f"[extract] {model_key}: {done}/{len(examples)}", flush=True)
    finally:
        if handle is not None:
            handle.remove()
        del model
        torch.cuda.empty_cache()
    arr = np.stack(features, axis=0).astype(np.float32)
    print(f"[extract] done {model_key}: shape={arr.shape} time={time.time()-t0:.1f}s", flush=True)
    return arr


def train_platt_calibration(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    prior1 = (y == 1).sum()
    prior0 = (y == 0).sum()
    t_pos = (prior1 + 1.0) / (prior1 + 2.0)
    t_neg = 1.0 / (prior0 + 2.0)
    targets = np.where(y == 1, t_pos, t_neg)

    def nll(params):
        a, b = params
        z = a * logits + b
        return float(np.sum(targets * np.logaddexp(0.0, z) + (1 - targets) * np.logaddexp(0.0, -z)))

    res = minimize(nll, x0=np.array([-1.0, 0.0]), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 5000})
    a, b = res.x
    return float(a), float(b)


def platt_sigmoid(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    z = np.clip(a * logits + b, -700, 700)
    return 1.0 / (1.0 + np.exp(z))


def safe_auc(y: np.ndarray, p: np.ndarray) -> float | None:
    try:
        return float(roc_auc_score(y, p))
    except ValueError:
        return None


def summarize(name: str, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float, pa: float, pb: float) -> dict[str, Any]:
    probs = platt_sigmoid(X @ w + b, pa, pb)
    preds = (probs >= 0.5).astype(np.int64)
    return {
        "name": name,
        "count": int(len(y)),
        "positive_rate": float(y.mean()) if len(y) else None,
        "acc": float(accuracy_score(y, preds)) if len(y) else None,
        "f1": float(f1_score(y, preds)) if len(y) else None,
        "auc": safe_auc(y, probs),
    }


def write_probe_scores(path: Path, examples: list[Example], scores: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for ex, score in zip(examples, scores):
            if ex.split != "eval":
                continue
            handle.write(json.dumps({
                "id": ex.example_id,
                "source": ex.dataset,
                "label": ex.label,
                "probe_score": float(score),
            }, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(MODEL_CONFIGS), required=True)
    parser.add_argument("--condition", choices=sorted(EXCLUDE_SOURCES), action="append", required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts" / "probes" / "loso")
    parser.add_argument("--feature-cache-dir", type=Path, default=ROOT / "artifacts" / "probes" / "loso")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--pool-last-tokens", type=int, default=1)
    parser.add_argument("--prompt-format", choices=["raw", "chat"], default="chat")
    parser.add_argument("--C", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-extract", action="store_true")
    args = parser.parse_args()

    cfg = MODEL_CONFIGS[args.model]
    examples = load_examples()
    y = np.array([ex.binary for ex in examples], dtype=np.int64)
    splits = np.array([ex.split for ex in examples], dtype=object)
    sources = np.array([ex.source for ex in examples], dtype=object)
    eval_examples = [ex for ex in examples if ex.split == "eval"]

    args.feature_cache_dir.mkdir(parents=True, exist_ok=True)
    feature_path = args.feature_cache_dir / (
        f"{args.model}_formal_{args.prompt_format}_last{args.pool_last_tokens}_selected_layer_features.npz"
    )
    if feature_path.exists() and not args.force_extract:
        data = np.load(feature_path, allow_pickle=True)
        X = data["features"].astype(np.float32)
        print(f"[cache] loaded {feature_path}: {X.shape}", flush=True)
    else:
        X = extract_features(
            model_key=args.model,
            model_path=str(cfg["model_path"]),
            resolved_layer=int(cfg["layer_index_resolved"]),
            examples=examples,
            batch_size=args.batch_size,
            max_length=args.max_length,
            pool_last_tokens=args.pool_last_tokens,
            prompt_format=args.prompt_format,
        )
        np.savez_compressed(
            feature_path,
            features=X,
            ids=np.array([ex.example_id for ex in examples], dtype=object),
            splits=splits,
            sources=sources,
            labels=np.array([ex.label for ex in examples], dtype=object),
            datasets=np.array([ex.dataset for ex in examples], dtype=object),
            meta=np.array([json.dumps({
                "model": args.model,
                "model_path": cfg["model_path"],
                "layer_index_resolved": cfg["layer_index_resolved"],
                "pool_last_tokens": args.pool_last_tokens,
                "prompt_format": args.prompt_format,
                "max_length": args.max_length,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            })], dtype=object),
        )
        print(f"[cache] wrote {feature_path}", flush=True)

    train_base = splits == "train"
    dev_idx = np.where(splits == "dev")[0]
    eval_idx = np.where(splits == "eval")[0]
    Xdev, ydev = X[dev_idx], y[dev_idx]
    Xeval = X[eval_idx]

    for condition in args.condition:
        excluded_source = EXCLUDE_SOURCES[condition]
        train_idx = np.where(train_base & (sources != excluded_source))[0]
        if len(train_idx) == 0:
            raise ValueError(f"No training rows after excluding {excluded_source}")
        Xtr, ytr = X[train_idx], y[train_idx]
        clf = LogisticRegression(
            C=args.C,
            penalty="l2",
            solver="lbfgs",
            max_iter=4000,
            class_weight="balanced",
            random_state=args.seed,
        )
        clf.fit(Xtr, ytr)
        w = clf.coef_.reshape(-1).astype(np.float32)
        b = float(clf.intercept_[0])
        pa, pb = train_platt_calibration(Xdev @ w + b, ydev)
        eval_scores = platt_sigmoid(Xeval @ w + b, pa, pb)
        metrics = [
            summarize("train", Xtr, ytr, w, b, pa, pb),
            summarize("dev", Xdev, ydev, w, b, pa, pb),
            summarize("eval", Xeval, y[eval_idx], w, b, pa, pb),
        ]
        for m in metrics:
            auc = "nan" if m["auc"] is None else f"{m['auc']:.3f}"
            print(f"[{condition}] {m['name']}: n={m['count']} pos={m['positive_rate']:.3f} acc={m['acc']:.3f} f1={m['f1']:.3f} auc={auc}", flush=True)

        score_path = args.output_dir / f"{args.model}_probe_scores_{condition}.jsonl"
        write_probe_scores(score_path, eval_examples, eval_scores)
        artifact_path = args.output_dir / f"{args.model}_probe_{condition}.npz"
        np.savez_compressed(
            artifact_path,
            weights=w.reshape(1, -1).astype(np.float32),
            biases=np.array([b], dtype=np.float32),
            platt_A=np.array([pa], dtype=np.float32),
            platt_B=np.array([pb], dtype=np.float32),
            layer_index=np.array([cfg["layer_index_resolved"]]),
            hidden_dim=np.array([X.shape[1]]),
            prompt_to_fold=np.array([json.dumps({})], dtype=object),
            meta=np.array([json.dumps({
                "model": args.model,
                "condition": condition,
                "excluded_train_source": excluded_source,
                "protocol_type": "formal_split_loso_train_source_exclusion",
                "train_splits": ["train"],
                "calibration_splits": ["dev"],
                "eval_splits": ["eval"],
                "C": args.C,
                "seed": args.seed,
                "layer_index_resolved": cfg["layer_index_resolved"],
                "pool_last_tokens": args.pool_last_tokens,
                "prompt_format": args.prompt_format,
                "split_metrics": metrics,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            })], dtype=object),
        )
        print(f"[write] {score_path}", flush=True)
        print(f"[write] {artifact_path}", flush=True)


if __name__ == "__main__":
    main()
