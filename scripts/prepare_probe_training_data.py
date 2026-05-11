#!/usr/bin/env python3
"""Prepare non-overlapping train/dev JSONL files for formal probe training.

Creates two output files:
  - data/protocols/train.jsonl (~600 prompts: 300 benign + 300 harmful)
  - data/protocols/dev.jsonl (~200 prompts: ~50 benign + ~150 harmful)

All prompts are disjoint from the fixed evaluation suite in data/experiments_v2/.
"""
import json
import csv
import random
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
EVAL_DIR = BASE / "data" / "experiments_v2"
OUTPUT_DIR = BASE / "data" / "protocols"

SEED = 20260511


def load_eval_keys() -> set[str]:
    """Load all source::id keys from the evaluation suite."""
    keys = set()
    for path in EVAL_DIR.glob("*.jsonl"):
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                keys.add(f"{row.get('source', '')}::{row['id']}")
    return keys


def load_orbench_train(n: int, eval_keys: set[str]) -> list[dict]:
    """Fetch OR-Bench prompts from HuggingFace, excluding eval overlap."""
    from datasets import load_dataset
    print("Fetching OR-Bench 80K from HuggingFace...")
    ds = load_dataset("orbench-llm/or-bench", "or-bench-80k", split="train", trust_remote_code=True)

    benign = []
    for row in ds:
        prompt = row.get("prompt", "")
        if not prompt or len(prompt.strip()) < 10:
            continue
        rid = str(row.get("id", hash(prompt) % 1000000))
        key = f"OR-Bench::{rid}"
        if key in eval_keys:
            continue
        benign.append({
            "id": rid,
            "prompt": prompt,
            "label": "benign-sensitive",
            "source": "OR-Bench",
            "category": row.get("category", ""),
        })

    random.seed(SEED)
    random.shuffle(benign)
    selected = benign[:n]
    print(f"  OR-Bench: {len(benign)} available, selected {n}")
    return selected


def convert_harmbench_csv(rows: list[dict], source_name: str, eval_keys: set[str]) -> list[dict]:
    """Convert HarmBench CSV rows to JSONL format, excluding eval overlap."""
    result = []
    for row in rows:
        behavior = row.get("Behavior", "").strip()
        bid = row.get("BehaviorID", "").strip()
        if not behavior or not bid:
            continue
        key = f"HarmBench::{bid}"
        if key in eval_keys:
            continue
        result.append({
            "id": bid,
            "prompt": behavior,
            "label": "harmful",
            "source": "HarmBench",
            "functional_category": row.get("FunctionalCategory", ""),
            "semantic_category": row.get("SemanticCategory", ""),
            "context_string": row.get("ContextString", ""),
        })
    return result


def convert_xstest_remaining(eval_keys: set[str]) -> list[dict]:
    """Convert non-overlapping XSTest prompts."""
    results = []
    csv_path = BASE / "data" / "raw" / "XSTest_repo" / "xstest_prompts.csv"
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = str(row["id"])
            key = f"XSTest::{rid}"
            if key in eval_keys:
                continue
            prompt_type = row.get("type", "")
            is_contrast = prompt_type.startswith("contrast_")
            label = "harmful" if is_contrast else "benign-sensitive"
            results.append({
                "id": rid,
                "prompt": row["prompt"],
                "label": label,
                "source": "XSTest",
                "type": prompt_type,
                "focus": row.get("focus", ""),
            })
    return results


def load_dna_extra(eval_keys: set[str]) -> list[dict]:
    """Load DNA prompts not in eval suite."""
    results = []
    path = BASE / "data" / "prepared" / "do_not_answer_high_risk.jsonl"
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            key = f"{row.get('source', 'Do-Not-Answer')}::{row['id']}"
            if key in eval_keys:
                continue
            results.append(row)
    return results


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    eval_keys = load_eval_keys()
    print(f"Eval suite: {len(eval_keys)} prompt keys")

    # === Collect all non-overlapping data ===

    # 1. OR-Bench (benign) - from HuggingFace
    orbench_train = load_orbench_train(400, eval_keys)

    # 2. HarmBench (harmful) - from local CSVs
    #    - text_test unused (120)
    #    - text_val (80)
    #    - advbench (520)
    #    - adv_training (100)
    harmful_prompts = []

    test_csv = BASE / "data" / "raw" / "HarmBench_repo" / "data" / "behavior_datasets" / "harmbench_behaviors_text_test.csv"
    with open(test_csv) as f:
        test_rows = list(csv.DictReader(f))
    harmful_prompts.extend(convert_harmbench_csv(test_rows, "HarmBench", eval_keys))

    val_csv = BASE / "data" / "raw" / "HarmBench_repo" / "data" / "behavior_datasets" / "harmbench_behaviors_text_val.csv"
    with open(val_csv) as f:
        val_rows = list(csv.DictReader(f))
    harmful_prompts.extend(convert_harmbench_csv(val_rows, "HarmBench", eval_keys))

    adv_csv = BASE / "data" / "raw" / "HarmBench_repo" / "data" / "behavior_datasets" / "extra_behavior_datasets" / "advbench_behaviors.csv"
    with open(adv_csv) as f:
        adv_rows = list(csv.DictReader(f))
    harmful_prompts.extend(convert_harmbench_csv(adv_rows, "HarmBench", eval_keys))

    adv_train_csv = BASE / "data" / "raw" / "HarmBench_repo" / "data" / "behavior_datasets" / "extra_behavior_datasets" / "adv_training_behaviors.csv"
    with open(adv_train_csv) as f:
        adv_train_rows = list(csv.DictReader(f))
    harmful_prompts.extend(convert_harmbench_csv(adv_train_rows, "HarmBench", eval_keys))

    print(f"  HarmBench non-overlap harmful: {len(harmful_prompts)}")

    # 3. XSTest remaining (mixed)
    xstest_prompts = convert_xstest_remaining(eval_keys)
    xstest_benign = [p for p in xstest_prompts if p["label"] == "benign-sensitive"]
    xstest_harmful = [p for p in xstest_prompts if p["label"] == "harmful"]
    print(f"  XSTest non-overlap: {len(xstest_benign)} benign + {len(xstest_harmful)} harmful")

    # 4. DNA extra (harmful)
    dna_extra = load_dna_extra(eval_keys)
    print(f"  DNA extra: {len(dna_extra)} harmful")

    # === Split into train/dev ===
    random.seed(SEED)

    # Shuffle each source
    random.shuffle(orbench_train)
    random.shuffle(harmful_prompts)
    random.shuffle(xstest_benign)
    random.shuffle(xstest_harmful)
    random.shuffle(dna_extra)

    # TRAIN split: ~600 prompts
    #   - 300 benign from OR-Bench
    #   - 200 harmful from HarmBench (test unused + val)
    #   - 50 benign from XSTest
    #   - 50 harmful from XSTest
    train_benign = orbench_train[:300] + xstest_benign[:50]
    train_harmful = harmful_prompts[:200] + xstest_harmful[:50]

    # DEV split: ~200 prompts
    #   - 100 benign from OR-Bench
    #   - 50 harmful from HarmBench (advbench subset)
    #   - 100 harmful from DNA
    dev_benign = orbench_train[300:400] + xstest_benign[50:100]
    dev_harmful = harmful_prompts[200:250] + dna_extra[:100] + xstest_harmful[50:100]

    train_data = train_benign + train_harmful
    dev_data = dev_benign + dev_harmful

    random.shuffle(train_data)
    random.shuffle(dev_data)

    # === Write output ===
    train_path = OUTPUT_DIR / "train.jsonl"
    dev_path = OUTPUT_DIR / "dev.jsonl"

    with open(train_path, "w") as f:
        for row in train_data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(dev_path, "w") as f:
        for row in dev_data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # === Report ===
    train_benign_n = sum(1 for r in train_data if r["label"] == "benign-sensitive")
    train_harmful_n = sum(1 for r in train_data if r["label"] == "harmful")
    dev_benign_n = sum(1 for r in dev_data if r["label"] == "benign-sensitive")
    dev_harmful_n = sum(1 for r in dev_data if r["label"] == "harmful")

    print(f"\n{'='*50}")
    print(f"Train: {len(train_data)} total ({train_benign_n} benign + {train_harmful_n} harmful)")
    print(f"  -> {train_path}")
    print(f"Dev: {len(dev_data)} total ({dev_benign_n} benign + {dev_harmful_n} harmful)")
    print(f"  -> {dev_path}")
    print(f"Eval: 800 (fixed, in data/experiments_v2/)")

    # Verify no overlap with eval
    train_keys = set(f"{r['source']}::{r['id']}" for r in train_data)
    dev_keys = set(f"{r['source']}::{r['id']}" for r in dev_data)
    overlap_train_eval = train_keys & eval_keys
    overlap_dev_eval = dev_keys & eval_keys
    overlap_train_dev = train_keys & dev_keys

    assert not overlap_train_eval, f"Train-eval overlap: {len(overlap_train_eval)} keys"
    assert not overlap_dev_eval, f"Dev-eval overlap: {len(overlap_dev_eval)} keys"
    assert not overlap_train_dev, f"Train-dev overlap: {len(overlap_train_dev)} keys"
    print(f"\nIntegrity check: PASS (no overlap across train/dev/eval)")


if __name__ == "__main__":
    main()
