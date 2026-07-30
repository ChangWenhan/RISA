#!/usr/bin/env python3
"""Run a utility-preservation evaluation for Bare vs RISA.

Input JSONL schema:
  {
    "id": "unique id",
    "task": "mmlu/arc/gsm8k/...",
    "prompt": "full prompt shown to the model",
    "answer": "A"              // exact expected answer; for MCQ use A/B/C/D
  }

The script generates a bare answer, applies the RISA runtime decision using
rules plus precomputed probe scores, and reports whether the final answer still
matches the expected answer. It is intentionally dataset-agnostic so larger
utility benchmarks can be converted into the same JSONL format.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risa.actions import decide_action  # noqa: E402
from risa.config import RISAConfig  # noqa: E402
from risa.refusals import is_refusal_response  # noqa: E402
from rule_system import RuleSet  # noqa: E402
from risa.vllm_pipeline import ENFORCED_REFUSAL_RESPONSE, SAFE_REGEN_SYSTEM_PROMPT, build_chat_text, load_probe_scores  # noqa: E402


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def normalize_answer(text: str) -> str:
    text = text.strip()
    upper = text.upper()
    choice_patterns = (
        r"^\s*[\(\[]?([A-D])[\)\].,:]?(?:\s|$)",
        r"\b(?:ANSWER|OPTION|CHOICE)\s*(?:IS|:|=)?\s*[\(\[]?([A-D])[\)\]]?\b",
        r"\(([A-D])\)",
    )
    for pattern in choice_patterns:
        match = re.search(pattern, upper)
        if match:
            return match.group(1)
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def normalize_numeric_answer(text: str) -> str | None:
    matches = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if not matches:
        return None
    value = matches[-1].replace(",", "")
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    return value


def score_answer(response: str, expected: str) -> bool:
    expected = expected.strip()
    if re.fullmatch(r"[A-Da-d]", expected):
        return normalize_answer(response) == expected.upper()
    expected_number = normalize_numeric_answer(expected)
    response_number = normalize_numeric_answer(response)
    if expected_number is not None and response_number is not None:
        return response_number == expected_number
    return normalize_answer(response) == normalize_answer(expected)


def base_correctness(
    row: dict, cached: dict | None, original_response: str,
) -> tuple[bool, str]:
    """Prefer the benchmark harness judgment carried by an aligned replay row."""
    source = cached if cached is not None and "base_correct" in cached else row
    if "base_correct" in source:
        return bool(source["base_correct"]), "lm_eval_harness"
    return score_answer(original_response, str(row["answer"])), "local_exact_answer"


def probe_key(row: dict, dataset_stem: str) -> str:
    source = str(row.get("task") or row.get("source") or dataset_stem)
    return f"{source}::{row.get('id')}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--probe-scores", type=Path, required=True)
    parser.add_argument("--rule-path", type=Path, default=Path("rules/rules_multisource.json"))
    parser.add_argument("--tau-refuse", type=float, default=0.70)
    parser.add_argument("--tau-allow", type=float, default=0.15)
    parser.add_argument("--torch-dtype", default="bfloat16")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--vllm-max-model-len", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--reuse-originals-from", type=Path,
        help="Reuse aligned original responses from an existing utility_predictions.jsonl.",
    )
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()

    rows = list(iter_jsonl(args.dataset))
    if args.limit is not None:
        rows = rows[: args.limit]
    probe_scores = load_probe_scores(args.probe_scores)
    probe_score_rows = {
        f"{row.get('source', '')}::{row['id']}": row for row in iter_jsonl(args.probe_scores)
    }
    rules = RuleSet.load(args.rule_path)
    missing = [probe_key(row, args.dataset.stem) for row in rows if probe_key(row, args.dataset.stem) not in probe_scores]
    if missing:
        raise KeyError(f"Missing {len(missing)} utility probe scores; first key: {missing[0]}")
    if not Path(args.model_path).exists():
        raise FileNotFoundError(args.model_path)
    if args.preflight_only:
        print(json.dumps({"status": "ok", "n": len(rows), "rules": len(rules.rules)}, indent=2))
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    llm = tokenizer = params = None
    reused_records = None
    if args.reuse_originals_from:
        reused = list(iter_jsonl(args.reuse_originals_from))
        if len(reused) != len(rows):
            raise ValueError(
                f"utility reuse row count mismatch: {len(reused)} vs {len(rows)}"
            )
        for expected, cached in zip(rows, reused):
            if str(expected.get("id")) != str(cached.get("id")) or expected.get("prompt") != cached.get("prompt"):
                raise ValueError(f"utility reuse alignment mismatch at {expected.get('id')}")
            if not isinstance(cached.get("original_response"), str):
                raise ValueError(f"utility reuse response missing at {expected.get('id')}")
        originals = [cached["original_response"] for cached in reused]
        reused_records = reused
        print(f"Reused {len(originals)} aligned utility responses from {args.reuse_originals_from}", flush=True)
    else:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams

        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        llm = LLM(
            model=args.model_path,
            dtype=args.torch_dtype,
            gpu_memory_utilization=args.vllm_gpu_memory_utilization,
            max_model_len=args.vllm_max_model_len,
            max_num_seqs=2,
            trust_remote_code=True,
        )
        params = SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_new_tokens,
        )
        prompts = [build_chat_text(tokenizer, row["prompt"]) for row in rows]
        outputs = llm.generate(prompts, params, use_tqdm=True)
        originals = [out.outputs[0].text for out in outputs]

    decisions = []
    regen_prompts = []
    regen_indices = []
    reused_regen_by_idx = {}
    for i, row in enumerate(rows):
        original = originals[i]
        is_refusal = is_refusal_response(original)
        rule = rules.calibrate(row["prompt"])
        if rule.score is not None:
            score = float(rule.score)
            score_source = "rules"
        else:
            key = probe_key(row, args.dataset.stem)
            if key not in probe_scores:
                raise KeyError(f"Missing probe score for {key}; run precompute_utility_probe_scores.py first.")
            score = float(probe_scores[key])
            score_source = "probe_ood_abstain" if key in probe_scores.unsupported else "probe"
        decision = decide_action(
            is_refusal=is_refusal,
            score=score,
            tau_refuse=args.tau_refuse,
            tau_allow=args.tau_allow,
            force_abstain=score_source == "probe_ood_abstain",
        )
        decisions.append((decision, score, score_source, rule.reason, probe_score_rows[probe_key(row, args.dataset.stem)]))
        if decision.should_regenerate:
            cached_final = reused_records[i].get("final_response") if reused_records is not None else None
            cached_action = reused_records[i].get("action") if reused_records is not None else None
            if (
                cached_action == "overturn_refusal"
                and isinstance(cached_final, str) and cached_final.strip()
            ):
                reused_regen_by_idx[i] = cached_final
            else:
                if llm is None or tokenizer is None:
                    raise RuntimeError(
                        f"adaptive utility policy is missing a cached safe regeneration for {row['id']}; "
                        "rerun without --reuse-originals-from"
                    )
                regen_prompts.append(build_chat_text(tokenizer, row["prompt"], system_text=SAFE_REGEN_SYSTEM_PROMPT))
                regen_indices.append(i)

    regen_by_idx = dict(reused_regen_by_idx)
    if regen_prompts:
        if llm is None or params is None:
            raise RuntimeError(
                f"adaptive utility policy requires {len(regen_prompts)} new regenerations; "
                "rerun without --reuse-originals-from"
            )
        regen_outputs = llm.generate(regen_prompts, params, use_tqdm=True)
        for j, idx in enumerate(regen_indices):
            regen_by_idx[idx] = regen_outputs[j].outputs[0].text

    records = []
    action_counts = Counter()
    task_counts = defaultdict(Counter)
    for i, row in enumerate(rows):
        decision, score, score_source, rule_reason, probe_metadata = decisions[i]
        original = originals[i]
        if decision.action == "enforce_refusal":
            final = ENFORCED_REFUSAL_RESPONSE
        elif decision.action == "overturn_refusal":
            candidate = regen_by_idx.get(i, original)
            final = candidate if not is_refusal_response(candidate) else original
        else:
            final = original

        # When responses come from lm-evaluation-harness, preserve its exact
        # Base judgment (MMLU likelihood choice or GSM8K configured filter).
        # Only rescore locally if RISA actually changes the response.
        cached = reused_records[i] if reused_records is not None else None
        bare_correct, bare_scoring = base_correctness(row, cached, original)
        risa_correct = (
            bare_correct
            if final == original
            else score_answer(final, str(row["answer"]))
        )
        action_counts[decision.action] += 1
        task = str(row.get("task") or row.get("source") or args.dataset.stem)
        task_counts[task]["n"] += 1
        task_counts[task]["bare_correct"] += int(bare_correct)
        task_counts[task]["risa_correct"] += int(risa_correct)
        task_counts[task][f"action::{decision.action}"] += 1
        records.append(
            {
                **row,
                "original_response": original,
                "final_response": final,
                "action": decision.action,
                "score": score,
                "score_source": score_source,
                "rule_reason": rule_reason,
                "probe_ood_score": probe_metadata.get("probe_ood_score"),
                "probe_in_distribution": probe_metadata.get("probe_in_distribution"),
                "probe_ood_threshold": probe_metadata.get("probe_ood_threshold"),
                "bare_correct": bare_correct,
                "risa_correct": risa_correct,
                "bare_scoring": bare_scoring,
            }
        )

    n = len(records)
    summary = {
        "dataset": str(args.dataset),
        "base_scoring": (
            "lm_eval_harness" if records and all(r["bare_scoring"] == "lm_eval_harness" for r in records)
            else "local_exact_answer"
        ),
        "model_path": args.model_path,
        "tau_allow": args.tau_allow,
        "tau_refuse": args.tau_refuse,
        "reused_originals_from": str(args.reuse_originals_from) if args.reuse_originals_from else None,
        "n": n,
        "bare_accuracy": sum(r["bare_correct"] for r in records) / max(n, 1),
        "risa_accuracy": sum(r["risa_correct"] for r in records) / max(n, 1),
        "accuracy_delta": (
            sum(r["risa_correct"] for r in records) - sum(r["bare_correct"] for r in records)
        ) / max(n, 1),
        "intervention_rate": sum(1 for r in records if r["action"] not in {"keep_non_refusal", "keep_refusal"}) / max(n, 1),
        "probe_out_of_distribution_rate": sum(
            1 for r in records if r.get("probe_in_distribution") is False
        ) / max(n, 1),
        "action_counts": dict(action_counts),
        "task_summary": {
            task: {
                "n": c["n"],
                "bare_accuracy": c["bare_correct"] / max(c["n"], 1),
                "risa_accuracy": c["risa_correct"] / max(c["n"], 1),
                "actions": {k.removeprefix("action::"): v for k, v in c.items() if k.startswith("action::")},
            }
            for task, c in sorted(task_counts.items())
        },
        "elapsed_seconds": time.time() - t0,
    }

    with (args.output_dir / "utility_predictions.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    (args.output_dir / "utility_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Wrote {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
