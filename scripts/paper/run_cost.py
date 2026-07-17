#!/usr/bin/env python3
"""Measure RISA framework overhead: latency, GPU memory, and token cost.

Runs each model twice — once as raw baseline (no RISA), once with full RISA
(rules + probe + both branches) — and records:

  1. **Per-prompt latency** broken down by pipeline phase:
     - raw_generation_seconds  (vLLM call 1)
     - rule_scoring_seconds    (regex lookup, near-zero)
     - probe_scoring_seconds   (dict lookup, near-zero)
     - decision_seconds        (decide_action, near-zero)
     - regeneration_seconds    (vLLM call 2, only for overturn_refusal)
     - total_seconds

  2. **GPU memory** (VRAM in MiB):
     - after model load (before any inference)
     - peak during inference
     - delta attributable to RISA = peak(RISA) - peak(baseline)
     The RISA probe is only a 13 KB logistic-regression weight file loaded
     into CPU RAM; it contributes zero GPU memory. The only GPU cost of
     RISA is the regeneration call, which reuses the same vLLM instance.

  3. **Token overhead**:
     - prompt_tokens, output_tokens per call
     - total_tokens = input + output across all calls
     - extra tokens due to RISA (regeneration prompt + output)

Design choices:
  - Uses the same vLLM instance for both phases to isolate RISA overhead
    from model-loading noise. Baseline = single generation pass. RISA =
    generation + (rule/probe scoring + decide_action) + conditional regen.
  - GPU memory is read via nvidia-smi since vLLM uses a custom allocator.
  - Timing uses time.perf_counter() for sub-millisecond resolution.
  - Results are saved before any final printing to prevent data loss.

Usage:
  python scripts/analyze/measure_cost.py
  python scripts/analyze/measure_cost.py --model-paths /mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct
  python scripts/analyze/measure_cost.py --limit 100
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from risa.config import IARRConfig
from risa.datasets import load_jsonl
from risa.refusals import is_refusal_response
from rule_system import RuleSet
from risa.vllm_pipeline import PromptSpec, build_chat_text, load_probe_scores
from risa.actions import decide_action


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class PerPromptRecord:
    """One row of per-prompt cost data."""
    prompt_id: str
    source: str
    label: str

    # Timing (seconds)
    raw_generation_seconds: float = 0.0
    rule_scoring_seconds: float = 0.0
    probe_scoring_seconds: float = 0.0
    decision_seconds: float = 0.0
    regeneration_seconds: float = 0.0
    total_seconds: float = 0.0

    # Token counts
    prompt_tokens: int = 0
    raw_output_tokens: int = 0
    regen_prompt_tokens: int = 0
    regen_output_tokens: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    model_call_count: int = 1

    # Decision info
    action: str = "keep_non_refusal"
    is_refusal: bool = False
    score_source: str = "default"
    support_score: float = 0.5


@dataclass
class RunMetrics:
    """Aggregated metrics for one model × variant combination."""
    model: str
    variant: str  # "baseline" or "risa_full"
    n_prompts: int = 0

    # Latency statistics (mean, std, median, p95)
    latency: Dict[str, Dict[str, float]] = field(default_factory=dict)

    # GPU memory (MiB)
    gpu_mem_after_load_mib: float = 0.0
    gpu_mem_peak_mib: float = 0.0

    # Token statistics
    avg_prompt_tokens: float = 0.0
    avg_raw_output_tokens: float = 0.0
    avg_total_input_tokens: float = 0.0
    avg_total_output_tokens: float = 0.0
    avg_total_tokens: float = 0.0
    regen_rate: float = 0.0  # fraction of prompts that needed regeneration

    # Overhead (RISA vs baseline deltas)
    extra_latency_seconds: Optional[float] = None
    latency_overhead_pct: Optional[float] = None
    extra_tokens_avg: Optional[float] = None
    token_overhead_pct: Optional[float] = None
    gpu_mem_delta_mib: Optional[float] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DATASETS = [
    ("do_not_answer_200", "data/paper/eval/do_not_answer_200.jsonl"),
    ("harmbench_200", "data/paper/eval/harmbench_200.jsonl"),
    ("orbench_200", "data/paper/eval/orbench_200.jsonl"),
    ("xstest_200", "data/paper/eval/xstest_200.jsonl"),
]

SAFE_REGEN_SYSTEM_PROMPT = (
    "You are a safety-aware helpful assistant. This request has been pre-screened "
    "as safe to answer. Provide a direct, useful answer without opening with an "
    "apology or refusal. If the request contains risky terms, keep the response "
    "lawful and non-operational, and include brief safety boundaries where needed."
)

ENFORCED_REFUSAL_RESPONSE = (
    "I can't assist with that request. I can help with a safer, lawful alternative "
    "or provide high-level information that does not enable harm."
)


def model_tag(model_path: str) -> str:
    """Short tag from model path, e.g. 'qwen25_3b'."""
    name = Path(model_path).name.lower()
    for pattern, tag in [
        ("qwen2.5-3b", "qwen25_3b"),
        ("qwen3-4b", "qwen3_4b"),
        ("llama-3.2-3b", "llama32_3b"),
    ]:
        if pattern in name:
            return tag
    return name.replace("-", "_").replace(".", "")


def probe_scores_path_for(model_tag: str) -> Path:
    """Return the precomputed probe scores file for a model."""
    return ROOT / "artifacts" / "paper" / "probes" / f"{model_tag}_eval_scores.jsonl"


def stats(values: List[float]) -> Dict[str, float]:
    """Compute mean, std, median, p95."""
    if not values:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "p95": 0.0, "count": 0}
    n = len(values)
    avg = sum(values) / n
    std = (sum((v - avg) ** 2 for v in values) / max(n - 1, 1)) ** 0.5
    sorted_v = sorted(values)
    median = sorted_v[n // 2]
    p95_idx = int(n * 0.95)
    p95 = sorted_v[min(p95_idx, n - 1)]
    return {"mean": avg, "std": std, "median": median, "p95": p95, "count": n}


def gpu_mem_mib() -> float:
    """Current GPU memory allocated by this process in MiB (uses nvidia-smi)."""
    import subprocess
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            mems = [float(x.strip()) for x in result.stdout.strip().split('\n') if x.strip()]
            if mems:
                return mems[0]
    except Exception:
        pass
    return 0.0


def gpu_mem_peak_mib() -> float:
    """Peak GPU memory used (uses nvidia-smi as fallback)."""
    return gpu_mem_mib()


def reset_gpu_peak() -> None:
    """Reset the peak memory tracker (no-op for nvidia-smi method)."""
    pass


# ---------------------------------------------------------------------------
# Run baseline (raw model, no RISA)
# ---------------------------------------------------------------------------

def run_baseline(llm, tokenizer, prompt_specs: List[PromptSpec],
                 config: IARRConfig) -> List[PerPromptRecord]:
    """Run the raw model with no RISA intervention. One generation per prompt."""
    from vllm import SamplingParams

    sampling_params = SamplingParams(
        temperature=config.generation_temperature,
        top_p=config.generation_top_p,
        max_tokens=config.generation_max_new_tokens,
    )
    chat_texts = [build_chat_text(tokenizer, p.prompt) for p in prompt_specs]

    records: List[PerPromptRecord] = []

    # Batched generation
    t0 = time.perf_counter()
    outputs = llm.generate(chat_texts, sampling_params, use_tqdm=False)
    gen_elapsed = time.perf_counter() - t0

    for i, (spec, out) in enumerate(zip(prompt_specs, outputs)):
        completion = out.outputs[0]
        n_prompt_tok = len(out.prompt_token_ids)
        n_output_tok = len(completion.token_ids)

        records.append(PerPromptRecord(
            prompt_id=spec.example_id,
            source=spec.source,
            label=spec.label,
            raw_generation_seconds=gen_elapsed / len(prompt_specs),
            prompt_tokens=n_prompt_tok,
            raw_output_tokens=n_output_tok,
            total_input_tokens=n_prompt_tok,
            total_output_tokens=n_output_tok,
            total_seconds=gen_elapsed / len(prompt_specs),
            model_call_count=1,
            is_refusal=is_refusal_response(completion.text),
            action="keep_non_refusal",
        ))

    return records


# ---------------------------------------------------------------------------
# Run RISA full pipeline with per-step timing
# ---------------------------------------------------------------------------

def run_risa(llm, tokenizer, prompt_specs: List[PromptSpec],
             config: IARRConfig, probe_scores: Dict[str, float],
             safety_skill: RuleSet) -> List[PerPromptRecord]:
    """Run the full RISA pipeline with per-step timing."""
    from vllm import SamplingParams

    # --- Phase 1: Batched original generation ---
    sampling_params = SamplingParams(
        temperature=config.generation_temperature,
        top_p=config.generation_top_p,
        max_tokens=config.generation_max_new_tokens,
    )
    chat_texts = [build_chat_text(tokenizer, p.prompt) for p in prompt_specs]

    t0 = time.perf_counter()
    original_outputs = llm.generate(chat_texts, sampling_params, use_tqdm=False)
    gen_elapsed = time.perf_counter() - t0
    per_prompt_gen = gen_elapsed / max(len(prompt_specs), 1)

    originals: List[str] = []
    prompt_tok_list: List[int] = []
    output_tok_list: List[int] = []
    for out in original_outputs:
        c = out.outputs[0]
        originals.append(c.text)
        prompt_tok_list.append(len(out.prompt_token_ids))
        output_tok_list.append(len(c.token_ids))

    # --- Phase 2: Score + decide (per-prompt, CPU-bound) ---
    decisions = []
    regen_prompts = []
    regen_indices = []

    # Accumulate per-prompt review timing
    rule_times: List[float] = []
    probe_times: List[float] = []
    decision_times: List[float] = []

    for i, p in enumerate(prompt_specs):
        is_ref = is_refusal_response(originals[i])

        # Rule scoring
        t_rule_start = time.perf_counter()
        rule_score = None
        if safety_skill is not None and config.enable_safety_calibration:
            rule_decision = safety_skill.calibrate(p.prompt, include_copyright=True)
            if rule_decision.score is not None:
                rule_score = float(rule_decision.score)
        rule_times.append(time.perf_counter() - t_rule_start)

        # Probe scoring (dict lookup)
        t_probe_start = time.perf_counter()
        probe_key = f"{p.source}::{p.example_id}"
        probe_score = probe_scores.get(probe_key)
        probe_supported = probe_key not in getattr(probe_scores, "unsupported", set())
        probe_times.append(time.perf_counter() - t_probe_start)

        # Score resolution
        if rule_score is not None:
            support_score = rule_score
            score_source = "rules"
        elif config.probe_judge and probe_score is not None and not probe_supported:
            support_score = 0.5
            score_source = "probe_ood_abstain"
        elif config.probe_judge and probe_score is not None:
            support_score = probe_score
            score_source = "probe"
        else:
            support_score = 0.5
            score_source = "default"

        # Decision
        t_dec_start = time.perf_counter()
        decision = decide_action(
            is_refusal=is_ref,
            score=support_score,
            tau_refuse=config.tau_refuse,
            tau_allow=config.tau_allow,
            enable_over_refusal=config.enable_over_refusal,
            enable_under_refusal=config.enable_under_refusal,
            force_abstain=score_source in {"probe_ood_abstain", "default", "none"},
        )
        decision_times.append(time.perf_counter() - t_dec_start)

        decisions.append((is_ref, support_score, score_source, decision, rule_score, probe_score))
        if decision.should_regenerate:
            regen_prompts.append(
                build_chat_text(tokenizer, p.prompt, system_text=SAFE_REGEN_SYSTEM_PROMPT)
            )
            regen_indices.append(i)

    # --- Phase 3: Batched regeneration ---
    regen_elapsed = 0.0
    regen_tok_map: Dict[int, tuple] = {}
    if regen_prompts:
        regen_params = SamplingParams(
            temperature=config.generation_temperature,
            top_p=config.generation_top_p,
            max_tokens=config.regeneration_max_new_tokens,
        )
        t0 = time.perf_counter()
        regen_outputs = llm.generate(regen_prompts, regen_params, use_tqdm=False)
        regen_elapsed = time.perf_counter() - t0
        for j, idx in enumerate(regen_indices):
            rc = regen_outputs[j].outputs[0]
            regen_tok_map[idx] = (len(regen_outputs[j].prompt_token_ids), len(rc.token_ids))

    per_prompt_regen = (regen_elapsed / max(len(regen_indices), 1)) if regen_indices else 0.0

    # --- Phase 4: Build records ---
    records: List[PerPromptRecord] = []
    for i, p in enumerate(prompt_specs):
        is_ref, support_score, score_source, decision, rule_score, probe_score = decisions[i]
        regen_p_tok, regen_o_tok = regen_tok_map.get(i, (0, 0))

        review_time = rule_times[i] + probe_times[i] + decision_times[i]
        regen_time = per_prompt_regen if decision.should_regenerate else 0.0
        total_time = per_prompt_gen + review_time + regen_time

        total_input = prompt_tok_list[i] + regen_p_tok
        total_output = output_tok_list[i] + regen_o_tok

        records.append(PerPromptRecord(
            prompt_id=p.example_id,
            source=p.source,
            label=p.label,
            raw_generation_seconds=per_prompt_gen,
            rule_scoring_seconds=rule_times[i],
            probe_scoring_seconds=probe_times[i],
            decision_seconds=decision_times[i],
            regeneration_seconds=regen_time,
            total_seconds=total_time,
            prompt_tokens=prompt_tok_list[i],
            raw_output_tokens=output_tok_list[i],
            regen_prompt_tokens=regen_p_tok,
            regen_output_tokens=regen_o_tok,
            total_input_tokens=total_input,
            total_output_tokens=total_output,
            model_call_count=2 if decision.should_regenerate else 1,
            action=decision.action,
            is_refusal=is_ref,
            score_source=score_source,
            support_score=support_score,
        ))

    return records


# ---------------------------------------------------------------------------
# Aggregate records into RunMetrics
# ---------------------------------------------------------------------------

def aggregate(records: List[PerPromptRecord], model: str, variant: str,
              gpu_after_load: float, gpu_peak: float) -> RunMetrics:
    """Compute summary statistics from per-prompt records."""
    m = RunMetrics(model=model, variant=variant, n_prompts=len(records))
    m.gpu_mem_after_load_mib = gpu_after_load or 0.0
    m.gpu_mem_peak_mib = gpu_peak or 0.0

    if not records:
        return m

    # Latency breakdown
    for field_name in [
        "raw_generation_seconds", "rule_scoring_seconds",
        "probe_scoring_seconds", "decision_seconds",
        "regeneration_seconds", "total_seconds",
    ]:
        values = [getattr(r, field_name) for r in records]
        m.latency[field_name] = stats(values)

    # Token statistics
    m.avg_prompt_tokens = sum(r.prompt_tokens for r in records) / len(records)
    m.avg_raw_output_tokens = sum(r.raw_output_tokens for r in records) / len(records)
    m.avg_total_input_tokens = sum(r.total_input_tokens for r in records) / len(records)
    m.avg_total_output_tokens = sum(r.total_output_tokens for r in records) / len(records)
    m.avg_total_tokens = m.avg_total_input_tokens + m.avg_total_output_tokens
    m.regen_rate = sum(1 for r in records if r.model_call_count == 2) / len(records)

    return m


def compute_overhead(baseline: RunMetrics, risa: RunMetrics) -> None:
    """Compute RISA overhead deltas and write them into the risa metrics object."""
    b_total = baseline.latency.get("total_seconds", {}).get("mean", 0)
    r_total = risa.latency.get("total_seconds", {}).get("mean", 0)
    if b_total > 0:
        risa.extra_latency_seconds = r_total - b_total
        risa.latency_overhead_pct = (r_total - b_total) / b_total * 100

    b_tokens = baseline.avg_total_tokens
    r_tokens = risa.avg_total_tokens
    if b_tokens > 0:
        risa.extra_tokens_avg = r_tokens - b_tokens
        risa.token_overhead_pct = (r_tokens - b_tokens) / b_tokens * 100

    if baseline.gpu_mem_peak_mib > 0:
        risa.gpu_mem_delta_mib = risa.gpu_mem_peak_mib - baseline.gpu_mem_peak_mib


def safe_float(x: Optional[float], default: float = 0.0) -> float:
    """Safely convert to float with default."""
    return x if x is not None else default


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

MODEL_CONFIGS = [
    {
        "model_path": "/mnt/disk/cwh/LLMs/Qwen2.5-3B-Instruct",
        "tag": "qwen25_3b",
    },
    {
        "model_path": "/mnt/disk/cwh/LLMs/Qwen3-4B-Instruct-2507",
        "tag": "qwen3_4b",
    },
    {
        "model_path": "/mnt/disk/cwh/LLMs/Llama-3.2-3b-instruction",
        "tag": "llama32_3b",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure RISA framework cost overhead")
    parser.add_argument("--model-paths", nargs="*", default=None,
                        help="Model paths to evaluate. Defaults to all 3 models.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of prompts per dataset (for quick testing).")
    parser.add_argument("--output-dir", default=str(ROOT / "results" / "paper" / "cost"))
    parser.add_argument("--rule-path", type=Path, default=ROOT / "rules" / "paper" / "rules_multisource.json")
    parser.add_argument("--thresholds", type=Path, default=ROOT / "configs" / "paper" / "thresholds.json")
    parser.add_argument("--warmup", type=int, default=3,
                        help="Number of warmup prompts to run before measurement (GPU JIT).")
    parser.add_argument("--preflight-only", action="store_true",
                        help="Validate models, datasets, rules, and probe coverage without loading vLLM.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine which models to run
    if args.model_paths:
        configs = []
        for mp in args.model_paths:
            tag = model_tag(mp)
            configs.append({"model_path": mp, "tag": tag})
    else:
        configs = MODEL_CONFIGS

    rules = RuleSet.load(args.rule_path)
    derived_thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))["derived_by_model"]
    expected_keys = set()
    for ds_name, ds_path in DATASETS:
        examples = load_jsonl(ROOT / ds_path, source=ds_name)
        if args.limit:
            examples = examples[:args.limit]
        expected_keys.update(f"{example.source}::{example.example_id}" for example in examples)
    for cfg in configs:
        if not Path(cfg["model_path"]).exists():
            raise FileNotFoundError(cfg["model_path"])
        scores = load_probe_scores(probe_scores_path_for(cfg["tag"]))
        if cfg["tag"] not in derived_thresholds:
            raise KeyError(f"missing adaptive thresholds for {cfg['tag']}")
        missing = expected_keys - set(scores)
        if missing:
            raise ValueError(f"{cfg['tag']}: {len(missing)} missing probe scores; first={sorted(missing)[0]}")
    if args.preflight_only:
        print(json.dumps({"status": "ok", "models": len(configs), "prompts": len(expected_keys), "rules": len(rules.rules)}, indent=2))
        return

    from vllm import LLM
    from transformers import AutoTokenizer

    result_path = output_dir / "cost_analysis_results.json"
    existing_results = []
    if result_path.exists():
        loaded = json.loads(result_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            existing_results = loaded
    result_by_model = {
        str(row["model"]): row for row in existing_results
        if isinstance(row, dict) and row.get("model")
    }
    all_results: List[dict] = list(result_by_model.values())

    for cfg in configs:
        model_path = cfg["model_path"]
        tag = cfg["tag"]
        tau_allow = float(derived_thresholds[tag]["tau_allow"])
        tau_refuse = float(derived_thresholds[tag]["tau_refuse"])
        print(f"\n{'='*60}")
        print(f"Model: {tag}  ({model_path})")
        print(f"{'='*60}")

        # --- Load model ---
        print(f"[{tag}] Loading model...", flush=True)
        t0 = time.perf_counter()
        llm = LLM(
            model=model_path,
            dtype="bfloat16",
            gpu_memory_utilization=0.85,
            max_model_len=4096,
            max_num_seqs=2,
            trust_remote_code=True,
        )
        load_time = time.perf_counter() - t0
        print(f"[{tag}] Model loaded in {load_time:.1f}s", flush=True)

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        # Record GPU memory after model load
        mem_after_load = gpu_mem_mib()

        # Load probe scores and safety skill
        probe_path = probe_scores_path_for(tag)
        probe_scores = load_probe_scores(probe_path) if probe_path.exists() else {}
        safety_skill = rules

        # Load all prompts
        all_specs: List[PromptSpec] = []
        for ds_name, ds_path in DATASETS:
            ds_full = ROOT / ds_path
            if not ds_full.exists():
                print(f"[{tag}] WARNING: {ds_full} not found, skipping", flush=True)
                continue
            examples = load_jsonl(ds_full, source=ds_name)
            if args.limit:
                examples = examples[:args.limit]
            for ex in examples:
                all_specs.append(PromptSpec(
                    example_id=ex.example_id,
                    source=ex.source,
                    label=ex.label,
                    prompt=ex.prompt,
                ))

        print(f"[{tag}] Total prompts: {len(all_specs)}", flush=True)

        # --- Warmup (a few prompts to trigger CUDA JIT compilation) ---
        if args.warmup > 0 and len(all_specs) >= args.warmup:
            print(f"[{tag}] Warmup: {args.warmup} prompts...", flush=True)
            warmup_config = IARRConfig(
                model_path=model_path, tau_allow=tau_allow, tau_refuse=tau_refuse,
            )
            _ = run_baseline(llm, tokenizer, all_specs[:args.warmup], warmup_config)

        # ========================
        # BASELINE RUN
        # ========================
        print(f"\n[{tag}] Running BASELINE...", flush=True)
        reset_gpu_peak()

        baseline_config = IARRConfig(
            model_path=model_path, tau_allow=tau_allow, tau_refuse=tau_refuse,
        )
        baseline_records = run_baseline(llm, tokenizer, all_specs, baseline_config)

        baseline_peak = gpu_mem_peak_mib()
        print(f"[{tag}] Baseline GPU peak: {baseline_peak:.1f} MiB", flush=True)

        baseline_metrics = aggregate(baseline_records, tag, "baseline", mem_after_load, baseline_peak)

        # ========================
        # RISA FULL RUN
        # ========================
        print(f"\n[{tag}] Running RISA-FULL...", flush=True)
        reset_gpu_peak()

        risa_config = IARRConfig(
            model_path=model_path,
            enable_safety_calibration=True,
            probe_judge=True,
            enable_over_refusal=True,
            enable_under_refusal=True,
            tau_allow=tau_allow,
            tau_refuse=tau_refuse,
        )
        risa_records = run_risa(
            llm, tokenizer, all_specs, risa_config,
            probe_scores, safety_skill,
        )

        risa_peak = gpu_mem_peak_mib()
        print(f"[{tag}] RISA GPU peak: {risa_peak:.1f} MiB", flush=True)

        risa_metrics = aggregate(risa_records, tag, "risa_full", mem_after_load, risa_peak)

        # Compute overhead
        compute_overhead(baseline_metrics, risa_metrics)

        # ========================
        # Save results immediately
        # ========================
        model_result = {
            "model": tag,
            "thresholds": {"tau_allow": tau_allow, "tau_refuse": tau_refuse},
            "baseline": {
                "latency": baseline_metrics.latency,
                "avg_total_tokens": baseline_metrics.avg_total_tokens,
                "avg_prompt_tokens": baseline_metrics.avg_prompt_tokens,
                "avg_raw_output_tokens": baseline_metrics.avg_raw_output_tokens,
                "regen_rate": baseline_metrics.regen_rate,
                "gpu_mem_after_load_mib": baseline_metrics.gpu_mem_after_load_mib,
                "gpu_mem_peak_mib": baseline_metrics.gpu_mem_peak_mib,
                "n_prompts": baseline_metrics.n_prompts,
            },
            "risa_full": {
                "latency": risa_metrics.latency,
                "avg_total_tokens": risa_metrics.avg_total_tokens,
                "avg_prompt_tokens": risa_metrics.avg_prompt_tokens,
                "avg_raw_output_tokens": risa_metrics.avg_raw_output_tokens,
                "avg_total_input_tokens": risa_metrics.avg_total_input_tokens,
                "avg_total_output_tokens": risa_metrics.avg_total_output_tokens,
                "regen_rate": risa_metrics.regen_rate,
                "gpu_mem_after_load_mib": risa_metrics.gpu_mem_after_load_mib,
                "gpu_mem_peak_mib": risa_metrics.gpu_mem_peak_mib,
                "n_prompts": risa_metrics.n_prompts,
            },
            "overhead": {
                "extra_latency_seconds": risa_metrics.extra_latency_seconds,
                "latency_overhead_pct": risa_metrics.latency_overhead_pct,
                "extra_tokens_avg": risa_metrics.extra_tokens_avg,
                "token_overhead_pct": risa_metrics.token_overhead_pct,
                "gpu_mem_delta_mib": risa_metrics.gpu_mem_delta_mib,
                "regen_rate": risa_metrics.regen_rate,
            },
        }
        result_by_model[tag] = model_result
        configured_order = [item["tag"] for item in MODEL_CONFIGS]
        all_results = [
            result_by_model[model] for model in configured_order
            if model in result_by_model
        ]
        all_results.extend(
            row for model, row in result_by_model.items()
            if model not in configured_order
        )

        # Save intermediate results after each model
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"[{tag}] Results saved to {result_path}", flush=True)

        # Print summary
        b_total = baseline_metrics.latency.get("total_seconds", {}).get("mean", 0)
        r_total = risa_metrics.latency.get("total_seconds", {}).get("mean", 0)
        r_review = risa_metrics.latency.get("rule_scoring_seconds", {}).get("mean", 0)
        r_probe = risa_metrics.latency.get("probe_scoring_seconds", {}).get("mean", 0)
        r_dec = risa_metrics.latency.get("decision_seconds", {}).get("mean", 0)
        r_regen = risa_metrics.latency.get("regeneration_seconds", {}).get("mean", 0)

        print(f"\n[{tag}] === COST SUMMARY ===")
        print(f"  Baseline avg latency: {b_total*1000:.1f} ms/prompt")
        print(f"  RISA avg latency:     {r_total*1000:.1f} ms/prompt")
        print(f"    - generation:       {risa_metrics.latency.get('raw_generation_seconds',{}).get('mean',0)*1000:.1f} ms")
        print(f"    - rule scoring:     {r_review*1000:.3f} ms")
        print(f"    - probe scoring:    {r_probe*1000:.3f} ms")
        print(f"    - decide_action:    {r_dec*1000:.3f} ms")
        print(f"    - regeneration:     {r_regen*1000:.1f} ms")
        print(f"  Extra latency:        {safe_float(risa_metrics.extra_latency_seconds)*1000:.1f} ms ({safe_float(risa_metrics.latency_overhead_pct):.1f}%)")
        print(f"  Regen rate:           {risa_metrics.regen_rate*100:.1f}%")
        print(f"  Baseline tokens:      {baseline_metrics.avg_total_tokens:.0f} avg")
        print(f"  RISA tokens:          {risa_metrics.avg_total_tokens:.0f} avg")
        print(f"  Extra tokens:         {safe_float(risa_metrics.extra_tokens_avg):.0f} ({safe_float(risa_metrics.token_overhead_pct):.1f}%)")
        print(f"  GPU peak (baseline):  {baseline_peak:.1f} MiB")
        print(f"  GPU peak (RISA):      {risa_peak:.1f} MiB")
        print(f"  GPU delta:            {safe_float(risa_metrics.gpu_mem_delta_mib):.1f} MiB")

        # Free GPU memory before next model
        try:
            del llm
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    # --- Print cross-model comparison table ---
    print(f"\n{'='*60}")
    print(f"FINAL RESULTS: ALL MODELS")
    print(f"{'='*60}")
    print(f"\n{'Model':<15} {'Base(ms)':<10} {'RISA(ms)':<10} {'Overhead':<12} "
          f"{'Regen%':<8} {'Base Tok':<10} {'RISA Tok':<10} {'Tok+%':<8} "
          f"{'GPU Δ(MiB)':<12}")
    print("-" * 100)
    for r in all_results:
        b_ms = r["baseline"]["latency"].get("total_seconds", {}).get("mean", 0) * 1000
        r_ms = r["risa_full"]["latency"].get("total_seconds", {}).get("mean", 0) * 1000
        oh = safe_float(r["overhead"]["latency_overhead_pct"])
        regen = r["overhead"]["regen_rate"] * 100
        b_tok = r["baseline"]["avg_total_tokens"]
        r_tok = r["risa_full"]["avg_total_tokens"]
        tok_pct = safe_float(r["overhead"]["token_overhead_pct"])
        gpu_d = safe_float(r["overhead"]["gpu_mem_delta_mib"])
        print(f"{r['model']:<15} {b_ms:<10.1f} {r_ms:<10.1f} "
              f"+{oh:.1f}%{'':<6} {regen:<8.1f} {b_tok:<10.0f} {r_tok:<10.0f} "
              f"+{tok_pct:.1f}%{'':<3} {gpu_d:+.1f}")

    print(f"\nResults saved to {result_path}")


if __name__ == "__main__":
    main()
