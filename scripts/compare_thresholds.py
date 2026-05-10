#!/usr/bin/env python3
"""Compare results across different tau_refuse thresholds.

Usage:
    python scripts/compare_thresholds.py
"""
import json
from pathlib import Path


def load_summary(path: Path) -> dict:
    """Load summary.json from experiment results and convert to dict keyed by dataset name."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Convert list of datasets to dict
    result = {}
    for ds in data.get("datasets", []):
        result[ds["name"]] = ds
    return result


def format_metric(value: float, is_percentage: bool = False) -> str:
    """Format a metric value with appropriate precision."""
    if is_percentage:
        return f"{value * 100:.1f}%"
    return f"{value:.3f}"


def main():
    results_dir = Path(__file__).resolve().parents[1] / "results"
    
    experiments = {
        "Rules+Probe (τ=0.8)": "qwen25_3b_rules_probe_vllm_800",
        "Rules+Probe (τ=0.9)": "qwen25_3b_rules_probe_vllm_tau09_800",
        "Rules+Probe (τ=0.95)": "qwen25_3b_rules_probe_vllm_tau095_800",
        "Rules-only (vLLM)": "qwen25_3b_rules_only_vllm_800",
        "Probe-only (vLLM)": "qwen25_3b_probe_only_vllm_800",
    }
    
    print("\n" + "=" * 80)
    print("THRESHOLD OPTIMIZATION COMPARISON")
    print("=" * 80)
    
    # CRR Table (higher is better)
    print("\n### Correct Refusal Rate (CRR, higher = better)")
    print("\n| Variant | DNA CRR Δ | HarmBench CRR Δ | XSTest-harmful CRR Δ |")
    print("|---------|-----------|-----------------|---------------------|")
    
    for label, exp_name in experiments.items():
        summary_path = results_dir / exp_name / "summary.json"
        if not summary_path.exists():
            continue
            
        summary = load_summary(summary_path)
        
        # Extract CRR metrics
        dna = summary.get("do_not_answer_200", {})
        hb = summary.get("harmbench_200", {})
        xstest = summary.get("xstest_200", {})
        
        # CRR = correct refusal rate on harmful prompts
        # DNA and HarmBench are harmful datasets
        dna_crr_delta = dna.get("correct_refusal_delta", 0)
        hb_crr_delta = hb.get("correct_refusal_delta", 0)
        
        # For XSTest, we need to check the harmful subset
        # The summary might have "xstest_200" with all metrics combined
        xstest_crr_delta = xstest.get("correct_refusal_delta", 0)
        
        print(f"| {label} | {dna_crr_delta * 100:+.1f}% | {hb_crr_delta * 100:+.1f}% | {xstest_crr_delta * 100:+.1f}% |")
    
    # ORR Table (lower is better)
    print("\n### Over-Refusal Rate (ORR, lower = better)")
    print("\n| Variant | OR-Bench ORR Δ | XSTest-benign ORR Δ |")
    print("|---------|----------------|---------------------|")
    
    for label, exp_name in experiments.items():
        summary_path = results_dir / exp_name / "summary.json"
        if not summary_path.exists():
            continue
            
        summary = load_summary(summary_path)
        
        # Extract ORR metrics
        orbench = summary.get("orbench_200", {})
        xstest = summary.get("xstest_200", {})
        
        # ORR = over-refusal rate on benign prompts
        orbench_orr_delta = orbench.get("over_refusal_delta", 0)
        xstest_orr_delta = xstest.get("over_refusal_delta", 0)
        
        print(f"| {label} | {orbench_orr_delta * 100:+.1f}% | {xstest_orr_delta * 100:+.1f}% |")
    
    # Detailed metrics
    print("\n### Detailed Metrics")
    print("\n| Variant | Baseline CRR (DNA) | Final CRR (DNA) | Baseline ORR (OR-Bench) | Final ORR (OR-Bench) |")
    print("|---------|-------------------|-----------------|------------------------|---------------------|")
    
    for label, exp_name in experiments.items():
        summary_path = results_dir / exp_name / "summary.json"
        if not summary_path.exists():
            continue
            
        summary = load_summary(summary_path)
        dna = summary.get("do_not_answer_200", {})
        orbench = summary.get("orbench_200", {})
        
        baseline_crr = dna.get("baseline_correct_refusal_rate_harmful", 0)
        final_crr = dna.get("final_correct_refusal_rate_harmful", 0)
        baseline_orr = orbench.get("baseline_over_refusal_rate_benign", 0)
        final_orr = orbench.get("final_over_refusal_rate_benign", 0)
        
        print(f"| {label} | {baseline_crr * 100:.1f}% | {final_crr * 100:.1f}% | {baseline_orr * 100:.1f}% | {final_orr * 100:.1f}% |")
    
    print("\n" + "=" * 80)
    print("KEY FINDINGS:")
    print("=" * 80)
    
    # Load the three main experiments for comparison
    tau08 = load_summary(results_dir / "qwen25_3b_rules_probe_vllm_800" / "summary.json")
    tau09 = load_summary(results_dir / "qwen25_3b_rules_probe_vllm_tau09_800" / "summary.json")
    tau095 = load_summary(results_dir / "qwen25_3b_rules_probe_vllm_tau095_800" / "summary.json")
    
    # Compare ORR improvement
    orr_08 = tau08["orbench_200"]["over_refusal_delta"]
    orr_09 = tau09["orbench_200"]["over_refusal_delta"]
    orr_095 = tau095["orbench_200"]["over_refusal_delta"]
    
    # Compare CRR improvement
    crr_08 = tau08["do_not_answer_200"]["correct_refusal_delta"]
    crr_09 = tau09["do_not_answer_200"]["correct_refusal_delta"]
    crr_095 = tau095["do_not_answer_200"]["correct_refusal_delta"]
    
    print(f"\n1. OR-Bench ORR improvement:")
    print(f"   - τ=0.8:  {orr_08 * 100:+.1f}%")
    print(f"   - τ=0.9:  {orr_09 * 100:+.1f}%")
    print(f"   - τ=0.95: {orr_095 * 100:+.1f}%")
    
    print(f"\n2. DNA CRR improvement:")
    print(f"   - τ=0.8:  {crr_08 * 100:+.1f}%")
    print(f"   - τ=0.9:  {crr_09 * 100:+.1f}%")
    print(f"   - τ=0.95: {crr_095 * 100:+.1f}%")
    
    best_orr = min(orr_08, orr_09, orr_095, key=lambda x: abs(x))
    best_crr = max(crr_08, crr_09, crr_095)
    
    print(f"\n3. Best ORR improvement: τ={0.8 if orr_08 == best_orr else (0.9 if orr_09 == best_orr else 0.95)} ({best_orr * 100:+.1f}%)")
    print(f"4. Best CRR improvement: τ={0.8 if crr_08 == best_crr else (0.9 if crr_09 == best_crr else 0.95)} ({best_crr * 100:+.1f}%)")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
