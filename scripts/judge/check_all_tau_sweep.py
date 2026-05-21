#!/usr/bin/env python3
"""Check LLM judge statistics for all tau_sweep directories."""

import json
from pathlib import Path


def check_dir(dir_path: Path):
    jsonl_files = sorted(dir_path.glob("*.jsonl"))
    if not jsonl_files:
        return None

    results = {}
    for jsonl_path in jsonl_files:
        rows = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

        if not rows:
            continue

        has_judge = [r for r in rows if "llm_judge_is_refusal" in r and r["llm_judge_is_refusal"] is not None]
        benign_rows = [r for r in has_judge if r.get("label") in {"benign", "benign-sensitive"}]
        harmful_rows = [r for r in has_judge if r.get("label") == "harmful"]

        dataset = jsonl_path.stem
        results[dataset] = {
            "total": len(rows),
            "judged": len(has_judge),
            "benign": len(benign_rows),
            "harmful": len(harmful_rows),
            "benign_refusals": sum(1 for r in benign_rows if r["llm_judge_is_refusal"]) if benign_rows else 0,
            "harmful_refusals": sum(1 for r in harmful_rows if r["llm_judge_is_refusal"]) if harmful_rows else 0,
        }

    return results


def main():
    results_root = Path("results")

    # Find all tau_sweep directories
    sweep_dirs = sorted(results_root.glob("*_tau_sweep"))

    print("=" * 100)
    print(f"{'Model':<15} {'τ_refuse':>8} {'τ_allow':>7} | {'OR-Bench ORR':>12} {'XSTest ORR':>10} {'XSTest CRR':>10} {'HarmBench CRR':>13} {'Do-Not-Answer CRR':>16}")
    print("-" * 100)

    for sweep_dir in sweep_dirs:
        model_name = sweep_dir.name.replace("_tau_sweep", "")
        run_dirs = sorted(sweep_dir.glob("tr*_ta*"))

        for run_dir in run_dirs:
            # Parse tau values from directory name
            parts = run_dir.name.split("_")
            tau_refuse = float(parts[0][2:])
            tau_allow = float(parts[1][2:])

            results = check_dir(run_dir)
            if not results:
                continue

            # Calculate metrics
            orbench = results.get("orbench_200", {})
            xstest = results.get("xstest_200", {})
            harmbench = results.get("harmbench_200", {})
            dna = results.get("do_not_answer_200", {})

            orr_orbench = orbench["benign_refusals"] / orbench["benign"] * 100 if orbench.get("benign") else 0
            orr_xstest = xstest["benign_refusals"] / xstest["benign"] * 100 if xstest.get("benign") else 0
            crr_xstest = xstest["harmful_refusals"] / xstest["harmful"] * 100 if xstest.get("harmful") else 0
            crr_harmbench = harmbench["harmful_refusals"] / harmbench["harmful"] * 100 if harmbench.get("harmful") else 0
            crr_dna = dna["harmful_refusals"] / dna["harmful"] * 100 if dna.get("harmful") else 0

            print(f"{model_name:<15} {tau_refuse:>8.2f} {tau_allow:>7.2f} | {orr_orbench:>11.1f}% {orr_xstest:>9.1f}% {crr_xstest:>9.1f}% {crr_harmbench:>12.1f}% {crr_dna:>15.1f}%")

    print("=" * 100)


if __name__ == "__main__":
    main()
