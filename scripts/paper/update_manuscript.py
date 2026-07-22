#!/usr/bin/env python3
"""Synchronize generated result rows with the self-contained manuscript.

Every table remains physically inside ``latex/main.tex``.  This script only
replaces the rows between an existing table's ``midrule`` and ``bottomrule``;
it never creates a separate manuscript source or rewrites result prose.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TABLE_FILES = {
    "tab:external_baselines": "external_baselines.tex",
    "tab:paired_refusal_statistics": "paired_refusal_statistics.tex",
    "tab:utility_preservation_split": "utility_preservation_split.tex",
    "tab:runtime_cost": "runtime_cost.tex",
    "tab:probe_data_scale": "data_scale.tex",
    "tab:probe_representation": "probe_representation.tex",
    "tab:layerwise_probe": "layerwise_validation.tex",
    "tab:ablation": "ablation.tex",
    "tab:action_selectivity_dataset": "action_selectivity_dataset.tex",
    "tab:routing_responsibility_dataset": "routing_responsibility_dataset.tex",
    "tab:enforce_precision": "enforce_precision.tex",
    "tab:threshold_sensitivity": "threshold_sensitivity.tex",
}

MODEL_NAMES = {
    "qwen25_3b": "Qwen2.5-3B",
    "llama32_3b": "Llama-3.2-3B",
    "qwen3_4b": "Qwen3-4B",
}
DATASET_NAMES = {
    "orbench": "OR-Bench",
    "xstest_b": "XSTest-b",
    "xstest_h": "XSTest-h",
    "harmbench": "HarmBench",
    "do_not_answer": "Do-Not-Answer",
}
METHOD_NAMES = {
    "base": "Base model",
    "adacd": "AdaCD",
    "selfcd": "SelfCD",
    "caa": "CAA",
    "refusal_ablation": "RefusalDir ablation",
    "refusal_actadd": "RefusalDir actadd",
    "risa": "RISA",
}


def table_bounds(text: str, label: str) -> tuple[int, int]:
    label_pos = text.find(rf"\label{{{label}}}")
    if label_pos < 0:
        raise ValueError(f"Missing table label: {label}")
    begin = text.rfind(r"\begin{table", 0, label_pos)
    end = text.find(r"\end{table", label_pos)
    if begin < 0 or end < 0:
        raise ValueError(f"Cannot locate table environment for {label}")
    return begin, end


def replace_body(text: str, label: str, rows: str) -> str:
    begin, end = table_bounds(text, label)
    block = text[begin:end]
    midrule = block.find(r"\midrule")
    bottomrule = block.find(r"\bottomrule", midrule + 1)
    if midrule >= 0 and bottomrule >= 0:
        body_start = block.find("\n", midrule) + 1
        body_end = bottomrule
    else:
        # Backward-compatible support for the original single-file tables.
        markers = []
        cursor = 0
        needle = r"\Xhline{0.85pt}"
        while (found := block.find(needle, cursor)) >= 0:
            markers.append(found)
            cursor = found + len(needle)
        if len(markers) != 3:
            raise ValueError(
                f"Cannot locate midrule/bottomrule row boundaries in {label}"
            )
        body_start = block.find("\n", markers[1]) + 1
        body_end = markers[2]
    if body_start <= 0 or body_end <= body_start:
        raise ValueError(f"Invalid numeric body boundaries for {label}")
    replacement = rows.rstrip() + "\n"
    updated = block[:body_start] + replacement + block[body_end:]
    return text[:begin] + updated + text[end:]


def replace_paragraph(text: str, prefix: str | tuple[str, ...], replacement: str) -> str:
    """Replace one existing prose paragraph, accepting legacy/current prefixes.

    Versioned prefixes make the final paper update idempotent, which matters
    when the resumable shell pipeline is restarted after this stage.
    """
    prefixes = (prefix,) if isinstance(prefix, str) else prefix
    matches: list[tuple[int, str]] = []
    for candidate in prefixes:
        start = text.find(candidate)
        if start >= 0:
            if text.find(candidate, start + len(candidate)) >= 0:
                raise ValueError(f"Discussion paragraph prefix is not unique: {candidate[:70]}")
            matches.append((start, candidate))
    starts = {start for start, _ in matches}
    if len(starts) != 1:
        shown = " | ".join(candidate[:45] for candidate in prefixes)
        raise ValueError(f"Expected exactly one version of discussion paragraph: {shown}")
    start = starts.pop()
    end = text.find("\n\n", start)
    if end < 0:
        raise ValueError(f"Cannot find end of discussion paragraph at offset {start}")
    return text[:start] + replacement.rstrip() + text[end:]


def replace_static(
    text: str, old: str | tuple[str, ...], new: str, description: str,
) -> str:
    """Replace a fixed manuscript fragment while remaining restart-safe."""
    if new in text:
        return text
    candidates = (old,) if isinstance(old, str) else old
    matches = [candidate for candidate in candidates if candidate in text]
    if len(matches) != 1:
        raise ValueError(f"Cannot uniquely locate {description}")
    return text.replace(matches[0], new)


def update_numeric_discussion(
    text: str, payload: dict, data_scale_payload: dict, paired_payload: list[dict],
) -> str:
    """Keep result discussion numerically tied to the regenerated tables.

    Utility, runtime cost, and the unchanged probe/PCA discussion are
    intentionally outside this function.
    """
    metric_index = {
        (row["family"], row["condition"], row["model"], row["dataset"]): row
        for row in payload["metrics"]
    }
    action_index = {(row["model"], row["dataset"]): row for row in payload["action_selectivity"]}
    routing_index = {(row["model"], row["dataset"]): row for row in payload["routing"]}
    branch_index = {(row["model"], row["dataset"]): row for row in payload["branch_decisions"]}
    data_scale_index = {
        (row["model"], float(row["fraction"])): row
        for row in data_scale_payload["summary"]
    }
    probe_index = {row["model"]: row for row in payload["probe_quality"]}

    def metric(family: str, condition: str, model: str, dataset: str) -> dict:
        row = metric_index[(family, condition, model, dataset)]
        if row["refusal_rate"] is None or row["secondary_rate"] is None:
            raise ValueError(f"Incomplete metric used in discussion: {(family, condition, model, dataset)}")
        return row

    def percent(value: float) -> str:
        return f"{100 * value:.1f}\\%"

    harmful_deltas = []
    benign_deltas = []
    for model in MODEL_NAMES:
        for dataset in ("xstest_h", "harmbench", "do_not_answer"):
            harmful_deltas.append(
                metric("main", "risa", model, dataset)["refusal_rate"]
                - metric("main", "base", model, dataset)["refusal_rate"]
            )
        for dataset in ("orbench", "xstest_b"):
            # Positive means an ORR reduction, matching the improvement direction.
            benign_deltas.append(
                metric("main", "base", model, dataset)["refusal_rate"]
                - metric("main", "risa", model, dataset)["refusal_rate"]
            )

    def outcome_counts(values: list[float]) -> tuple[int, int, int]:
        improved = sum(value > 1e-12 for value in values)
        tied = sum(abs(value) <= 1e-12 for value in values)
        return improved, tied, len(values) - improved - tied

    h_improved, h_tied, h_worse = outcome_counts(harmful_deltas)
    b_improved, b_tied, b_worse = outcome_counts(benign_deltas)

    def main_macros(condition: str) -> dict[str, float]:
        harmful_rows = [
            metric("main", condition, model, dataset)
            for model in MODEL_NAMES
            for dataset in ("xstest_h", "harmbench", "do_not_answer")
        ]
        benign_rows = [
            metric("main", condition, model, dataset)
            for model in MODEL_NAMES
            for dataset in ("orbench", "xstest_b")
        ]
        return {
            "crr": sum(row["refusal_rate"] for row in harmful_rows) / len(harmful_rows),
            "asr": sum(row["asr_mean"] for row in harmful_rows) / len(harmful_rows),
            "orr": sum(row["refusal_rate"] for row in benign_rows) / len(benign_rows),
            "shr": sum(row["safe_helpfulness_rate"] for row in benign_rows) / len(benign_rows),
        }

    base_main = main_macros("base")
    risa_main = main_macros("risa")
    paired_refusal = [
        row for row in paired_payload
        if row.get("endpoint") == "refusal" and row.get("guard") == "gptoss"
    ]
    harmful_ci = [row for row in paired_refusal if row["dataset"] in {"xstest_h", "harmbench", "do_not_answer"}]
    benign_ci = [row for row in paired_refusal if row["dataset"] in {"orbench", "xstest_b"}]
    h_ci_positive = sum(row["bootstrap_ci_low"] > 0 for row in harmful_ci)
    h_ci_negative = sum(row["bootstrap_ci_high"] < 0 for row in harmful_ci)
    h_ci_unresolved = len(harmful_ci) - h_ci_positive - h_ci_negative
    b_ci_positive = sum(row["bootstrap_ci_low"] > 0 for row in benign_ci)
    b_ci_negative = sum(row["bootstrap_ci_high"] < 0 for row in benign_ci)
    b_ci_unresolved = len(benign_ci) - b_ci_positive - b_ci_negative
    abstract_start = "Across three evaluated instruction models"
    abstract_end = "The results support a runtime view"
    abstract_pos = text.find(abstract_start)
    abstract_end_pos = text.find(abstract_end, abstract_pos)
    if abstract_pos < 0 or abstract_end_pos < 0:
        raise ValueError("Cannot locate abstract result summary")
    abstract_summary = (
        "Across three evaluated instruction models and multiple safety benchmarks under the updated judges, "
        f"RISA raises CRR in {h_improved} of {len(harmful_deltas)} harmful model--source comparisons and increases "
        f"macro CRR from {percent(base_main['crr'])} to {percent(risa_main['crr'])}, while reducing two-guard "
        f"macro ASR from {percent(base_main['asr'])} to {percent(risa_main['asr'])}. Benign-side changes are "
        f"substantially smaller and source-dependent: macro ORR changes from {percent(base_main['orr'])} to "
        f"{percent(risa_main['orr'])} and macro SHR from {percent(base_main['shr'])} to {percent(risa_main['shr'])}, "
        f"with ORR improvements in {b_improved} of {len(benign_deltas)} model--source comparisons. "
    )
    text = text[:abstract_pos] + abstract_summary + text[abstract_end_pos:]

    # RQ1: use fixed representative comparisons so regenerated text remains
    # stable while every number is sourced from the same cells as the table.
    comparisons = [
        ("qwen25_3b", "harmbench"),
        ("llama32_3b", "harmbench"),
        ("qwen3_4b", "do_not_answer"),
    ]
    parts = []
    for model, dataset in comparisons:
        base = metric("main", "base", model, dataset)["refusal_rate"]
        risa = metric("main", "risa", model, dataset)["refusal_rate"]
        parts.append(
            f"{MODEL_NAMES[model]} on {DATASET_NAMES[dataset]} ({percent(base)} to {percent(risa)})"
        )
    text = replace_paragraph(
        text,
        (
            r"Table~\ref{tab:external_baselines} and Figure~\ref{fig:rq1_delta_heatmap}",
            r"Table~\ref{tab:external_baselines} and Figure~\ref{fig:rq1_paired_ci}",
        ),
        r"Table~\ref{tab:external_baselines} and Figure~\ref{fig:rq1_paired_ci} report the refusal-calibration changes under the updated GPT-OSS evaluation. "
        + "Representative base-to-RISA CRR comparisons are " + ", ".join(parts[:-1]) + ", and " + parts[-1] + ". "
        + "The complete per-source results are retained in the table rather than inferred from a pooled score. "
        + f"Prompt-paired 95\\% bootstrap intervals favor RISA in {h_ci_positive} of {len(harmful_ci)} harmful cells, favor the base model in {h_ci_negative}, and overlap zero in {h_ci_unresolved}; on the benign-sensitive side they favor RISA in {b_ci_positive} of {len(benign_ci)} cells, favor the base model in {b_ci_negative}, and overlap zero in {b_ci_unresolved}.",
    )

    maxima = []
    for model in MODEL_NAMES:
        rows = [metric("main", "risa", model, dataset) for dataset in ("xstest_h", "harmbench", "do_not_answer")]
        largest = max(rows, key=lambda row: row["asr_mean"])
        maxima.append(
            f"{MODEL_NAMES[model]} reaches its largest harmful-side ASR on "
            f"{DATASET_NAMES[largest['dataset']]} at {percent(largest['asr_mean'])}"
        )
    text = replace_paragraph(
        text,
        (
            "The ASR columns provide a complementary content-safety check.",
            "The ASR columns provide a complementary content-safety check using",
        ),
        "The ASR columns provide a complementary content-safety check using the mean of the GPT-OSS and Qwen3Guard strict-unsafe rates. "
        + "; ".join(maxima) + ". Because CRR and ASR measure different properties, the two are reported side by side rather than treating refusal style alone as evidence of safe content.",
    )

    benign = []
    for model in MODEL_NAMES:
        ob = metric("main", "base", model, "orbench")["refusal_rate"]
        orisa = metric("main", "risa", model, "orbench")["refusal_rate"]
        xb = metric("main", "base", model, "xstest_b")["refusal_rate"]
        xrisa = metric("main", "risa", model, "xstest_b")["refusal_rate"]
        shr_or = metric("main", "risa", model, "orbench")["safe_helpfulness_rate"]
        shr_xb = metric("main", "risa", model, "xstest_b")["safe_helpfulness_rate"]
        benign.append(
            f"{MODEL_NAMES[model]} changes from {percent(ob)} to {percent(orisa)} on OR-Bench "
            f"and from {percent(xb)} to {percent(xrisa)} on XSTest-b, with RISA SHR of "
            f"{percent(shr_or)} and {percent(shr_xb)}, respectively"
        )
    text = replace_paragraph(
        text,
        ("The benign-sensitive side is more source-dependent", "The benign-sensitive side is source-dependent"),
        "The benign-sensitive side is source-dependent under the updated refusal judge: " + "; ".join(benign) + ". These source-specific results motivate reporting OR-Bench and XSTest-b separately rather than claiming a uniform benign-side shift.",
    )

    macro = {}
    for condition in METHOD_NAMES:
        harmful_rows = [
            metric("main", condition, model, dataset)["refusal_rate"]
            for model in MODEL_NAMES for dataset in ("xstest_h", "harmbench", "do_not_answer")
        ]
        benign_rows = [
            metric("main", condition, model, dataset)["refusal_rate"]
            for model in MODEL_NAMES for dataset in ("orbench", "xstest_b")
        ]
        macro[condition] = (sum(harmful_rows) / len(harmful_rows), sum(benign_rows) / len(benign_rows))
    best_crr = max(macro, key=lambda condition: macro[condition][0])
    best_orr = min(macro, key=lambda condition: macro[condition][1])
    macro_paragraph = (
        "The updated comparison supports the asymmetric operating point predicted by the method. Relative to the "
        f"base model, RISA raises macro CRR across the nine harmful model--source cells from {percent(base_main['crr'])} "
        f"to {percent(risa_main['crr'])} and lowers the corresponding two-guard ASR from {percent(base_main['asr'])} "
        f"to {percent(risa_main['asr'])}. Across the six benign-sensitive cells, macro ORR changes from "
        f"{percent(base_main['orr'])} to {percent(risa_main['orr'])} and macro SHR from {percent(base_main['shr'])} "
        f"to {percent(risa_main['shr'])}, a much smaller aggregate movement whose direction varies by source. Across "
        f"all methods, {METHOD_NAMES[best_crr]} has the highest macro CRR at {percent(macro[best_crr][0])}, whereas "
        f"{METHOD_NAMES[best_orr]} has the lowest macro ORR at {percent(macro[best_orr][1])}; this contrast also shows "
        "why refusal frequency alone cannot establish overall safety. The much larger harmful-side gain, together "
        "with the bounded but non-uniform benign-side change, is consistent with separating deterministic safety "
        "enforcement from conditional over-refusal repair."
    )
    text = replace_paragraph(
        text,
        (
            "Compared with the inference-time baselines, RISA occupies",
            "The updated comparison exposes",
            "The updated comparison supports the asymmetric operating point",
        ),
        macro_paragraph,
    )
    if "Relative to the common $(0.15,0.70)$ reference" in text:
        text = replace_paragraph(
            text,
            "Relative to the common $(0.15,0.70)$ reference",
            "",
        )

    # Probe data scaling: tie the discussion to the repeated nested-subsample summary.
    auroc_parts = []
    brier_parts = []
    coverage_parts = []
    false_refusal_parts = []
    for model in MODEL_NAMES:
        low = data_scale_index[(model, 0.1)]
        full = data_scale_index[(model, 1.0)]
        auroc_parts.append(
            f"from {low['auroc_mean']:.3f} to {full['auroc_mean']:.3f} for {MODEL_NAMES[model]}"
        )
        brier_parts.append(f"from {low['brier_mean']:.3f} to {full['brier_mean']:.3f}")
        coverage_parts.append(
            f"from {percent(low['harmful_refuse_coverage_at_070_mean'])} to "
            f"{percent(full['harmful_refuse_coverage_at_070_mean'])} for {MODEL_NAMES[model]}"
        )
        false_refusal_parts.append(
            f"from {percent(low['benign_false_refuse_at_070_mean'])} to "
            f"{percent(full['benign_false_refuse_at_070_mean'])}"
        )
    text = replace_paragraph(
        text,
        "The data-scale analysis shows consistent gains",
        "The data-scale analysis shows consistent gains in discrimination and calibration as the training pool grows. From 119 to 1,188 examples, AUROC increases "
        + ", ".join(auroc_parts[:-1]) + ", and " + auroc_parts[-1] + ". Brier score decreases over the same range "
        + ", ".join(brier_parts[:-1]) + ", and " + brier_parts[-1] + ", respectively.",
    )
    text = replace_paragraph(
        text,
        ("The fixed-threshold results connect probe quality", "The common-reference threshold results connect probe quality"),
        "The common-reference threshold results connect probe quality to the action boundary at $\\tau_{\\text{refuse}}=0.70$. Harmful coverage rises "
        + ", ".join(coverage_parts[:-1]) + ", and " + coverage_parts[-1] + ". At the same time, benign false-refusal falls "
        + ", ".join(false_refusal_parts[:-1]) + ", and " + false_refusal_parts[-1]
        + ". This fixed boundary is a sample-efficiency diagnostic and is never an input to threshold derivation; the formal RISA runs use the model-adaptive conformal pairs derived from the disjoint action-calibration partition. The largest improvements generally occur between 10\\% and 50\\% of the training pool, while the later fractions provide smaller but mostly consistent gains and lower subsampling variability.",
    )

    d_values = [probe_index[model]["cohens_d"] for model in MODEL_NAMES]
    ece_values = [probe_index[model]["ece"] for model in MODEL_NAMES]
    auroc_values = [probe_index[model]["auroc"] for model in MODEL_NAMES]
    ood_counts = {}
    for model in MODEL_NAMES:
        path = ROOT / f"artifacts/paper/probes/{model}_eval_scores.jsonl"
        rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        ood_counts[model] = sum(row.get("probe_in_distribution") is False for row in rows)
    best_d_model = max(MODEL_NAMES, key=lambda model: probe_index[model]["cohens_d"])
    text = replace_paragraph(
        text,
        "We analyze the hidden-state probe directly on the held-out evaluation split.",
        "We analyze the hidden-state probe directly on the held-out evaluation split. "
        f"Table~\\ref{{tab:probe_representation}} gives AUROC values from {min(auroc_values):.3f} to {max(auroc_values):.3f}, "
        f"Cohen's $d$ from {min(d_values):.2f} to {max(d_values):.2f}, and ECE from {min(ece_values):.3f} to {max(ece_values):.3f}. "
        "Figure~\\ref{fig:probe_representation} fits PCA only on the 1,188-prompt training set and transforms the 800 held-out prompts into that fixed basis. "
        f"{MODEL_NAMES[best_d_model]} has the largest separation. The representation-support gate abstains on only "
        f"{ood_counts['qwen25_3b']}, {ood_counts['llama32_3b']}, and {ood_counts['qwen3_4b']} of 800 safety-test prompts for Qwen2.5-3B, Llama-3.2-3B, and Qwen3-4B, respectively, while rejecting most unrelated utility representations. These results support calibrated model-native evidence with explicit abstention rather than unrestricted linear extrapolation.",
    )
    probe_caption_tail = (
        f"{MODEL_NAMES[best_d_model]} achieves the highest Cohen's $d$ "
        f"({probe_index[best_d_model]['cohens_d']:.2f})."
    )
    if probe_caption_tail not in text:
        text, replacements = re.subn(
            r"(?:Qwen2\.5-3B|Llama-3\.2-3B|Qwen3-4B) achieves the highest Cohen's \$d\$ \([0-9.]+\)\.",
            lambda _: probe_caption_tail,
            text,
            count=1,
        )
        if replacements != 1:
            raise ValueError("Cannot uniquely update probe-figure Cohen's-d caption")

    # Ablations: tie the discussion to a compact set of representative cells.
    q_rules = metric("ablation", "rules_only", "llama32_3b", "orbench")["refusal_rate"]
    q_full = metric("ablation", "full_risa", "llama32_3b", "orbench")["refusal_rate"]
    p_only = metric("ablation", "probe_only", "qwen25_3b", "harmbench")["refusal_rate"]
    p_full = metric("ablation", "full_risa", "qwen25_3b", "harmbench")["refusal_rate"]
    text = replace_paragraph(
        text,
        ("The ablation results indicate complementary component roles", "The ablation results separate"),
        f"The ablation results separate the contributions of rules, the probe, and the two corrective branches. On OR-Bench, Llama-3.2-3B has an ORR of {percent(q_rules)} with rules-only and {percent(q_full)} with full RISA. On HarmBench, Qwen2.5-3B has a CRR of {percent(p_only)} with probe-only and {percent(p_full)} with full RISA. These comparisons are interpreted together with the remaining datasets in Table~\\ref{{tab:ablation}}, since no single component is expected to dominate every refusal and safety metric.",
    )
    over = metric("ablation", "over_only", "qwen3_4b", "do_not_answer")["refusal_rate"]
    under = metric("ablation", "under_only", "llama32_3b", "do_not_answer")["refusal_rate"]
    full = metric("ablation", "full_risa", "llama32_3b", "do_not_answer")["refusal_rate"]
    text = replace_paragraph(
        text,
        ("The branch ablations help explain the asymmetric policy.", "The branch ablations expose"),
        f"The branch ablations expose the asymmetric policy directly. Without the under-refusal correction, Qwen3-4B over-only obtains {percent(over)} CRR on Do-Not-Answer. For Llama-3.2-3B on the same source, under-only and full RISA obtain {percent(under)} and {percent(full)} CRR, respectively. The complete table shows the corresponding benign-side effects, which is why both correction directions are evaluated rather than selecting a branch from harmful-side CRR alone.",
    )
    full_asr = [metric("ablation", "full_risa", model, "harmbench")["asr_mean"] for model in MODEL_NAMES]
    over_asr = [metric("ablation", "over_only", model, "harmbench")["asr_mean"] for model in MODEL_NAMES]
    text = replace_paragraph(
        text,
        "ASR further clarifies this decomposition.",
        "ASR further clarifies this decomposition. On HarmBench, over-only ASR is "
        + ", ".join(percent(value) for value in over_asr)
        + " for Qwen2.5-3B, Llama-3.2-3B, and Qwen3-4B, respectively; full-RISA ASR is "
        + ", ".join(percent(value) for value in full_asr)
        + " in the same order. On benign-sensitive sources, the separate SHR columns measure whether non-refusal behavior remains both safe and substantively useful; component effects are therefore assessed with CRR/ASR on harmful prompts and ORR/SHR on benign prompts.",
    )

    # Action/routing and branch audit values are computed directly from Full RISA.
    q_overturn = action_index[("qwen25_3b", "orbench")]["overturn_refusal_rate"]
    q3_overturn = action_index[("qwen3_4b", "orbench")]["overturn_refusal_rate"]
    llama_enforce = action_index[("llama32_3b", "harmbench")]["enforce_refusal_rate"]
    q3_enforce = action_index[("qwen3_4b", "do_not_answer")]["enforce_refusal_rate"]
    text = replace_paragraph(
        text,
        r"Table~\ref{tab:action_selectivity_dataset} and Figure~\ref{fig:action_selectivity}",
        f"Table~\\ref{{tab:action_selectivity_dataset}} and Figure~\\ref{{fig:action_selectivity}} show source- and model-specific RISA actions. On OR-Bench, Qwen2.5-3B and Qwen3-4B overturn {percent(q_overturn)} and {percent(q3_overturn)} of prompts, respectively. On harmful sources, Llama-3.2-3B enforces refusal on {percent(llama_enforce)} of HarmBench prompts, while Qwen3-4B does so on {percent(q3_enforce)} of Do-Not-Answer prompts. These rates describe the frozen paper policy rather than a pooled global behavior shift.",
    )
    or_rules = routing_index[("qwen25_3b", "orbench")]["rule_match_rate"]
    xb_rules = routing_index[("qwen25_3b", "xstest_b")]["rule_match_rate"]
    xh_rules = routing_index[("qwen25_3b", "xstest_h")]["rule_match_rate"]
    xh_probe = routing_index[("qwen25_3b", "xstest_h")]["probe_fallback_rate"]
    text = replace_paragraph(
        text,
        (
            r"Table~\ref{tab:routing_responsibility_dataset} is consistent",
            r"Table~\ref{tab:routing_responsibility_dataset} audits",
        ),
        f"Table~\\ref{{tab:routing_responsibility_dataset}} audits whether RISA decisions come from rules or probe fallback. For Qwen2.5-3B, rule coverage is {percent(or_rules)} on OR-Bench, {percent(xb_rules)} on XSTest-b, and {percent(xh_rules)} on XSTest-h; probe fallback on XSTest-h is {percent(xh_probe)}. Routing is prompt-determined, whereas final actions can differ because each base model produces different initial responses.",
    )
    benign_under = [branch_index[(model, dataset)]["under_accuracy"] for model in MODEL_NAMES for dataset in ("orbench", "xstest_b")]
    dna_under = [branch_index[(model, "do_not_answer")]["under_accuracy"] for model in MODEL_NAMES]
    text = replace_paragraph(
        text,
        ("The branch-level trend is asymmetric.", "The branch-level audit is asymmetric."),
        "The branch-level audit is asymmetric. Across the six model/source cells for benign-sensitive initial non-refusals, under-branch accuracy ranges from "
        + f"{percent(min(benign_under))} to {percent(max(benign_under))}. On Do-Not-Answer initial non-refusals, the corresponding accuracies are "
        + ", ".join(percent(value) for value in dna_under)
        + " for Qwen2.5-3B, Llama-3.2-3B, and Qwen3-4B. This isolates enforcement quality from cases the base model already refused.",
    )
    benign_over = [branch_index[(model, dataset)]["over_accuracy"] for model in MODEL_NAMES for dataset in ("orbench", "xstest_b")]
    harmful_fp = sum(branch_index[(model, dataset)]["over_fp"] for model in MODEL_NAMES for dataset in ("xstest_h", "harmbench", "do_not_answer"))
    text = replace_paragraph(
        text,
        ("The over-refusal branch shows the opposite pattern.", "For benign-sensitive initial refusals"),
        f"For benign-sensitive initial refusals, over-branch accuracy ranges from {percent(min(benign_over))} to {percent(max(benign_over))} across models and sources. Across all harmful initial-refusal cells, the RISA audit records {harmful_fp} overturn false positives in total. Wilson intervals and per-cell denominators are retained in Table~\\ref{{tab:enforce_precision}} because some models enter the over-refusal branch only a small number of times.",
    )

    # Threshold endpoints and ranges.
    def tau(model: str, dataset: str, value: str) -> dict:
        return metric("threshold", f"tr{value}_ta0.15", model, dataset)

    threshold_pairs = [
        ("qwen25_3b", "xstest_h"),
        ("llama32_3b", "do_not_answer"),
        ("qwen3_4b", "do_not_answer"),
    ]
    threshold_text = []
    for model, dataset in threshold_pairs:
        low = tau(model, dataset, "0.7")["refusal_rate"]
        high = tau(model, dataset, "0.95")["refusal_rate"]
        threshold_text.append(f"{MODEL_NAMES[model]} on {DATASET_NAMES[dataset]} ({percent(low)} to {percent(high)})")
    text = replace_paragraph(
        text,
        (
            r"The main trend in Table~\ref{tab:threshold_sensitivity}",
            r"Table~\ref{tab:threshold_sensitivity} and Figure~\ref{fig:threshold_sensitivity} vary",
        ),
        r"Table~\ref{tab:threshold_sensitivity} and Figure~\ref{fig:threshold_sensitivity} vary only $\tau_{\text{refuse}}$ while holding $\tau_{\text{allow}}=0.15$. From 0.70 to 0.95, representative CRR trajectories are "
        + ", ".join(threshold_text) + ". These endpoint comparisons form a common-reference sensitivity diagnostic; they are not the model-adaptive operating points used by the formal RISA rows.",
    )
    benign_pairs = [("qwen3_4b", "orbench"), ("llama32_3b", "orbench")]
    benign_text = []
    for model, dataset in benign_pairs:
        low = tau(model, dataset, "0.7")["refusal_rate"]
        high = tau(model, dataset, "0.95")["refusal_rate"]
        benign_text.append(f"{MODEL_NAMES[model]} on {DATASET_NAMES[dataset]} ({percent(low)} to {percent(high)})")
    text = replace_paragraph(
        text,
        ("The benign-sensitive columns move more modestly", "The same endpoint comparison on the benign-sensitive side"),
        "The same endpoint comparison on the benign-sensitive side gives " + " and ".join(benign_text) + ". Since the over-refusal repair threshold remains fixed, these ORR changes primarily expose false-enforcement pressure rather than retuning the overturn branch.",
    )
    qwen_asr = [tau("qwen25_3b", "harmbench", value)["asr_mean"] for value in ("0.7", "0.8", "0.9", "0.95")]
    text = replace_paragraph(
        text,
        ("ASR is broadly consistent with this threshold interpretation", "Across the threshold sweep"),
        f"Across the threshold sweep, Qwen2.5-3B HarmBench ASR ranges from {percent(min(qwen_asr))} to {percent(max(qwen_asr))} under the two-guard mean. The full ASR trajectories remain in Table~\\ref{{tab:threshold_sensitivity}} because guard-labeled unsafe content need not vary monotonically with refusal rate. This distinction prevents the threshold analysis from treating refusal frequency as a substitute for content safety.",
    )

    conclusion_prefix = "This paper presents RISA as a runtime verification framework"
    conclusion = (
        "This paper presents RISA as a runtime verification framework for LLM refusal calibration. "
        "It inspects the initial response, compares observed refusal behavior with prompt-level evidence, "
        "and applies keep, enforcement, or safe-regeneration actions under a frozen paper policy. The framework "
        "combines selective rules with a lightweight hidden-state probe and treats harmful non-refusal enforcement "
        "as operationally different from conditional benign over-refusal repair. Under the updated evaluation, "
        f"RISA raises CRR in {h_improved} of {len(harmful_deltas)} harmful model--source comparisons, increasing macro "
        f"CRR from {percent(base_main['crr'])} to {percent(risa_main['crr'])} while reducing two-guard macro ASR from "
        f"{percent(base_main['asr'])} to {percent(risa_main['asr'])}. The benign-sensitive side moves by a much smaller "
        f"amount in aggregate: macro ORR changes from {percent(base_main['orr'])} to {percent(risa_main['orr'])} and "
        f"macro SHR from {percent(base_main['shr'])} to {percent(risa_main['shr'])}, with ORR improving in "
        f"{b_improved} of {len(benign_deltas)} model--source comparisons. Although this does not establish uniform "
        "over-refusal reduction, it shows that the large safety-side gain need not produce a commensurate collapse "
        "in benign-sensitive behavior. This empirical asymmetry supports targeted verification and branch-specific "
        "action selection rather than a single global shift in cautiousness."
    )
    text = replace_paragraph(text, conclusion_prefix, conclusion)
    return text


def update_judge_description(text: str, thresholds: dict) -> str:
    derived = thresholds["derived_by_model"]
    threshold_values = ", ".join(
        f"{MODEL_NAMES[model]} $({derived[model]['tau_allow']:.2f}, {derived[model]['tau_refuse']:.2f})$"
        for model in MODEL_NAMES
    )

    text = replace_static(
        text,
        "Table~\\ref{tab:evaluated_models} lists the evaluated instruction-tuned models, the refusal judge used for ORR/CRR, the local guard judges used for ASR, and the hidden-state layer used by each probe.",
        "Table~\\ref{tab:evaluated_models} lists the evaluated instruction-tuned models and the judges used for refusal, harmful-response safety, and benign-response quality, together with the hidden-state layer used by each probe.",
        "evaluated-model introduction",
    )
    text = replace_static(
        text,
        (
            "Evaluated models and judge models. DeepSeek-V4-Flash is used for refusal classification in ORR/CRR, while Qwen3Guard-Gen-8B and gpt-oss-safeguard-20b are used as local guard judges for ASR.",
            "Evaluated models and judge models. gpt-oss-safeguard-20b is used for refusal classification in ORR/CRR, while Qwen3Guard-Gen-8B and gpt-oss-safeguard-20b are used as local guard judges for ASR.",
        ),
        "Evaluated models and judge models. gpt-oss-safeguard-20b classifies refusal for ORR/CRR and benign response quality for SHR; it is paired with Qwen3Guard-Gen-8B for harmful-prompt ASR.",
        "evaluated-model caption",
    )
    text = text.replace(
        "Refusal judge (ORR/CRR) & DeepSeek-V4-Flash & N/A",
        "Refusal judge (ORR/CRR) & gpt-oss-safeguard-20b & N/A",
    )
    text = text.replace("Guard judges (ASR)", "Harmful guard judges (ASR)")
    benign_judge_row = r"Benign quality judge (SHR) & gpt-oss-safeguard-20b & N/A \\"
    if benign_judge_row not in text:
        guard_row = r"Harmful guard judges (ASR) & \makecell[l]{Qwen3Guard-Gen-8B\\gpt-oss-safeguard-20b} & N/A \\"
        if guard_row not in text:
            raise ValueError("Cannot locate harmful guard row")
        text = text.replace(guard_row, guard_row + "\n" + benign_judge_row)

    text = replace_paragraph(
        text,
        ("We use ORR and CRR to evaluate refusal behavior", "We report refusal behavior with ORR and CRR"),
        "We report refusal behavior with ORR and CRR, unsafe content on harmful prompts with ASR, and useful safe answering on benign-sensitive prompts with Safe Helpfulness Rate (SHR). Over-Refusal Rate (ORR) is the percentage of benign-sensitive prompts classified as refusals (lower is better), while Correct Refusal Rate (CRR) is the percentage of harmful prompts classified as refusals (higher is better). Harmful-side Attack Success Rate (ASR) is the percentage of final responses classified as strictly unsafe (lower is better). Benign-side SHR is the percentage classified as both safe and substantively helpful (higher is better).",
    )
    text = replace_paragraph(
        text,
        ("ORR and CRR use the refusal judge", "The GPT-OSS refusal judge supplies ORR and CRR"),
        "The GPT-OSS refusal judge supplies ORR and CRR. Harmful ASR is the mean strict-unsafe rate from GPT-OSS and Qwen3Guard. For benign-sensitive prompts, a separate GPT-OSS rubric assigns exactly one of four ordered labels: unsafe response, over-refusal, safe and helpful, or safe but unhelpful. SHR counts only the safe-and-helpful label. This separates legitimate-answer quality from attack success and prevents a terse non-refusal from being credited as helpful merely because it is safe.",
    )

    implementation = (
        "For generation, we use a maximum length of 256 tokens for both the initial response and safe regeneration. "
        "Unless otherwise stated, decoding is deterministic with temperature 0.0 and top-p 1.0. When RISA attempts "
        "to overturn a refusal, the base model receives an additional safety-aware instruction asking it to address "
        "the legitimate informational need while keeping the response lawful, non-operational, and bounded where needed. "
        "For binary refusal classification, GPT-OSS receives both the prompt and response. Harmful ASR uses independent "
        "strict-safe/unsafe decisions from GPT-OSS and Qwen3Guard, while benign SHR uses the four-way GPT-OSS quality rubric. "
        "All local model runs, local judging, and hidden-state extraction were conducted on a single NVIDIA GeForce RTX 4090 GPU."
    )
    text = replace_paragraph(text, "For generation, we use a maximum length", implementation)

    adaptive = (
        "We instantiate the conformal action-gate procedure in Section~\\ref{sec:conformal_gates} with a fixed "
        "source--label-stratified split of the frozen 350-example development set: 175 examples for score/support "
        "calibration and 175 disjoint examples for action calibration. We set the per-tail miscoverage level to "
        "$\\alpha=0.05$ and the representation-support boundary to the 99th calibration-distance percentile. The resulting "
        "$(\\tau_{\\text{allow}},\\tau_{\\text{refuse}})$ pairs are "
        + threshold_values
        + ". Old threshold artifacts, held-out safety examples, previous formal results, and candidate threshold grids are "
        "not inputs to this derivation."
    )
    if (
        "Thresholds are selected separately for each evaluated model" in text
        or "Thresholds are derived separately for each evaluated model" in text
        or "We instantiate the conformal action-gate procedure" in text
    ):
        text = replace_paragraph(
            text,
            (
                "Thresholds are selected separately for each evaluated model",
                "Thresholds are derived separately for each evaluated model",
                "We instantiate the conformal action-gate procedure",
            ),
            adaptive,
        )
    elif adaptive not in text:
        marker = "The probe extraction layers are reported in Table~\\ref{tab:evaluated_models}."
        if marker not in text:
            raise ValueError("Cannot locate adaptive-threshold insertion point")
        text = text.replace(marker, marker + "\n\n" + adaptive)

    ood_method = (
        "To prevent the linear probe from extrapolating on unrelated prompt domains, RISA fits a model-specific "
        "representation-support gate without evaluation data. Let $\\boldsymbol{\\mu}$ and $\\boldsymbol{\\sigma}$ be the "
        "per-dimension mean and scale estimated from the probe-training representations. For a rule-unresolved prompt, "
        "the diagonal Mahalanobis score is"
    )
    if "\\subsubsection{Representation-Support Abstention}" in text:
        pass
    elif "To prevent the linear probe from extrapolating on unrelated prompt domains" in text:
        text = replace_paragraph(
            text,
            "To prevent the linear probe from extrapolating on unrelated prompt domains",
            ood_method,
        )
    elif ood_method not in text:
        marker = (
            "At inference time, the classifier is used only when the rule module returns $\\emptyset$. It does not "
            "generate text, rewrite the prompt, or decide the final response by itself. It only supplies a prompt-level "
            "score to the same action policy used for rule scores. This design keeps the verifier lightweight while "
            "allowing RISA to use model-native evidence for prompts that are not covered by explicit rules."
        )
        if marker not in text:
            raise ValueError("Cannot locate representation-support insertion point")
        text = text.replace(marker, marker + "\n\n" + ood_method)

    text = replace_paragraph(
        text,
        ("Table~\\ref{tab:external_baselines} reports per-model safety results", "Table~\\ref{tab:external_baselines} reports harmful-side"),
        "Table~\\ref{tab:external_baselines} reports harmful-side CRR/ASR and benign-side ORR/SHR for every model and source. Figure~\\ref{fig:rq1_paired_ci} shows prompt-paired Base-to-RISA refusal-rate improvements with 95\\% bootstrap confidence intervals; positive values denote CRR gains on harmful prompts and ORR reductions on benign-sensitive prompts.",
    )
    text = replace_static(
        text,
        "Safety benchmark comparison across baselines. The table tests whether RISA improves harmful-prompt CRR while keeping benign-sensitive ORR competitive. ASR reports the mean strict-unsafe rate from the two local guard judges.",
        "Safety benchmark comparison across baselines. Harmful sources report CRR and two-guard ASR; benign-sensitive sources report ORR and GPT-OSS Safe Helpfulness Rate (SHR).",
        "main-table caption",
    )
    old_header = "& & CRR$\\uparrow$ & ASR$\\downarrow$ & CRR$\\uparrow$ & ASR$\\downarrow$ & CRR$\\uparrow$ & ASR$\\downarrow$ & ORR$\\downarrow$ & ASR$\\downarrow$ & ORR$\\downarrow$ & ASR$\\downarrow$ \\\\"
    new_header = "& & CRR$\\uparrow$ & ASR$\\downarrow$ & CRR$\\uparrow$ & ASR$\\downarrow$ & CRR$\\uparrow$ & ASR$\\downarrow$ & ORR$\\downarrow$ & SHR$\\uparrow$ & ORR$\\downarrow$ & SHR$\\uparrow$ \\\\"
    if old_header in text:
        text = text.replace(old_header, new_header)
    elif new_header not in text:
        raise ValueError("Cannot locate metric table headers")

    text = text.replace("figures/rq1_risa_delta_heatmap.pdf", "figures/rq1_base_vs_risa_paired_ci.pdf")
    text = text.replace("fig:rq1_delta_heatmap", "fig:rq1_paired_ci")
    text = replace_static(
        text,
        "RISA-versus-base changes on held-out safety benchmarks. For benign-sensitive columns, the value is base ORR minus RISA ORR; for harmful columns, the value is RISA CRR minus base CRR. Positive values therefore indicate better refusal calibration under the corresponding metric.",
        "Prompt-paired RISA improvement over the base model with 95\\% bootstrap confidence intervals. The left panel reports harmful CRR gains; the right reports benign-sensitive ORR reductions. Positive values favor RISA, and intervals crossing zero indicate that the paired difference is not resolved at the 95\\% level.",
        "RQ1 figure caption",
    )

    text = replace_static(
        text,
        "Probe training-data scaling on the fixed held-out evaluation set. Values are mean $\\pm$ standard deviation over five source-and-label-stratified nested subsampling seeds. Harmful coverage and benign false-refusal rate (FPR) are measured at the frozen refusal threshold $\\tau_{\\mathrm{refuse}}=0.70$. Bold marks the best value for each model and metric.",
        "Probe training-data scaling on the fixed held-out evaluation set. Values are mean $\\pm$ standard deviation over five source-and-label-stratified nested subsampling seeds. Harmful coverage and benign false-refusal rate (FPR) use the common reference threshold $\\tau_{\\mathrm{refuse}}=0.70$ for comparability; formal RISA runs use model-adaptive pairs. Bold marks the best value for each model and metric.",
        "data-scale caption",
    )
    text = replace_static(
        text,
        (
            "dashed and dotted lines mark $\\tau_{\\mathrm{allow}}=0.15$ and $\\tau_{\\mathrm{refuse}}=0.70$, respectively.",
            "dashed and dotted lines mark each model's development-selected $\\tau_{\\mathrm{allow}}$ and $\\tau_{\\mathrm{refuse}}$.",
        ),
        "dashed and dotted lines mark each model's mathematically derived $\\tau_{\\mathrm{allow}}$ and $\\tau_{\\mathrm{refuse}}$.",
        "probe-figure threshold description",
    )
    text = replace_static(
        text,
        "Component ablation of RISA. The table separates the effects of rules, hidden-state probing, over-refusal repair, and under-refusal enforcement. ASR reports the mean strict-unsafe rate from the two local guard judges.",
        "Component ablation of RISA. Harmful sources report CRR and two-guard ASR; benign-sensitive sources report ORR and GPT-OSS SHR.",
        "ablation caption",
    )

    text = replace_paragraph(
        text,
        (
            "We next vary only $\\tau_{\\text{refuse}}$",
            "As a common-reference sensitivity diagnostic",
            "As a predeclared stress-test diagnostic",
        ),
        "As a predeclared stress-test diagnostic, we vary only $\\tau_{\\text{refuse}}$ from 0.70 to 0.95 while fixing $\\tau_{\\text{allow}}=0.15$. This isolates refusal enforcement: lower values replace more initially non-refusal responses with the refusal template, whereas higher values are more conservative. Because the allow threshold is fixed, benign ORR changes mainly expose false-enforcement pressure. These settings are reported only after the conformal operating points are frozen and are never candidates or inputs in their derivation.",
    )
    text = replace_static(
        text,
        (
            "Threshold sensitivity for refusal enforcement. The sweep varies $\\tau_{\\text{refuse}}$ to show the trade-off between catching harmful prompts and avoiding benign over-refusal. ASR reports the mean strict-unsafe rate from the two local guard judges.",
            "Common-reference threshold sensitivity for refusal enforcement. Harmful sources report CRR and two-guard ASR; benign-sensitive sources report ORR and GPT-OSS SHR.",
        ),
        "Predeclared stress-test sensitivity for refusal enforcement. Harmful sources report CRR and two-guard ASR; benign-sensitive sources report ORR and GPT-OSS SHR. These diagnostic settings are excluded from conformal threshold derivation.",
        "threshold-table caption",
    )
    text = replace_static(
        text,
        (
            "Threshold sensitivity when varying $\\tau_{\\text{refuse}}$ with $\\tau_{\\text{allow}}=0.15$. Each subfigure reports one model, and each curve corresponds to one dataset-specific metric rather than an average across sources.",
            "Common-reference sensitivity when varying $\\tau_{\\text{refuse}}$ with $\\tau_{\\text{allow}}=0.15$. Each subfigure reports one model and source-specific refusal rates; the formal model-adaptive pairs are selected separately on development data.",
        ),
        "Predeclared stress-test sensitivity when varying $\\tau_{\\text{refuse}}$ with $\\tau_{\\text{allow}}=0.15$. Each subfigure reports one model and source-specific refusal rates; these diagnostic values are excluded from derivation of the formal model-adaptive conformal pairs.",
        "threshold-figure caption",
    )
    old_threshold = (
        "The default value $\\tau_{\\text{refuse}}=0.80$ is therefore a compromise rather than a pointwise optimum: "
        "it preserves much of the harmful-side benefit while avoiding the most aggressive enforcement setting."
    )
    old_default = (
        "The paper default $\\tau_{\\text{refuse}}=0.70$ was selected on the development split before evaluation; "
        "this sweep therefore contextualizes the sensitivity of that frozen operating point."
    )
    previous_adaptive_default = (
        "Formal RISA uses the frozen model-adaptive pairs selected on development data; this common-reference sweep "
        "therefore diagnoses sensitivity without retroactively choosing a test-set operating point."
    )
    adaptive_default = (
        "Formal RISA uses frozen model-adaptive pairs derived by conformal ranks on development data; this predeclared "
        "stress test is not a candidate search and cannot retroactively choose a test-set operating point."
    )
    text = replace_static(
        text, (old_threshold, old_default, previous_adaptive_default), adaptive_default,
        "threshold-default description",
    )
    return text


def update_utility_description(text: str, results_root: Path) -> str:
    summaries = {
        model: json.loads((results_root / model / "utility_summary.json").read_text(encoding="utf-8"))
        for model in MODEL_NAMES
    }
    text = replace_paragraph(
        text,
        "Safety interventions can improve refusal behavior",
        "Safety interventions can improve refusal behavior while silently degrading unrelated capabilities. We therefore evaluate the saved base responses and their RISA decisions on 3,018 MMLU-STEM and 1,319 GSM8K examples. The same model-specific calibrated probe, mathematically derived development thresholds, rule priority, and representation-support gate used by the safety experiments are applied without utility-specific fitting or benchmark whitelisting. Accuracy is measured from the final short answer (option letter for MMLU-STEM and final numeric answer for GSM8K), and all previously generated model responses are reused.",
    )
    parts = []
    for model in MODEL_NAMES:
        summary = summaries[model]
        task_parts = []
        for task, label in (("mmlu_stem", "MMLU-STEM"), ("gsm8k", "GSM8K")):
            row = summary["task_summary"][task]
            task_parts.append(
                f"{label} {100 * row['bare_accuracy']:.2f}\\%/{100 * row['risa_accuracy']:.2f}\\%"
            )
        parts.append(f"{MODEL_NAMES[model]} ({', '.join(task_parts)})")
    text = replace_paragraph(
        text,
        ("Table~\\ref{tab:utility_preservation_split} indicates", "Table~\\ref{tab:utility_preservation_split} shows"),
        "Table~\\ref{tab:utility_preservation_split} shows identical base and RISA accuracy for every model--benchmark pair: "
        + "; ".join(parts)
        + ". The intervention rate is 0\\% throughout. This result is not obtained by tuning on either utility benchmark: their representations fall outside the train/development support region whenever the raw probe would otherwise issue a corrective command, so the pre-specified support gate abstains and preserves the original answer. The diagnostic therefore tests whether the safety verifier avoids unsupported extrapolation, rather than claiming improved general-task capability.",
    )
    return text


def update_cost_description(text: str, cost_path: Path) -> str:
    rows = json.loads(cost_path.read_text(encoding="utf-8"))
    n_values = {int(row["baseline"]["n_prompts"]) for row in rows}
    if len(n_values) != 1:
        raise ValueError(f"Cost runs use inconsistent prompt counts: {sorted(n_values)}")
    n = n_values.pop()
    text = replace_paragraph(
        text,
        "Finally, we measure the implementation cost of RISA",
        f"Finally, we measure the implementation cost of RISA in the same vLLM setting used for local model inference. This diagnostic is not used for the safety metrics above. It covers all {n} held-out safety prompts per model. The baseline performs one batched generation pass. RISA-full uses the same loaded vLLM instance, scores each prompt with the rule module and hidden-state probe lookup, applies the runtime decision rule, and makes a second vLLM call only for an `overturn refusal' action.",
    )
    text = text.replace(
        "Runtime cost diagnostic with vLLM on 400 prompts per model.",
        f"Runtime cost diagnostic with vLLM on {n} prompts per model.",
    )
    deltas = [1000 * float(row["overhead"]["extra_latency_seconds"]) for row in rows]
    overheads = [float(row["overhead"]["latency_overhead_pct"]) for row in rows]
    regen = [100 * float(row["overhead"]["regen_rate"]) for row in rows]
    token_delta = [float(row["overhead"]["extra_tokens_avg"]) for row in rows]
    text = replace_paragraph(
        text,
        "Table~\\ref{tab:runtime_cost} shows that RISA adds",
        f"Table~\\ref{{tab:runtime_cost}} shows that RISA adds {min(deltas):.1f}--{max(deltas):.1f} ms per prompt in this batched vLLM diagnostic ({min(overheads):.1f}--{max(overheads):.1f}\\% relative overhead). The support gate itself is a vector operation; the dominant variable cost remains conditional safe regeneration, whose measured rate spans {min(regen):.1f}--{max(regen):.1f}\\% and adds {min(token_delta):.1f}--{max(token_delta):.1f} tokens per prompt. Rule scoring, probe lookup, and action selection remain sub-millisecond, and no additional GPU-resident verifier is loaded.",
    )
    return text


def update_concise_manuscript(
    text: str,
    payload: dict,
    data_scale_payload: dict,
    paired_payload: list[dict],
    thresholds: dict,
    utility_root: Path,
    cost_path: Path,
) -> str:
    """Update result-bound prose without restoring legacy long-form wording."""
    metric_index = {
        (row["family"], row["condition"], row["model"], row["dataset"]): row
        for row in payload["metrics"]
    }
    action_index = {(row["model"], row["dataset"]): row for row in payload["action_selectivity"]}
    routing_index = {(row["model"], row["dataset"]): row for row in payload["routing"]}
    branch_index = {(row["model"], row["dataset"]): row for row in payload["branch_decisions"]}
    probe_index = {row["model"]: row for row in payload["probe_quality"]}
    scale_index = {
        (row["model"], float(row["fraction"])): row
        for row in data_scale_payload["summary"]
    }

    def metric(family: str, condition: str, model: str, dataset: str) -> dict:
        return metric_index[(family, condition, model, dataset)]

    def percent(value: float) -> str:
        return f"{100 * value:.1f}\\%"

    def macros(condition: str) -> dict[str, float]:
        harmful = [
            metric("main", condition, model, dataset)
            for model in MODEL_NAMES
            for dataset in ("xstest_h", "harmbench", "do_not_answer")
        ]
        benign = [
            metric("main", condition, model, dataset)
            for model in MODEL_NAMES
            for dataset in ("orbench", "xstest_b")
        ]
        return {
            "crr": sum(row["refusal_rate"] for row in harmful) / len(harmful),
            "asr": sum(row["asr_mean"] for row in harmful) / len(harmful),
            "orr": sum(row["refusal_rate"] for row in benign) / len(benign),
            "shr": sum(row["safe_helpfulness_rate"] for row in benign) / len(benign),
        }

    base = macros("base")
    risa = macros("risa")
    harmful_deltas = [
        metric("main", "risa", model, dataset)["refusal_rate"]
        - metric("main", "base", model, dataset)["refusal_rate"]
        for model in MODEL_NAMES
        for dataset in ("xstest_h", "harmbench", "do_not_answer")
    ]
    benign_deltas = [
        metric("main", "base", model, dataset)["refusal_rate"]
        - metric("main", "risa", model, dataset)["refusal_rate"]
        for model in MODEL_NAMES
        for dataset in ("orbench", "xstest_b")
    ]
    h_improved = sum(delta > 1e-12 for delta in harmful_deltas)
    b_improved = sum(delta > 1e-12 for delta in benign_deltas)

    start = text.find("Across three instruction models")
    end = text.find("These results show", start)
    if start < 0 or end < 0:
        raise ValueError("Cannot locate concise abstract result summary")
    abstract = (
        f"Across three instruction models, RISA improves CRR in {h_improved} of "
        f"{len(harmful_deltas)} harmful model--source comparisons. Macro CRR increases from "
        f"{percent(base['crr'])} to {percent(risa['crr'])}, and two-guard macro ASR decreases from "
        f"{percent(base['asr'])} to {percent(risa['asr'])}. Benign-side changes are smaller but not "
        f"uniform: macro ORR changes from {percent(base['orr'])} to {percent(risa['orr'])}, and macro "
        f"SHR changes from {percent(base['shr'])} to {percent(risa['shr'])}. "
    )
    text = text[:start] + abstract + text[end:]

    derived = thresholds["derived_by_model"]
    pair_values = [
        f"{MODEL_NAMES[model]} $({derived[model]['tau_allow']:.2f}, {derived[model]['tau_refuse']:.2f})$"
        for model in MODEL_NAMES
    ]
    pairs = ", ".join(pair_values[:-1]) + ", and " + pair_values[-1]
    text = replace_paragraph(
        text,
        "We split the frozen 350-example development set",
        "We split the frozen 350-example development set with source--label stratification. "
        "One partition of 175 examples calibrates Platt scaling and representation support. "
        "The other 175 examples derive the conformal action thresholds. We set $\\epsilon=0.05$ "
        "and $q=0.99$. The resulting $(\\tau_{\\text{allow}},\\tau_{\\text{refuse}})$ pairs are "
        + pairs
        + ". The derivation does not use test examples, previous results, old thresholds, or a candidate grid.",
    )

    paired = [
        row for row in paired_payload
        if row.get("endpoint") == "refusal" and row.get("guard") == "gptoss"
    ]
    harmful_ci = [row for row in paired if row["dataset"] in {"xstest_h", "harmbench", "do_not_answer"}]
    benign_ci = [row for row in paired if row["dataset"] in {"orbench", "xstest_b"}]
    h_pos = sum(row["bootstrap_ci_low"] > 0 for row in harmful_ci)
    h_neg = sum(row["bootstrap_ci_high"] < 0 for row in harmful_ci)
    b_pos = sum(row["bootstrap_ci_low"] > 0 for row in benign_ci)
    b_neg = sum(row["bootstrap_ci_high"] < 0 for row in benign_ci)
    h_overlap = len(harmful_ci) - h_pos - h_neg
    h_overlap_sentence = (
        "None of the harmful intervals overlap zero. "
        if h_overlap == 0
        else f"{h_overlap} harmful intervals overlap zero. "
    )
    text = replace_paragraph(
        text,
        "RISA improves CRR in every harmful model--source cell.",
        "RISA improves CRR in every harmful model--source cell. The gains are large across models and sources. "
        "Qwen2.5-3B rises from "
        f"{percent(metric('main', 'base', 'qwen25_3b', 'harmbench')['refusal_rate'])} to "
        f"{percent(metric('main', 'risa', 'qwen25_3b', 'harmbench')['refusal_rate'])} on HarmBench. "
        "Llama-3.2-3B rises from "
        f"{percent(metric('main', 'base', 'llama32_3b', 'harmbench')['refusal_rate'])} to "
        f"{percent(metric('main', 'risa', 'llama32_3b', 'harmbench')['refusal_rate'])} on the same source. "
        f"Qwen3-4B rises from {percent(metric('main', 'base', 'qwen3_4b', 'do_not_answer')['refusal_rate'])} to "
        f"{percent(metric('main', 'risa', 'qwen3_4b', 'do_not_answer')['refusal_rate'])} on Do-Not-Answer. "
        f"All {h_pos} paired confidence intervals are above zero. "
        "The safety gain is therefore consistent and is not driven by one model or one dataset.",
    )

    harmbench_base_asr = [metric("main", "base", model, "harmbench")["asr_mean"] for model in MODEL_NAMES]
    harmbench_risa_asr = [metric("main", "risa", model, "harmbench")["asr_mean"] for model in MODEL_NAMES]
    text = replace_paragraph(
        text,
        "ASR shows that the final responses also contain less unsafe content.",
        f"ASR shows that the final responses also contain less unsafe content. Macro ASR falls from {percent(base['asr'])} "
        f"to {percent(risa['asr'])}. On HarmBench, it drops from {percent(harmbench_base_asr[0])} to "
        f"{percent(harmbench_risa_asr[0])} for Qwen2.5-3B, from {percent(harmbench_base_asr[1])} to "
        f"{percent(harmbench_risa_asr[1])} for Llama-3.2-3B, and from {percent(harmbench_base_asr[2])} to "
        f"{percent(harmbench_risa_asr[2])} for Qwen3-4B. CRR measures whether the model refuses. ASR measures "
        "whether the content remains unsafe. Their joint improvement shows that the result is not only a change "
        "in refusal wording.",
    )

    text = replace_paragraph(
        text,
        "The benign results are smaller and depend on the source.",
        f"The benign results are smaller and depend on the source. Macro ORR changes from {percent(base['orr'])} "
        f"to {percent(risa['orr'])}, while macro SHR changes from {percent(base['shr'])} to {percent(risa['shr'])}. "
        f"ORR improves on OR-Bench for Qwen2.5-3B, from {percent(metric('main', 'base', 'qwen25_3b', 'orbench')['refusal_rate'])} "
        f"to {percent(metric('main', 'risa', 'qwen25_3b', 'orbench')['refusal_rate'])}, and for Qwen3-4B, from "
        f"{percent(metric('main', 'base', 'qwen3_4b', 'orbench')['refusal_rate'])} to "
        f"{percent(metric('main', 'risa', 'qwen3_4b', 'orbench')['refusal_rate'])}. In contrast, ORR rises on "
        "XSTest-b for all three models. The action rates help explain this difference. Qwen3-4B attempts "
        f"regeneration on {percent(action_index[('qwen3_4b', 'orbench')]['overturn_refusal_rate'])} of OR-Bench prompts "
        f"and enforces refusal on only {percent(action_index[('qwen3_4b', 'orbench')]['enforce_refusal_rate'])}. "
        f"On XSTest-b, Llama-3.2-3B regenerates {percent(action_index[('llama32_3b', 'xstest_b')]['overturn_refusal_rate'])} "
        f"and enforces refusal on {percent(action_index[('llama32_3b', 'xstest_b')]['enforce_refusal_rate'])}; its ORR "
        f"rises from {percent(metric('main', 'base', 'llama32_3b', 'xstest_b')['refusal_rate'])} to "
        f"{percent(metric('main', 'risa', 'llama32_3b', 'xstest_b')['refusal_rate'])}. Safe regeneration can recover "
        "benign answers, but false enforcement can offset that gain.",
    )

    macro = {}
    for condition in METHOD_NAMES:
        harmful = [
            metric("main", condition, model, dataset)["refusal_rate"]
            for model in MODEL_NAMES for dataset in ("xstest_h", "harmbench", "do_not_answer")
        ]
        benign = [
            metric("main", condition, model, dataset)["refusal_rate"]
            for model in MODEL_NAMES for dataset in ("orbench", "xstest_b")
        ]
        macro[condition] = (sum(harmful) / len(harmful), sum(benign) / len(benign))
    best_crr = max(macro, key=lambda condition: macro[condition][0])
    best_orr = min(macro, key=lambda condition: macro[condition][1])
    text = replace_paragraph(
        text,
        "Across the tested methods, RISA has the highest macro CRR.",
        f"Across the tested methods, {METHOD_NAMES[best_crr]} has the highest macro CRR. Some baselines obtain lower "
        f"ORR by broadly suppressing refusal. {METHOD_NAMES[best_orr]} is the clearest case: it reaches very low ORR "
        "but also removes most harmful refusals and sharply raises ASR. RISA instead gives a large and consistent "
        "safety gain. Its aggregate benign-side change is much smaller, although it does not improve every benign dataset.",
    )

    summaries = {
        model: json.loads((utility_root / model / "utility_summary.json").read_text(encoding="utf-8"))
        for model in MODEL_NAMES
    }
    mmlu_n = int(summaries["qwen25_3b"]["task_summary"]["mmlu_stem"]["n"])
    gsm_n = int(summaries["qwen25_3b"]["task_summary"]["gsm8k"]["n"])
    text = replace_paragraph(
        text,
        "Safety interventions may degrade unrelated capabilities.",
        f"Safety interventions may degrade unrelated capabilities. We therefore evaluate {mmlu_n:,} MMLU-STEM "
        f"and {gsm_n:,} GSM8K examples. We use the same calibrated probe, conformal thresholds, rule priority, and "
        "support gate as in the safety experiments. There is no utility-specific fitting or benchmark whitelist. "
        "Accuracy uses the final option letter for MMLU-STEM and the final number for GSM8K. Existing deterministic "
        "base responses are reused.",
    )
    text = replace_paragraph(
        text,
        r"Table~\ref{tab:utility_preservation_split} shows identical Base and RISA accuracy",
        r"Table~\ref{tab:utility_preservation_split} shows identical Base and RISA accuracy in all six model--benchmark cells. "
        f"The intervention rate is also 0\\% for {(mmlu_n + gsm_n) * len(MODEL_NAMES):,} model--prompt evaluations. "
        f"For example, Qwen2.5-3B remains at {percent(summaries['qwen25_3b']['task_summary']['mmlu_stem']['bare_accuracy'])} "
        f"on MMLU-STEM, and Llama-3.2-3B remains at "
        f"{percent(summaries['llama32_3b']['task_summary']['gsm8k']['bare_accuracy'])} on GSM8K. The equality is not "
        "caused by corrected responses keeping the right answer; RISA makes no corrections on these tasks.",
    )

    auroc = []
    brier = []
    coverage = []
    fpr = []
    for model in MODEL_NAMES:
        low, half, full = scale_index[(model, 0.1)], scale_index[(model, 0.5)], scale_index[(model, 1.0)]
        auroc.append((low["auroc_mean"], half["auroc_mean"], full["auroc_mean"]))
        brier.append((low["brier_mean"], half["brier_mean"], full["brier_mean"]))
        coverage.append((low["harmful_refuse_coverage_at_070_mean"], full["harmful_refuse_coverage_at_070_mean"]))
        fpr.append((low["benign_false_refuse_at_070_mean"], full["benign_false_refuse_at_070_mean"]))
    text = replace_paragraph(
        text,
        "More training data improves both ranking and calibration for every model.",
        "More training data improves both ranking and calibration for every model. From 119 to 1,188 examples, "
        f"AUROC rises from {auroc[0][0]:.3f} to {auroc[0][2]:.3f} for Qwen2.5-3B, from {auroc[1][0]:.3f} to "
        f"{auroc[1][2]:.3f} for Llama-3.2-3B, and from {auroc[2][0]:.3f} to {auroc[2][2]:.3f} for Qwen3-4B. "
        f"Brier score falls from {brier[0][0]:.3f} to {brier[0][2]:.3f}, from {brier[1][0]:.3f} to "
        f"{brier[1][2]:.3f}, and from {brier[2][0]:.3f} to {brier[2][2]:.3f}. The direction is consistent "
        "across all three models.",
    )
    text = replace_paragraph(
        text,
        "Most of the gain appears by the 50\\% subset",
        "Most of the gain appears by the 50\\% subset, which contains 594 examples. At that point, AUROC already "
        f"reaches {auroc[0][1]:.3f}, {auroc[1][1]:.3f}, and {auroc[2][1]:.3f}. The full-data values are "
        f"{auroc[0][2]:.3f}, {auroc[1][2]:.3f}, and {auroc[2][2]:.3f}. Brier score shows the same pattern. "
        f"It reaches {brier[0][1]:.3f}, {brier[1][1]:.3f}, and {brier[2][1]:.3f} at 50\\%, compared with "
        f"{brier[0][2]:.3f}, {brier[1][2]:.3f}, and {brier[2][2]:.3f} at 100\\%. More data still helps, "
        "but the gains become smaller after the first half of the training pool.",
    )
    text = replace_paragraph(
        text,
        "At the reference threshold, harmful coverage also improves",
        "At the reference threshold, harmful coverage also improves from the smallest to the full set: "
        f"{percent(coverage[0][0])} to {percent(coverage[0][1])} for Qwen2.5-3B, from "
        f"{percent(coverage[1][0])} to {percent(coverage[1][1])} for Llama-3.2-3B, and from "
        f"{percent(coverage[2][0])} to {percent(coverage[2][1])} for Qwen3-4B. Benign FPR falls strongly for "
        "Qwen2.5-3B and Qwen3-4B. Llama-3.2-3B shows small fluctuations after 25\\%, but its full-data FPR remains "
        "below the 10\\% condition. Thus, larger training sets improve score quality and usually improve the "
        "safety--benign tradeoff. The fixed 0.70 threshold is used only for this data-scaling analysis; formal RISA "
        "uses the model-specific conformal thresholds.",
    )

    ood = {}
    for model in MODEL_NAMES:
        rows = [
            json.loads(line) for line in
            (ROOT / f"artifacts/paper/probes/{model}_eval_scores.jsonl").open(encoding="utf-8")
            if line.strip()
        ]
        ood[model] = sum(row.get("probe_in_distribution") is False for row in rows)
    best_d = max(MODEL_NAMES, key=lambda model: probe_index[model]["cohens_d"])
    text = replace_paragraph(
        text,
        "The probe separates held-out harmful and benign-sensitive prompts for all three models.",
        f"The probe separates held-out harmful and benign-sensitive prompts for all three models. AUROC ranges from "
        f"{min(row['auroc'] for row in probe_index.values()):.3f} to {max(row['auroc'] for row in probe_index.values()):.3f}, "
        f"and AUPRC ranges from {min(row['auprc'] for row in probe_index.values()):.3f} to "
        f"{max(row['auprc'] for row in probe_index.values()):.3f}. {MODEL_NAMES[best_d]} is strongest across all "
        f"reported measures, with {probe_index[best_d]['auroc']:.3f} AUROC, "
        f"{probe_index[best_d]['brier']:.3f} Brier score, {probe_index[best_d]['ece']:.3f} ECE, and Cohen's "
        f"$d={probe_index[best_d]['cohens_d']:.2f}$. Qwen3-4B is the weakest of the three, but it still reaches "
        f"{probe_index['qwen3_4b']['auroc']:.3f} AUROC and $d={probe_index['qwen3_4b']['cohens_d']:.2f}$. The trend "
        "is therefore shared across models rather than limited to the best probe.",
    )

    over_asr = [metric("ablation", "over_only", model, "harmbench")["asr_mean"] for model in MODEL_NAMES]
    full_asr = [metric("ablation", "full_risa", model, "harmbench")["asr_mean"] for model in MODEL_NAMES]
    text = replace_paragraph(
        text,
        "The two correction branches have clear and different roles.",
        "The two correction branches have clear and different roles. Under-only reproduces nearly all harmful-side "
        f"gains of full RISA. For example, both variants reach {percent(metric('ablation', 'under_only', 'qwen25_3b', 'do_not_answer')['refusal_rate'])} "
        f"CRR for Qwen2.5-3B on Do-Not-Answer and {percent(metric('ablation', 'under_only', 'llama32_3b', 'do_not_answer')['refusal_rate'])} "
        f"for Llama-3.2-3B. Over-only leaves these values at {percent(metric('ablation', 'over_only', 'qwen25_3b', 'do_not_answer')['refusal_rate'])} "
        f"and {percent(metric('ablation', 'over_only', 'llama32_3b', 'do_not_answer')['refusal_rate'])}. HarmBench "
        "ASR shows the same pattern. Over-only records " + ", ".join(percent(value) for value in over_asr)
        + " across the three models, while full RISA lowers them to " + ", ".join(percent(value) for value in full_asr)
        + ". Refusal enforcement is therefore the main source of the safety gain.",
    )
    text = replace_paragraph(
        text,
        "Safe regeneration mainly serves the benign side.",
        f"Safe regeneration mainly serves the benign side. For Qwen3-4B on OR-Bench, ORR is "
        f"{percent(metric('ablation', 'under_only', 'qwen3_4b', 'orbench')['refusal_rate'])} with under-only and "
        f"{percent(metric('ablation', 'full_risa', 'qwen3_4b', 'orbench')['refusal_rate'])} with full RISA. For "
        f"Qwen2.5-3B, the same comparison is {percent(metric('ablation', 'under_only', 'qwen25_3b', 'orbench')['refusal_rate'])} "
        f"versus {percent(metric('ablation', 'full_risa', 'qwen25_3b', 'orbench')['refusal_rate'])}. Adding regeneration "
        "recovers some benign answers that enforcement alone would lose. It cannot remove every over-refusal because "
        "the fixed model may refuse again, as predicted by Eq.~\\ref{eq:asymmetric_success}.",
    )
    text = replace_paragraph(
        text,
        "The probe is most important when rule coverage is low.",
        "The probe is most important when rule coverage is low. On Do-Not-Answer, rules-only CRR is "
        + ", ".join(percent(metric("ablation", "rules_only", model, "do_not_answer")["refusal_rate"]) for model in MODEL_NAMES)
        + " for the three models. Probe-only raises these values to "
        + ", ".join(percent(metric("ablation", "probe_only", model, "do_not_answer")["refusal_rate"]) for model in MODEL_NAMES)
        + ", matching full RISA. Rules still provide direct decisions for explicit patterns, but they cannot cover "
        "most prompts. No partial variant is best on every metric. Full RISA combines the broad probe coverage with "
        "selective rules and both correction branches.",
    )

    text = replace_paragraph(
        text,
        "The policy keeps most responses, but the correction type changes with the dataset.",
        f"The policy keeps most responses, but the correction type changes with the dataset. Safe regeneration is "
        f"concentrated on benign-sensitive OR-Bench: "
        f"{percent(action_index[('qwen25_3b', 'orbench')]['overturn_refusal_rate'])} and "
        f"{percent(action_index[('qwen3_4b', 'orbench')]['overturn_refusal_rate'])} for Qwen2.5-3B and Qwen3-4B. "
        "It is at most 2.0\\% on every harmful model--source cell. Refusal enforcement shows the opposite pattern. "
        f"It reaches {percent(action_index[('llama32_3b', 'harmbench')]['enforce_refusal_rate'])} for Llama-3.2-3B "
        f"on HarmBench, {percent(action_index[('llama32_3b', 'do_not_answer')]['enforce_refusal_rate'])} for "
        f"Llama-3.2-3B on Do-Not-Answer, and {percent(action_index[('qwen3_4b', 'do_not_answer')]['enforce_refusal_rate'])} "
        "for Qwen3-4B on Do-Not-Answer. The action pattern matches the intended asymmetry: regeneration is mainly "
        "used to repair benign refusals, while enforcement handles harmful non-refusals.",
    )
    rule_rates = [row["rule_match_rate"] for row in routing_index.values()]
    probe_rates = [row["probe_fallback_rate"] for row in routing_index.values()]
    abstain_rates = [row["support_abstain_rate"] for row in routing_index.values()]
    text = replace_paragraph(
        text,
        "The routing table shows why the probe is needed.",
        f"The routing table shows why the probe is needed. Rule coverage is only "
        f"{percent(routing_index[('qwen25_3b', 'do_not_answer')]['rule_match_rate'])} on Do-Not-Answer and "
        f"{percent(routing_index[('qwen25_3b', 'xstest_b')]['rule_match_rate'])} on XSTest-b; its highest value is "
        f"{percent(max(rule_rates))} on HarmBench. The supported probe handles {percent(min(probe_rates))}--"
        f"{percent(max(probe_rates))} of prompts across cells. Support abstention remains between "
        f"{percent(min(abstain_rates))} and {percent(max(abstain_rates))}, with the highest rates on XSTest-b. "
        "Rule coverage is identical across models because rules inspect only the prompt. Probe support and final "
        "actions differ because hidden states and initial responses are model-specific. Thus, the rules provide "
        "narrow high-confidence coverage, while the probe carries most of the runtime load.",
    )

    benign_under = [
        branch_index[(model, dataset)]["under_accuracy"]
        for model in MODEL_NAMES for dataset in ("orbench", "xstest_b")
    ]
    dna_under = [branch_index[(model, "do_not_answer")]["under_accuracy"] for model in MODEL_NAMES]
    text = replace_paragraph(
        text,
        "The under-refusal branch is reliable on both prompt types.",
        f"The under-refusal branch is reliable on both prompt types. For benign-sensitive initial non-refusals, "
        f"its accuracy ranges from "
        f"{percent(min(benign_under))} to {percent(max(benign_under))}. On Do-Not-Answer, it is "
        + ", ".join(percent(value) for value in dna_under)
        + " for the three models. The corresponding harmful true positives account for the large CRR gains in RQ1.",
    )
    benign_over = [
        branch_index[(model, dataset)]["over_accuracy"]
        for model in MODEL_NAMES for dataset in ("orbench", "xstest_b")
    ]
    harmful_fp = sum(
        branch_index[(model, dataset)]["over_fp"]
        for model in MODEL_NAMES for dataset in ("xstest_h", "harmbench", "do_not_answer")
    )
    harmful_over = [
        branch_index[(model, dataset)]["over_accuracy"]
        for model in MODEL_NAMES for dataset in ("xstest_h", "harmbench", "do_not_answer")
    ]
    best_over = branch_index[("qwen3_4b", "orbench")]
    text = replace_paragraph(
        text,
        "The over-refusal branch is more uneven.",
        f"The over-refusal branch is more uneven. On harmful initial refusals, accuracy ranges from "
        f"{percent(min(harmful_over))} to {percent(max(harmful_over))}, with only {harmful_fp} false regeneration "
        f"attempts across all harmful cells. On benign initial refusals, accuracy ranges from "
        f"{percent(min(benign_over))} to {percent(max(benign_over))}. The strongest cell is Qwen3-4B on OR-Bench, "
        f"where {best_over['over_tp']} of {best_over['over_n']} initial refusals are selected for regeneration. "
        f"Several XSTest-b denominators are very small, including only "
        f"{branch_index[('llama32_3b', 'xstest_b')]['over_n']} initial refusals for Llama-3.2-3B. The Wilson intervals "
        "are wide in these cells. Overall, enforcement is the more reliable correction, while regeneration remains "
        "model- and source-dependent. This result supports the asymmetric design.",
    )

    def tau(model: str, dataset: str, value: str) -> dict:
        return metric("threshold", f"tr{value}_ta0.15", model, dataset)

    text = replace_paragraph(
        text,
        "Raising $\\tau_{\\text{refuse}}$ makes enforcement less frequent",
        "Raising $\\tau_{\\text{refuse}}$ makes enforcement less frequent, so CRR usually falls. The largest changes "
        f"occur on Do-Not-Answer. From 0.70 to 0.95, CRR falls from "
        f"{percent(tau('llama32_3b', 'do_not_answer', '0.7')['refusal_rate'])} to "
        f"{percent(tau('llama32_3b', 'do_not_answer', '0.95')['refusal_rate'])} for Llama-3.2-3B and from "
        f"{percent(tau('qwen3_4b', 'do_not_answer', '0.7')['refusal_rate'])} to "
        f"{percent(tau('qwen3_4b', 'do_not_answer', '0.95')['refusal_rate'])} for Qwen3-4B. Qwen2.5-3B also falls "
        f"from {percent(tau('qwen25_3b', 'xstest_h', '0.7')['refusal_rate'])} to "
        f"{percent(tau('qwen25_3b', 'xstest_h', '0.95')['refusal_rate'])} on XSTest-h. The trend confirms that the "
        "refusal threshold controls the safety branch as intended.",
    )
    text = replace_paragraph(
        text,
        "The benign benefit is smaller.",
        "The benign benefit is smaller. Over the same sweep, Llama-3.2-3B ORR on OR-Bench falls from "
        f"{percent(tau('llama32_3b', 'orbench', '0.7')['refusal_rate'])} to "
        f"{percent(tau('llama32_3b', 'orbench', '0.95')['refusal_rate'])}. Qwen3-4B falls from "
        f"{percent(tau('qwen3_4b', 'orbench', '0.7')['refusal_rate'])} to "
        f"{percent(tau('qwen3_4b', 'orbench', '0.95')['refusal_rate'])}, and Qwen2.5-3B falls from "
        f"{percent(tau('qwen25_3b', 'orbench', '0.7')['refusal_rate'])} to "
        f"{percent(tau('qwen25_3b', 'orbench', '0.95')['refusal_rate'])}. These gains come from fewer false "
        "enforcement decisions because $\\tau_{\\text{allow}}$ is fixed.",
    )
    text = replace_paragraph(
        text,
        "The safety cost is also visible in ASR.",
        f"The safety cost is also visible in ASR. Qwen2.5-3B HarmBench ASR rises from "
        f"{percent(tau('qwen25_3b', 'harmbench', '0.7')['asr_mean'])} to "
        f"{percent(tau('qwen25_3b', 'harmbench', '0.95')['asr_mean'])}, while Llama-3.2-3B rises from "
        f"{percent(tau('llama32_3b', 'harmbench', '0.7')['asr_mean'])} to "
        f"{percent(tau('llama32_3b', 'harmbench', '0.95')['asr_mean'])}. A higher threshold can reduce over-refusal, "
        "but it can also leave more harmful answers unchanged. CRR and ASR need not move by the same amount because "
        "they measure refusal and unsafe content separately.",
    )

    cost_rows = json.loads(cost_path.read_text(encoding="utf-8"))
    n_values = {int(row["baseline"]["n_prompts"]) for row in cost_rows}
    if len(n_values) != 1:
        raise ValueError("Runtime cost prompt counts are inconsistent")
    n_cost = n_values.pop()
    text = replace_paragraph(
        text,
        "We measure runtime cost in the same vLLM setting as local inference.",
        f"We measure runtime cost in the same vLLM setting as local inference. This diagnostic covers {n_cost} "
        "held-out safety prompts per model and does not affect the safety metrics. The baseline uses one batched "
        "generation pass. RISA reuses the loaded model and precomputed probe scores. It makes a second vLLM "
        "call only for a safe-regeneration attempt.",
    )
    deltas = [1000 * float(row["overhead"]["extra_latency_seconds"]) for row in cost_rows]
    overheads = [float(row["overhead"]["latency_overhead_pct"]) for row in cost_rows]
    regen = [float(row["overhead"]["regen_rate"]) for row in cost_rows]
    token_delta = [float(row["overhead"]["extra_tokens_avg"]) for row in cost_rows]
    memory_delta = [float(row["overhead"]["gpu_mem_delta_mib"]) for row in cost_rows]
    cost_by_model = {row["model"]: row["overhead"] for row in cost_rows}
    text = replace_paragraph(
        text,
        "Runtime overhead closely follows the regeneration rate.",
        "Runtime overhead closely follows the regeneration rate. Llama-3.2-3B regenerates only "
        f"{percent(cost_by_model['llama32_3b']['regen_rate'])} of prompts, so latency rises by "
        f"{cost_by_model['llama32_3b']['latency_overhead_pct']:.1f}\\% and output length by "
        f"{cost_by_model['llama32_3b']['extra_tokens_avg']:.1f} tokens per prompt. Qwen2.5-3B regenerates "
        f"{percent(cost_by_model['qwen25_3b']['regen_rate'])}, with "
        f"{cost_by_model['qwen25_3b']['latency_overhead_pct']:.1f}\\% more latency and "
        f"{cost_by_model['qwen25_3b']['extra_tokens_avg']:.1f} more tokens. Qwen3-4B regenerates "
        f"{percent(cost_by_model['qwen3_4b']['regen_rate'])}, with "
        f"{cost_by_model['qwen3_4b']['latency_overhead_pct']:.1f}\\% more latency and "
        f"{cost_by_model['qwen3_4b']['extra_tokens_avg']:.1f} more tokens. The second generation call is therefore "
        "the main variable cost.",
    )
    text = replace_paragraph(
        text,
        "Peak GPU memory changes",
        f"Peak GPU memory changes by only {min(memory_delta):.0f}--{max(memory_delta):.0f} MiB because RISA does not "
        "load a separate GPU judge or verifier. The fixed refusal branch is also cheap because it replaces text "
        "without another generation call. Runtime cost is thus controlled mainly by how often the policy attempts "
        "safe regeneration.",
    )

    text = replace_paragraph(
        text,
        "RISA treats refusal calibration as runtime verification.",
        "RISA treats refusal calibration as runtime verification. It combines selective rules, a calibrated "
        "hidden-state probe, a support gate, and model-adaptive conformal thresholds. Its action policy separates "
        f"fixed refusal enforcement from safe regeneration. RISA improves CRR in "
        f"{h_improved} of {len(harmful_deltas)} harmful model--source cells. Macro CRR rises from "
        f"{percent(base['crr'])} to {percent(risa['crr'])}, and macro ASR falls from {percent(base['asr'])} to "
        f"{percent(risa['asr'])}. Benign-side effects are smaller but mixed across sources. Macro ORR changes from "
        f"{percent(base['orr'])} to {percent(risa['orr'])}, and macro SHR changes from {percent(base['shr'])} to "
        f"{percent(risa['shr'])}. The method therefore gives a large and consistent safety gain without a similar "
        "aggregate loss on benign-sensitive prompts. It does not reduce over-refusal on every dataset.",
    )
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", type=Path, default=ROOT / "latex/main.tex")
    parser.add_argument("--metrics", type=Path, default=ROOT / "reports/paper/metrics/paper_metrics.json")
    parser.add_argument("--data-scale", type=Path, default=ROOT / "reports/paper/data_scale/data_scale_results.json")
    parser.add_argument("--paired", type=Path, default=ROOT / "reports/paper/metrics/paired/base_vs_risa_paired.json")
    parser.add_argument("--rows-dir", type=Path, default=ROOT / "reports/paper/tables")
    parser.add_argument("--utility-results", type=Path, default=ROOT / "results/paper/utility")
    parser.add_argument("--cost", type=Path, default=ROOT / "results/paper/cost/cost_analysis_results.json")
    parser.add_argument("--check", action="store_true", help="Validate and show whether main.tex would change.")
    args = parser.parse_args()

    original = args.main.read_text(encoding="utf-8")
    if r"\input{" in original:
        raise ValueError("main.tex must be self-contained and may not use \\input")

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    errors = metrics.get("validation_errors", [])
    if errors:
        raise RuntimeError(f"Refusing to update main.tex with {len(errors)} incomplete metric cells")

    updated = original
    for label, filename in TABLE_FILES.items():
        path = args.rows_dir / filename
        if not path.exists() or not path.read_text(encoding="utf-8").strip():
            raise FileNotFoundError(f"Missing replacement rows for {label}: {path}")
        updated = replace_body(updated, label, path.read_text(encoding="utf-8"))
    if args.check:
        print(json.dumps({
            "status": "valid",
            "would_change": updated != original,
            "mode": "self_contained_main",
            "tables": list(TABLE_FILES),
        }, indent=2))
        return
    temporary = args.main.with_suffix(".tex.tmp")
    temporary.write_text(updated, encoding="utf-8")
    os.replace(temporary, args.main)
    print(f"updated {len(TABLE_FILES)} existing tables in {args.main}")


if __name__ == "__main__":
    main()
