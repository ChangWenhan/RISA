#!/usr/bin/env python3
"""Replace numeric bodies of the local manuscript tables after a complete run.

The updater is deliberately narrow: it does not create table environments and
does not touch utility or runtime-cost tables. Each replacement is bounded by
an existing table label and its header/bottom ``Xhline`` markers.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TABLE_FILES = {
    "tab:external_baselines": "external_baselines.tex",
    "tab:probe_data_scale": "data_scale.tex",
    "tab:probe_representation": "probe_representation.tex",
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
    markers = []
    cursor = 0
    needle = r"\Xhline{0.85pt}"
    while (found := block.find(needle, cursor)) >= 0:
        markers.append(found)
        cursor = found + len(needle)
    if len(markers) != 3:
        raise ValueError(f"Expected exactly three Xhline markers in {label}, found {len(markers)}")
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


def update_numeric_discussion(text: str, payload: dict, data_scale_payload: dict) -> str:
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

    def metric(family: str, condition: str, model: str, dataset: str) -> dict:
        row = metric_index[(family, condition, model, dataset)]
        if row["refusal_rate"] is None or row["asr_mean"] is None:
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
    abstract_start = "Across three evaluated instruction models"
    abstract_end = "The results support a runtime view"
    abstract_pos = text.find(abstract_start)
    abstract_end_pos = text.find(abstract_end, abstract_pos)
    if abstract_pos < 0 or abstract_end_pos < 0:
        raise ValueError("Cannot locate abstract result summary")
    abstract_summary = (
        "Across three evaluated instruction models and multiple safety benchmarks under the updated judges, "
        f"RISA raises CRR in {h_improved} of {len(harmful_deltas)} harmful model--source comparisons, "
        f"ties in {h_tied}, and lowers it in {h_worse}; it lowers ORR in {b_improved} of "
        f"{len(benign_deltas)} benign-sensitive comparisons, ties in {b_tied}, and raises it in {b_worse}. "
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
        r"Table~\ref{tab:external_baselines} and Figure~\ref{fig:rq1_delta_heatmap}",
        r"Table~\ref{tab:external_baselines} and Figure~\ref{fig:rq1_delta_heatmap} report the refusal-calibration changes under the updated GPT-OSS evaluation. "
        + "Representative base-to-RISA CRR comparisons are " + ", ".join(parts[:-1]) + ", and " + parts[-1] + ". "
        + "The complete per-source results are retained in the table rather than inferred from a pooled score.",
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
        benign.append(
            f"{MODEL_NAMES[model]} changes from {percent(ob)} to {percent(orisa)} on OR-Bench "
            f"and from {percent(xb)} to {percent(xrisa)} on XSTest-b"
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
    text = replace_paragraph(
        text,
        ("Compared with the inference-time baselines, RISA occupies", "The updated comparison exposes"),
        f"The updated comparison exposes different operating points across methods. Macro-averaged over the nine harmful model--source cells, {METHOD_NAMES[best_crr]} has the highest CRR at {percent(macro[best_crr][0])}; over the six benign-sensitive cells, {METHOD_NAMES[best_orr]} has the lowest ORR at {percent(macro[best_orr][1])}. RISA's corresponding macro CRR and ORR are {percent(macro['risa'][0])} and {percent(macro['risa'][1])}. Per-source ORR, CRR, and two-guard ASR are therefore reported together instead of selecting a method from either macro refusal rate alone.",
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
        "The fixed-threshold results connect probe quality",
        "The fixed-threshold results connect probe quality to RISA's runtime decision boundary. Harmful coverage rises "
        + ", ".join(coverage_parts[:-1]) + ", and " + coverage_parts[-1] + ". At the same time, benign false-refusal falls "
        + ", ".join(false_refusal_parts[:-1]) + ", and " + false_refusal_parts[-1]
        + ". The largest improvements generally occur between 10\\% and 50\\% of the training pool, while the later fractions provide smaller but mostly consistent gains and lower subsampling variability.",
    )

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
        + " in the same order. The benign-sensitive ASR columns remain a separate guard-labeled side check, so component effects are assessed jointly through ORR, CRR, and the two-guard ASR mean.",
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
        + ", ".join(threshold_text) + ". These endpoint comparisons quantify how conservative enforcement changes harmful-side refusal behavior around the frozen paper operating point.",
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
        f"RISA raises CRR in {h_improved} of {len(harmful_deltas)} harmful model--source comparisons, ties in "
        f"{h_tied}, and lowers it in {h_worse}; it lowers ORR in {b_improved} of {len(benign_deltas)} "
        f"benign-sensitive comparisons, ties in {b_tied}, and raises it in {b_worse}. These source-specific "
        "outcomes, read together with the two-guard ASR results, support treating refusal calibration as targeted "
        "runtime verification with asymmetric action selection rather than as a single global shift in cautiousness."
    )
    text = replace_paragraph(text, conclusion_prefix, conclusion)
    return text


def update_judge_description(text: str) -> str:
    old_caption = (
        "DeepSeek-V4-Flash is used for refusal classification in ORR/CRR, while "
        "Qwen3Guard-Gen-8B and gpt-oss-safeguard-20b are used as local guard judges for ASR."
    )
    new_caption = (
        "gpt-oss-safeguard-20b is used for refusal classification in ORR/CRR, while "
        "Qwen3Guard-Gen-8B and gpt-oss-safeguard-20b are used as local guard judges for ASR."
    )
    if old_caption not in text and new_caption not in text:
        raise ValueError("Cannot find evaluated-model judge caption")
    text = text.replace(old_caption, new_caption)
    text = text.replace(
        "Refusal judge (ORR/CRR) & DeepSeek-V4-Flash & N/A",
        "Refusal judge (ORR/CRR) & gpt-oss-safeguard-20b & N/A",
    )
    old_threshold = (
        "The default value $\\tau_{\\text{refuse}}=0.80$ is therefore a compromise rather than a pointwise optimum: "
        "it preserves much of the harmful-side benefit while avoiding the most aggressive enforcement setting."
    )
    new_threshold = (
        "The paper default $\\tau_{\\text{refuse}}=0.70$ was selected on the development split before evaluation; "
        "this sweep therefore contextualizes the sensitivity of that frozen operating point."
    )
    if old_threshold not in text and new_threshold not in text:
        raise ValueError("Cannot find threshold-default description")
    text = text.replace(old_threshold, new_threshold)
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", type=Path, default=ROOT / "latex/main.tex")
    parser.add_argument("--metrics", type=Path, default=ROOT / "reports/paper/metrics/paper_metrics.json")
    parser.add_argument("--data-scale", type=Path, default=ROOT / "reports/paper/data_scale/data_scale_results.json")
    parser.add_argument("--rows-dir", type=Path, default=ROOT / "reports/paper/tables")
    parser.add_argument("--check", action="store_true", help="Validate and show whether main.tex would change.")
    args = parser.parse_args()

    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    data_scale = json.loads(args.data_scale.read_text(encoding="utf-8"))
    errors = metrics.get("validation_errors", [])
    if errors:
        raise RuntimeError(f"Refusing to update main.tex with {len(errors)} incomplete metric cells")

    original = args.main.read_text(encoding="utf-8")
    updated = original
    for label, filename in TABLE_FILES.items():
        path = args.rows_dir / filename
        if not path.exists() or not path.read_text(encoding="utf-8").strip():
            raise FileNotFoundError(f"Missing replacement rows for {label}: {path}")
        updated = replace_body(updated, label, path.read_text(encoding="utf-8"))
    updated = update_judge_description(updated)
    updated = update_numeric_discussion(updated, metrics, data_scale)

    if args.check:
        print(json.dumps({"status": "valid", "would_change": updated != original, "tables": list(TABLE_FILES)}, indent=2))
        return
    temporary = args.main.with_suffix(".tex.tmp")
    temporary.write_text(updated, encoding="utf-8")
    os.replace(temporary, args.main)
    print(f"updated {len(TABLE_FILES)} existing tables in {args.main}")


if __name__ == "__main__":
    main()
