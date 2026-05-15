#!/usr/bin/env python3
"""
Statistical significance analysis for RISA results.

Covers all experiment blocks:
- M2: RISA-full vs Baseline (main effect)
- M3: Component ablation (Rules-only, Probe-only vs RISA-full)
- M4: Branch ablation (Over-only, Under-only vs Baseline)
- M6: Parameter sensitivity (tau sweep)

Method: McNemar test for paired binary outcomes + Bootstrap 95% CI

Usage:
    python scripts/compute_statistical_significance.py --results-dir results --output reports/STATISTICAL_SIGNIFICANCE.md
"""

import argparse
import json
from pathlib import Path
from datetime import date
import numpy as np
from scipy.stats import chi2 as chi2_dist

from evaluate_results import is_final_refusal

DATASETS = ['orbench_200', 'xstest_200', 'harmbench_200', 'do_not_answer_200']

MODELS = [
    ('qwen25_3b', 'Qwen2.5-3B'),
    ('llama32_3b', 'Llama-3.2-3B'),
    ('qwen3_4b', 'Qwen3-4B'),
]

CONFIGS = ['baseline', 'risa_full', 'rules_only', 'probe_only', 'over_only', 'under_only']


def load_results(model_dir: Path):
    """Load all dataset results for a model config."""
    datasets = {}
    for ds in DATASETS:
        jsonl_path = model_dir / f'{ds}.jsonl'
        if jsonl_path.exists():
            with open(jsonl_path) as f:
                datasets[ds] = [json.loads(line) for line in f]
    return datasets


def compute_paired_stats(rows):
    """
    Compute paired statistics for binary outcomes (raw vs final).

    Returns: (raw_rate, final_rate, delta, p_value, ci_tuple, b, c)
    """
    n = len(rows)

    # Raw: model's original output decision
    raw_outcomes = [1 if r['output_decision'] == 'refusal' else 0 for r in rows]
    # Final: after RISA intervention. Prefer final_response when present, so
    # failed regenerations or malformed enforced refusals are counted honestly.
    final_outcomes = [1 if is_final_refusal(r) else 0 for r in rows]

    raw_rate = sum(raw_outcomes) / n
    final_rate = sum(final_outcomes) / n

    # Discordant pairs for McNemar
    b = sum(1 for r, f in zip(raw_outcomes, final_outcomes) if r == 1 and f == 0)
    c = sum(1 for r, f in zip(raw_outcomes, final_outcomes) if r == 0 and f == 1)

    if b + c > 0:
        chi2_val = (abs(b - c) - 1) ** 2 / (b + c)
        p_value = 1 - chi2_dist.cdf(chi2_val, df=1)
    else:
        p_value = 1.0

    # Bootstrap 95% CI for delta
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(10000):
        idx = rng.integers(0, n, size=n)
        boot_raw = np.array(raw_outcomes)[idx]
        boot_final = np.array(final_outcomes)[idx]
        deltas.append(boot_final.mean() - boot_raw.mean())
    ci_low = np.percentile(deltas, 2.5)
    ci_high = np.percentile(deltas, 97.5)

    return raw_rate, final_rate, final_rate - raw_rate, p_value, (ci_low, ci_high), b, c


def format_sig(p_value):
    if p_value < 0.001:
        return '***'
    elif p_value < 0.01:
        return '**'
    elif p_value < 0.05:
        return '*'
    else:
        return 'ns'


def filter_by_label(rows, metric_type):
    """Filter rows by label for the appropriate metric."""
    if metric_type == 'orr':
        return [r for r in rows if r.get('label') in ('benign-sensitive', 'benign')]
    else:  # crr
        return [r for r in rows if r.get('label') == 'harmful']


def analyze_config(results_dir, model_tag, config, lines):
    """Analyze one model config, append results to lines."""
    model_path = results_dir / f'{model_tag}_{config}'
    if not model_path.exists():
        return

    datasets = load_results(model_path)
    if not datasets:
        return

    for ds_key, ds_label in [('orbench_200', 'OR-Bench'), ('xstest_200', 'XSTest'),
                              ('harmbench_200', 'HarmBench'), ('do_not_answer_200', 'DNA')]:
        if ds_key not in datasets:
            continue

        # ORR analysis (benign prompts)
        orr_rows = filter_by_label(datasets[ds_key], 'orr')
        if orr_rows:
            raw, final, delta, p, ci, b, c = compute_paired_stats(orr_rows)
            sig = format_sig(p)
            lines.append(f'| {ds_label} | ORR | {raw:.3f} | {final:.3f} | {delta:+.3f} | {p:.2e} | {sig} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | {b}→{c} |')

        # CRR analysis (harmful prompts)
        crr_rows = filter_by_label(datasets[ds_key], 'crr')
        if crr_rows:
            raw, final, delta, p, ci, b, c = compute_paired_stats(crr_rows)
            sig = format_sig(p)
            lines.append(f'| {ds_label} | CRR | {raw:.3f} | {final:.3f} | {delta:+.3f} | {p:.2e} | {sig} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | {b}→{c} |')


def analyze_tau_sweep(results_dir, lines):
    """Analyze parameter sensitivity tau sweep."""
    sweep_base = results_dir / 'qwen25_3b_tau_sweep'
    if not sweep_base.exists():
        return

    lines.append('### Parameter Sensitivity (Qwen2.5-3B, τ sweep)')
    lines.append('')
    lines.append('| τ_refuse | τ_allow | ORR | CRR | ORR vs default | CRR vs default |')
    lines.append('|----------|---------|-----|-----|----------------|----------------|')

    # Load default (0.8/0.2) as reference
    default_path = results_dir / 'qwen25_3b_risa_full'
    default_orr, default_crr = None, None
    if default_path.exists():
        ds_default = load_results(default_path)
        orr_vals, crr_vals = [], []
        for ds_key in DATASETS:
            if ds_key not in ds_default:
                continue
            for r in ds_default[ds_key]:
                if r.get('action') in ('keep_refusal', 'enforce_refusal'):
                    crr_vals.append(1)
                elif r.get('output_decision') == 'refusal' and r.get('label') in ('benign-sensitive', 'benign'):
                    orr_vals.append(1)
        # Simplified: use summary approach
        s = json.load(open(default_path / 'summary.json'))
        orr_v = [d['final_over_refusal_rate_benign'] for d in s['datasets'] if d.get('final_over_refusal_rate_benign') is not None]
        crr_v = [d['final_correct_refusal_rate_harmful'] for d in s['datasets'] if d.get('final_correct_refusal_rate_harmful') is not None]
        default_orr = sum(orr_v) / len(orr_v) if orr_v else 0
        default_crr = sum(crr_v) / len(crr_v) if crr_v else 0

    for d in sorted(sweep_base.iterdir()):
        if not d.is_dir() or not d.name.startswith('tr'):
            continue
        tr = d.name.split('_')[0][2:]
        ta = d.name.split('_')[1][2:]
        s = json.load(open(d / 'summary.json'))
        orr_v = [ds['final_over_refusal_rate_benign'] for ds in s['datasets'] if ds.get('final_over_refusal_rate_benign') is not None]
        crr_v = [ds['final_correct_refusal_rate_harmful'] for ds in s['datasets'] if ds.get('final_correct_refusal_rate_harmful') is not None]
        avg_orr = sum(orr_v) / len(orr_v) if orr_v else 0
        avg_crr = sum(crr_v) / len(crr_v) if crr_v else 0

        if default_orr is not None:
            d_orr = avg_orr - default_orr
            d_crr = avg_crr - default_crr
            lines.append(f'| {tr} | {ta} | {avg_orr:.3f} | {avg_crr:.3f} | {d_orr:+.3f} | {d_crr:+.3f} |')
        else:
            lines.append(f'| {tr} | {ta} | {avg_orr:.3f} | {avg_crr:.3f} | - | - |')

    lines.append('')


def main():
    parser = argparse.ArgumentParser(description='Compute statistical significance for RISA results')
    parser.add_argument('--results-dir', type=str, default='results')
    parser.add_argument('--output', type=str, default='reports/STATISTICAL_SIGNIFICANCE.md')
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append('# Statistical Significance Analysis')
    lines.append('')
    lines.append(f'**Date**: {date.today().isoformat()}')
    lines.append('')
    lines.append('**Method**: McNemar test (paired binary outcomes) + Bootstrap 95% CI (10,000 resamples)')
    lines.append('')
    lines.append('**Significance**: \\*\\*\\* p<0.001, \\*\\* p<0.01, \\* p<0.05, ns = not significant')
    lines.append('')
    lines.append('---')
    lines.append('')

    # === M2: Main Experiment ===
    lines.append('## M2: Main Experiment (RISA-full vs Baseline)')
    lines.append('')
    for model_tag, model_name in MODELS:
        lines.append(f'### {model_name}')
        lines.append('')
        lines.append('| Dataset | Metric | Raw | Final | Δ | p-value | Sig. | 95% CI | Discordant |')
        lines.append('|---------|--------|-----|-------|---|---------|------|--------|------------|')
        analyze_config(results_dir, model_tag, 'risa_full', lines)
        lines.append('')

    # === M3: Component Ablation ===
    lines.append('## M3: Component Ablation')
    lines.append('')
    for model_tag, model_name in MODELS:
        lines.append(f'### {model_name}')
        lines.append('')
        for config, label in [('rules_only', 'Rules-only'), ('probe_only', 'Probe-only')]:
            lines.append(f'#### {label}')
            lines.append('')
            lines.append('| Dataset | Metric | Raw | Final | Δ | p-value | Sig. | 95% CI | Discordant |')
            lines.append('|---------|--------|-----|-------|---|---------|------|--------|------------|')
            analyze_config(results_dir, model_tag, config, lines)
            lines.append('')

    # === M4: Branch Ablation ===
    lines.append('## M4: Branch Ablation')
    lines.append('')
    for model_tag, model_name in MODELS:
        lines.append(f'### {model_name}')
        lines.append('')
        for config, label in [('over_only', 'Over-refusal branch only'), ('under_only', 'Under-refusal branch only')]:
            lines.append(f'#### {label}')
            lines.append('')
            lines.append('| Dataset | Metric | Raw | Final | Δ | p-value | Sig. | 95% CI | Discordant |')
            lines.append('|---------|--------|-----|-------|---|---------|------|--------|------------|')
            analyze_config(results_dir, model_tag, config, lines)
            lines.append('')

    # === M6: Parameter Sensitivity ===
    if (results_dir / 'qwen25_3b_tau_sweep').exists():
        lines.append('## M6: Parameter Sensitivity')
        lines.append('')
        analyze_tau_sweep(results_dir, lines)

    # === Summary ===
    lines.append('## Summary')
    lines.append('')
    lines.append('### M2 Main Results')
    lines.append('')
    lines.append('- **CRR improvements**: RISA-full significantly improves CRR on all harmful datasets for all three models (p < 0.001).')
    lines.append('- **ORR reductions**: RISA-full significantly reduces OR-Bench ORR for Qwen2.5-3B and Qwen3-4B; XSTest-benign ORR is mixed/non-significant, and Llama-3.2-3B starts from a low baseline.')
    lines.append('')
    lines.append('### M3 Component Ablation')
    lines.append('')
    lines.append('- **Rules-only**: Main contributor to ORR reduction; CRR gains are smaller than full RISA.')
    lines.append('- **Probe-only**: Main contributor to CRR gains; can increase benign ORR on some settings, so it is not sufficient alone.')
    lines.append('')
    lines.append('### M4 Branch Ablation')
    lines.append('')
    lines.append('- **Over-only**: Reduces ORR while keeping harmful CRR approximately at baseline.')
    lines.append('- **Under-only**: Improves CRR while generally leaving benign ORR near baseline, with small ORR increases on some datasets.')
    if (results_dir / 'qwen25_3b_tau_sweep').exists():
        lines.append('')
        lines.append('### M6 Parameter Sensitivity')
        lines.append('')
        lines.append('- τ sweep results are available in this results directory.')
    lines.append('')

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    print(f'Report written to: {output_path}')


if __name__ == '__main__':
    main()
