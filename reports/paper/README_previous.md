# Final experiment bundle

This directory is the sole reporting entry point for the selected method:
the leakage-free multi-source training set, the original L2 logistic linear
probe (`C=0.1`, balanced classes), the frozen multi-source rules, and
`tau_allow=0.15` / `tau_refuse=0.70`.

- `crr_orr.md`: per-model Base, V2, and final-method CRR/ORR table.
- `probe_diagnostic.md`: final probe score diagnostics.
- `data_audit/`: source availability and leakage audit.
- `rules/`: rule coverage report.
- `cleanup_manifest.json`: retained and removed experiment families.

Reproduce the bundle with:

```bash
scripts/final/run_all.sh
```

Completed generations and judgments are detected and skipped. Remove a final
output deliberately if a full regeneration or re-judging run is required.
