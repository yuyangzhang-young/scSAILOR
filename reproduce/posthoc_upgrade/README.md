# Post-hoc Upgrade Reproduction & Follow-Up Verification Bundle

This directory accompanies the frozen five-scalar shared-offset estimator in `scsailor.resolution.unified_offset` (see [`docs/unified_offset.md`](../../docs/unified_offset.md) for the locked module path, commit SHA, release tag `v0.2.2`, `SHA-256`, complete default parameters, and external validation instructions).

## Included Tools & Bundles

- **`verify_frozen_estimator.py`** — Automated cryptographic & numerical verifier:
  ```bash
  # Fast offline check (SHA-256, default parameters, bundled manifests & CHECKS.json, 0 private leaks)
  python -m reproduce.posthoc_upgrade.verify_frozen_estimator

  # Re-run frozen fit_unified_offset on GSE306429 & MIX-seq 24h extracted from Zenodo Record 2 (`inputs`)
  python -m reproduce.posthoc_upgrade.verify_frozen_estimator \
      --data-root /path/to/zenodo_extracted --run-external-validation
  ```
- **`positive_pull.py`** — Reproduces the positive-only pull-subtraction diagnostic on the 21 dual-criterion Hallmark programs (`State` `+Var`) from saved `fig5c_summary.csv`, `fig5c_by_fold.csv` and `fig5c_by_seed.csv` tables:
  ```bash
  python -m reproduce.posthoc_upgrade.positive_pull \
      --fig5c-dir /path/to/fig5c-tables \
      --out-dir /path/to/output
  ```
- **`results/`** — Licence-partitioned, SHA-256-verified result tables, plotting source data, and supplementary table source CSVs (see [`results/LICENCE_NOTICE.md`](results/LICENCE_NOTICE.md)):
  - `results/followup_tasks12/` — Complete Tahoe-100M plate-matched baseline comparison (`cc_by_4_0/`, 9 CSVs + `t1_checks.json`) and Parse PBMC zero-donor-leakage cell-type-matched baseline comparison (`cc_by_nc_4_0/`, 10 CSVs + `t2_checks.json` + `CHECKS.json` + `SUMMARY.md`).
  - `results/step_further/` — Step-Further Experiments A–C (`r04`, 46 verified inventory files strictly split into `cc_by_4_0/` [28 Tahoe/MIX-seq CSVs, check JSONs, and 2 plotting source CSVs + `SCHEMA.md`] and `cc_by_nc_4_0/` [18 Parse PBMC CSVs, `parse_checks.json`, `CHECKS.json`, plotting source CSV + `SUMMARY.md`]).
  - `results/jean_three_analyses/` — Four-screen incremental neural contribution, zero-adjustment external validation (`GSE306429` & `MIX-seq` 24h), and biological response magnitude recovery & underestimation decomposition (`cc_by_4_0/` vs `cc_by_nc_4_0/`).
  - `results/ctrl_size_long/cc_by_4_0/` — Extended-training (`2x`–`4x` updates) Tahoe-100M robustness tables (`Supplementary_Table_18b_*.csv`).
  - `results/plot_source_data/` — Point-level figure and supplementary-table source CSVs (`cc_by_4_0/` for Tahoe/GSE306429/MIX-seq; `cc_by_nc_4_0/` for Parse PBMC).
- **`scripts/`** — Cleaned public reproduction scripts with all private workstation paths removed (see [`scripts/README.md`](scripts/README.md)).
