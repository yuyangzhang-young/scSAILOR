# Post-hoc Upgrade Reproduction

This directory accompanies `scsailor.resolution.unified_offset` (see [`docs/unified_offset.md`](../../docs/unified_offset.md)).

## Included now

- **`positive_pull.py`** — Reproduces the positive-only pull-subtraction diagnostic on the 21 dual-criterion Hallmark programs (`State` `+Var`) from saved `fig5c_summary.csv`, `fig5c_by_fold.csv` and `fig5c_by_seed.csv` tables. It writes `expA_summary.csv` and `expA_per_program_21.csv` to `--out-dir`, reporting fold-level gating (`pull_slope > 0`, primary) alongside program-mean and seed-level gating sensitivity rows:

  ```bash
  python -m reproduce.posthoc_upgrade.positive_pull \
      --fig5c-dir /path/to/fig5c-tables \
      --out-dir /path/to/output
  ```

- **Core estimator and benchmark suite** — All estimator implementations used across Tahoe-100M, Parse PBMC, Replogle–Nadig, Jiang et al. and the Tahoe-100M subsampling curve live in `scsailor.resolution.unified_offset` and are covered by `tests/resolution/test_unified_offset.py`:
  - `fit_unified_offset` implements the recommended five-scalar estimator with the default `min_groups_for_global=4` guard (disabling the whole-transcriptome term at 2–3 training groups).
  - `fit_predict_all_estimators` retains the full **unguarded** (`n_groups >= 2`) benchmark grid so ablation tables at `n <= 3` remain reproducible; its `U3_shrink0_u1gl_unstd` key matches `fit_unified_offset(..., min_groups_for_global=2)`.

## Forthcoming alongside Zenodo archive update

Full multi-screen driver scripts for the four-screen post-hoc upgrade tables, the training-time control-size sweep and the nine-metric rescore will be wired into `reproduce/data/MANIFEST.tsv` once the control-size sweep finishes and the corresponding Zenodo archives are finalised.
