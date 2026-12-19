# Cleaned Public Reproduction Scripts (`reproduce/posthoc_upgrade/scripts/`)

All scripts in this directory have been scrubbed of machine-specific paths and configured via environment variables (`SCSAILOR_DATA_ROOT`, `SCSAILOR_STUDY_ROOT`, `SCSAILOR_WORK_ROOT`, `SCSAILOR_MIXSEQ_H5AD`) so they import the frozen public estimator directly from `scsailor.resolution.unified_offset`.

## Standalone Zenodo-Direct Verification (Recommended First Step)

For reviewers and external users who want zero-dependency automated verification of the frozen five-scalar estimator and its external benchmarks without reconstructing the internal training workspace, run:

```bash
# Offline check (frozen SHA-256, all default parameters, bundled SHA-256 manifests & CHECKS.json)
python -m reproduce.posthoc_upgrade.verify_frozen_estimator

# Full zero-adjustment external validation directly on extracted Zenodo Record 2 (`inputs`)
python -m reproduce.posthoc_upgrade.verify_frozen_estimator \
    --data-root /path/to/zenodo_extracted \
    --run-external-validation
```

## Full Study Analysis Drivers

| Script | Scope | Deposited Output Directory |
|---|---|---|
| `fast_metrics.py` | Vectorised 9-metric & R1 Hallmark ranking helper | Shared helper |
| `part1_nn_incremental.py` | Incremental neural contribution over `Pooled + unified` and `Plate + unified` across Tahoe-100M, Parse PBMC, Replogle–Nadig, and Jiang et al. | `results/jean_three_analyses/` |
| `part2_independent_validation.py` | Zero-adjustment independent validation of frozen `fit_unified_offset` on GSE306429 (104 compounds × 10 identities, 80 fits across 6 architectures) and MIX-seq 24h (13 drugs × 160 solid-tumor cell lines) | `results/jean_three_analyses/` |
| `part3_magnitude_recovery.py` | Biological response magnitude recovery (Level A vs Level B, EIV-free M1/M2/M3, SW480–HepG2/C3A 2×2 decomposition, post-hoc amplitude sweep $\gamma$, 4-axis underestimation map) | `results/jean_three_analyses/` |
| `run_all_jean_three_analyses.py` | Unified orchestrator and parity/integrity auditor for Parts 1–3 (`CHECKS.json`) | `results/jean_three_analyses/` |
| `task1_tahoe_plate_complete.py` | Complete Tahoe-100M plate-matched baseline comparison (`Pooled + unified`, `Plate + unified`, `Orig + unified`, `IR + unified`) with paired 14-line cluster bootstrap 95% CIs and exact telescoping magnitude attribution | `results/followup_tasks12/cc_by_4_0/` |
| `task2_parse_celltype_baseline.py` | Parse PBMC zero-donor-leakage cell-type-matched baseline (`CellType + unified` and equal-donor `CellType_eq + unified`) across 9-metrics, 5-model Section 5, Hallmark rankings, and Level-B/A magnitude recovery with 12-donor paired 95% CIs | `results/followup_tasks12/cc_by_nc_4_0/` |
| `run_all_tasks12.py` | Unified orchestrator and parity/integrity auditor for Follow-Up Tasks 1 & 2 (`CHECKS.json`) | `results/followup_tasks12/` |
| `tahoe_step_further.py` | Step-Further Experiments A & B on Tahoe-100M (organ-of-origin EB + LOLO linear ridge ladder; zero-retraining stratum debiasing & contrast shrinkage `B1–B3`) | `results/step_further/cc_by_4_0/` |
| `parse_step_further.py` | Step-Further Experiments A & B on Parse PBMC (8-donor LODO within-cell-type & multi-task linear ridge ladder; `B1–B3`) | `results/step_further/cc_by_nc_4_0/` |
| `expC_mixseq_ladder_and_scaling.py` | Step-Further Experiment C on external `MIX-seq` 24h (160 solid-tumor lines: 5-rung non-neural attribution ladder + nested sample-size scaling curve) | `results/step_further/cc_by_4_0/` |
| `run_all_step_further.py` | Unified orchestrator and parity/integrity auditor for Step-Further Experiments A–C (`r04`, `CHECKS.json`) | `results/step_further/` |

## Licence

All `.py` source files in this directory are licensed under the [Apache License 2.0](../../../LICENSE). Upstream data archives follow the per-dataset licences documented in [`docs/data_sources.md`](../../../docs/data_sources.md) (`CC BY-NC 4.0` for Parse PBMC derivatives, `CC BY 4.0` for all other archives).
