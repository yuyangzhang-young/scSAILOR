# Result Tables & Plot Source Data — Licence Partition

All tables in `reproduce/posthoc_upgrade/results/` are strictly partitioned by upstream dataset licence:

- **`cc_by_4_0/` subdirectories (`CC BY 4.0`)**: Tahoe-100M, GSE306429, MIX-seq 24h, Replogle–Nadig, and Jiang et al. summary tables, verification JSONs, schemas, and plotting source CSVs.
- **`cc_by_nc_4_0/` subdirectories (`CC BY-NC 4.0`)**: Every file containing any Parse PBMC derivative number (`p1_parse_*`, `p3_parse_*`, `p3_levelA_cohort_drug_magnitude.csv`, `t2_parse_*`, `t2_checks.json`, `expA_parse_*`, `expB_parse_*`, `parse_checks.json`, `plot_source_parse_*`, `plot_source_t2_parse_*`, `followup_tasks12` & `step_further` top-level `CHECKS.json`, and combined `SUMMARY.md` reports), governed by the Parse Biosciences 10M PBMC non-commercial licence (`doi:10.64898/2025.12.12.693897`).

Repository Python source code (`src/`, `tests/`, `reproduce/posthoc_upgrade/*.py`, `reproduce/posthoc_upgrade/scripts/*.py`) remains under the [Apache License 2.0](../../../LICENSE).
