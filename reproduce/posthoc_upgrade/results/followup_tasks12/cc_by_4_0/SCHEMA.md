# Schema: Jean's Follow-Up Tasks 1 & 2 (`scsailor-jean-followup-tasks12-20261219`)

All CSV files are UTF-8 encoded with full unrounded IEEE-754 float64 precision (empty string = `NaN` / suppressed CI / not applicable).
Zero `__pycache__` directories are written (`python -B`, `PYTHONDONTWRITEBYTECODE=1`).
All computations are strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) and read-only on all historical artifacts (`jean-three-analyses-20261219-r01` through `r03` untouched).
Frozen shared-offset estimator: `src/scsailor/resolution/unified_offset.py` (`SHA-256: 48ccfb8c76a0229171cbf17ec5e66ee9239e68070f4130a19a2e8547fe5f28b1`).

## Licence Partition for Downstream Archiving
- **Tahoe-100M tables (`t1_*`, 9 CSVs + `t1_checks.json`)**: `CC BY 4.0`.
- **Parse PBMC derivative summary tables (`t2_*`, 10 CSVs + `t2_checks.json`)**: `CC BY-NC 4.0` (Parse Biosciences 10M PBMC non-commercial derivative terms).

---

## Task 1 — Tahoe-100M Complete Plate-Matched Baseline Comparison (`t1_*`)

1. **`t1_tahoe_9metric_levels.csv`**
   - Unique key: `arm_spec` (`19` arms: `Pooled_baseline`, `Plate_baseline`, `Pooled+const`, `Pooled+unified`, `Plate+unified`, `{Orig, IR}:{raw, const, unified}`, and per-architecture `{Orig, IR}:unified:{Summary-statistics, DeepSets, Attention, State (official)}`).
   - Metrics: 9 canonical gene-expression metrics (`mse`, `weighted_r2`, `weighted_r2_contrast`, `pearson_delta`, `spearman_delta`, `direction_top50`, `cosine_pds`, `systema_pearson_delta`, `systema_pearson_delta_observed`) + `mse_common`, `mse_contrast` + 4-part orthogonal WLS MSE (`mse_part_common`, `mse_part_drug`, `mse_part_drug_plate`, `mse_part_interaction`, summing exactly to `mse`), each with `B = 10,000` within-fold 14-line paired cluster bootstrap 95% CIs (`*_ci95_lo`, `*_ci95_hi`).
2. **`t1_tahoe_9metric_paired_deltas.csv`**
   - Unique key: `(contrast, metric)` across 25 pairwise contrasts × 15 metrics (`375` rows), including `Plate+unified - Pooled+unified`, `IR:unified - Plate+unified`, `Orig:unified - Plate+unified`, `IR:unified - Pooled+unified`, `Orig:unified - Pooled+unified`, and per-architecture contrasts vs both `Pooled+unified` and `Plate+unified`.
3. **`t1_tahoe_rankings_levels.csv`** & **`t1_tahoe_rankings_paired_deltas.csv`**
   - Unique keys: `(stratum, weighting, arm)` and `(stratum, weighting, contrast)` across 25 Set-B Hallmark strata × `{entry, drug}` weighting (`B = 5,000` 14-line paired multiset bootstrap, `TIE_TOL = 1e-12`).
4. **`t1_tahoe_tail_risk_and_testA.csv`**
   - Unique key: `(section, record_type, level, arm_or_contrast, metric)` covering:
     - `tail_risk`: `pct_lt_0`, `pct_lt_m02`, `p05` on `all_2009` (`B = 2,000` paired 14-line draws; `deterministic_1`, `single_fit_12`, and `four_model_mean` [12-fit mean Spearman $\rho$ before thresholding]);
     - `testA`: 3-fold mean cross-plate Spearman $\rho$ across 81 proliferation pairs (`B = 5,000` paired 14-line draws);
     - `sw480_hepg2`: exact Fold-1 20-contrast point summaries and contrast-level differences (CIs intentionally `NaN` because SW480 vs HepG2/C3A is a single cell-line pair).
5. **`t1_tahoe_magnitude_levels.csv`** & **`t1_tahoe_magnitude_paired_deltas.csv`**
   - Unique keys: `(stratum, weighting, basis, arm)` and `(stratum, weighting, basis, contrast, metric)` across 14 Set-B strata × `{std, nat}` × `{single_fit_mean, four_model_ensemble, three_seed_ensemble}` (`B = 2,000` paired 14-line draws; `four_model_ensemble` / `three_seed_ensemble` average predicted response vectors prior to computing `b_emp`, `q_bio`, `mse_xp`, and `split_gap_pred`).
6. **`t1_tahoe_magnitude_attribution.csv`**
   - Unique key: `(domain, metric, stratum, weighting, basis, nn_arm)`.
   - Exact additive telescoping decomposition `Delta_total = (Plate+unified - Pooled+unified) + (NN+unified - Plate+unified) = Delta_plate + Delta_NN_given_plate` with paired 95% CIs, plus signed percentage shares (`nn_share_pct`, `plate_share_pct`) and guarded bootstrap ratio 95% CIs (suppressed as `NaN` with `ratio_ci_suppressed_denom_crosses_0 = True` whenever `Delta_total` 95% CI crosses 0 or sign consistency `< 99.5%`).
7. **`t1_tahoe_master_comparison.csv`**
   - Executive 4-domain side-by-side summary table comparing `Pooled+unified`, `Plate+unified`, `Orig:unified`, and `IR:unified`.

---

## Task 2 — Parse PBMC Cell-Type-Matched Non-Neural Baseline (`t2_*`)

1. **`t2_parse_celltype_diagnostics.csv`**
   - Unique key: `group` (`G1`, `G2`, `G3`, `all_3_groups`).
   - Records `r_p` rebuild parity, missing `(cell_type, p_code)` fallback counts (`1` unit in `G1`: `Donor1|CD4 Naive`, `p_code=61` [`IL-4`]), zero-leakage untreated cell-type classification accuracy (`36/36` held-out ridge & centroid, `72/72` LOO training), pre-clip offset projection residuals (`<= 1e-14`), clipping fractions, and inner-CV `fit_unified_offset` weights (`w0, w1, w2, lam_gene, lam_global`, where `+inf` denotes full shrinkage of the ridge slope to zero).
2. **`t2_parse_9metric_levels.csv`** & **`t2_parse_9metric_paired_deltas.csv`**
   - Exact 36-NPZ 9-metric + `mse_common` + `mse_contrast` levels and pairwise paired deltas (`B = 10,000` group-stratified 12-donor bootstrap `K12_strat`), covering `Pooled_baseline`, `Pooled+const`, `Pooled+unified`, `CellType_baseline`, `CellType+unified` (`tu["weight"]`-weighted), `CellType_eq_baseline`, `CellType_eq+unified` (equal-donor unweighted), sensitivity arms `CellType+unified_ct_refit` & `CellType_eq+unified_ct_refit` (unified offset refitted directly on cell-type-matched residual offsets `o_ct`), and `{replay, ir}` neural fits (`Summary-statistics` & `DeepSets`), plus guarded `% of NN MSE gain explained by cell-type matching`.
3. **`t2_parse_5models_vs_celltype.csv`**
   - Unique key: `model` (`Summary-statistics`, `DeepSets`, `Attention`, `State`, `CPA`, `5-model mean`) on `VERIFY_R5_ARMS_DONORS.csv`.
   - Pairs projected `NN+unified` against matched-basis projected `Pooled+unified`, `CellType+unified`, and `CellType_eq+unified` (zero clipping-basis bias, `<= 1e-15` algebraic identity with `rem_12 - ct_rem_tot_12`), alongside exact clipped Contrast MSE (`spc_12 - ct_rem_spc_12`) and 12-donor paired 95% CIs.
4. **`t2_parse_hallmark_rankings.csv`** & **`t2_parse_hallmark_paired_deltas.csv`**
   - Cross-donor Hallmark biological rankings (`pooled_across_celltypes` 10,701 entries & `within_celltype_4donor` 19,066 entries across filters and `rho_train` bins; `B = 5,000` exact 35-multiset donor bootstrap, `TIE_TOL = 1e-12`).
5. **`t2_parse_magnitude_recovery.csv`** & **`t2_parse_magnitude_paired_deltas.csv`**
   - Parse PBMC Level-B disjoint-split-control magnitude recovery across `pooled_12ctx_all50_hallmark`, `pure_donor_ct_centered_all50_hallmark`, and `pure_donor_ct_centered_IFN_programs` with exact 12-donor stratified cluster bootstrap 95% CIs (`B = 5,000`) for both levels and paired deltas, using unbiased within-cell-type effective degrees of freedom `denom_ct` and guarded attribution shares.
6. **`t2_parse_levelA_magnitude.csv`**
   - Cohort cytokine-mean response slope, RMS ratio, $R^2$, and total within-unit RMS ratio across `2000_genes` and `hallmark_programs`.
7. **`t2_parse_master_comparison.csv`**
   - Executive 4-domain side-by-side summary table across all four Parse PBMC evaluation views.
