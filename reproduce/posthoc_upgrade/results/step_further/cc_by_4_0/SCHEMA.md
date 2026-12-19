# Output Schema: `scsailor-jean-step-further-20261219`

All 39 primary CSV artefacts, per-dataset JSON checks (`tahoe_checks.json`, `parse_checks.json`, `expC_checks.json`), master `CHECKS.json`, and `SHA256_MANIFEST.csv` are emitted into `<RUN_ROOT>/results/` under a single `run_traced.py` provenance trace (`AGENTS.md §10`).

---

## 1. Licence Partition (`AGENTS.md §10` & Task-3 Zenodo Segregation)

- **`CC BY 4.0` (`24` CSVs — Tahoe-100M [`15` CSVs] + External `MIX-seq` 24h [`9` CSVs])**:
  - `expA_tahoe_*` (`9` CSVs), `expB_tahoe_*` (`6` CSVs), `expC_mixseq_*` (`9` CSVs).
- **`CC BY-NC 4.0` (`15` CSVs — Parse Biosciences 10M PBMC)**:
  - `expA_parse_*` (`9` CSVs), `expB_parse_*` (`6` CSVs).

---

## 2. Tahoe-100M Tables (`tahoe_step_further.py`, `CC BY 4.0`, `15` CSVs)

### Experiment A (Tahoe Discrete-to-Continuous Non-Neural Ladder — `9` CSVs)
1. `expA_tahoe_organ_and_ridge_diagnostics.csv`
   - Keys: `fold` (`F1`, `F2`, `F3`, `3fold_summary`).
   - Columns: organ counts, inner-LOLO and held-out ridge organ classification accuracy, selected Empirical-Bayes shrinkage `tau_organ_known`, `tau_organ_inferred`, `(pen_organ_soft, tau_organ_soft)`, selected LOLO ridge penalty `alpha_ridge_dc` (`LinearRidge_Mean_DC+Plate+unified`), median finite per-drug `alpha_ridge_dc_perdrug`, archived `a2_readers` penalties (`Mean`, `+Var`, `Cells`), and pre-clip shared-offset alignment residuals (`<= 1e-13`).
2. `expA_tahoe_9metric_levels.csv`
   - Keys: `arm_spec`.
   - Columns: all 9 canonical gene-level metrics + `mse_common`, `mse_contrast` + 4-part orthogonal MSE (`mse_part_common`, `mse_part_drug`, `mse_part_drug_plate`, `mse_part_interaction`, summing exactly to `mse` within `<= 1e-12`) with `B = 10,000` paired 14-line cluster bootstrap 95% CIs (`[20261102, fi]`) and `% of design_aware_baseline / plain_baseline`.
3. `expA_tahoe_9metric_paired_deltas.csv`
   - Keys: `contrast`, `metric`.
   - Columns: `arm_1`, `arm_2`, `arm_1_val`, `arm_2_val`, `delta`, `ci95_lo`, `ci95_hi`, `delta_pp_of_plate_base`, `ci95_lo_pp_of_plate_base`, `ci95_hi_pp_of_plate_base`, `delta_pp_of_plain`, `direct_pct_vs_arm2`, `direct_pct_ci95_lo`, `direct_pct_ci95_hi`, `ci95_excludes_0`.
4. `expA_tahoe_rankings_levels.csv`
   - Keys: `stratum`, `weighting` (`entry`, `drug`), `arm`.
   - Columns: `n_entries`, `n_finite`, `rho`, `rho_ci95_lo`, `rho_ci95_hi` (`B = 5,000`, `[20261216, fi]`, `TIE_TOL = 1e-12`), `top3`, `bot3`, `concordant`.
5. `expA_tahoe_rankings_paired_deltas.csv`
   - Keys: `stratum`, `weighting`, `contrast`.
   - Columns: `n_entries`, `arm_1`, `arm_2`, `arm_1_rho`, `arm_2_rho`, `delta_rho`, `ci95_lo`, `ci95_hi`, `ci95_excludes_0`.
6. `expA_tahoe_tail_risk_and_testA.csv`
   - Keys: `section` (`tail_risk`, `testA`, `sw480_hepg2`), `record_type`, `level`, `arm_or_contrast`, `metric`.
   - Note: `sw480_hepg2` rows (`n_obs = 20` Fold-1 contrasts on 1 pair of cell lines) strictly emit `NaN` for `ci95_lo` / `ci95_hi` and `False` for `ci95_excludes_0` (`AGENTS.md §2`).
7. `expA_tahoe_magnitude_levels.csv`
   - Keys: `stratum` (`14` strata), `weighting` (`std`, `nat`), `basis` (`single_fit_mean`, `four_model_ensemble`, `three_seed_ensemble`), `arm`.
   - Columns: `beta_rep`, `beta_raw`, `kappa_emp`, `b_emp`, `q_bio`, `mse_xp`, `split_gap_meas`, `split_gap_pred`, `split_gap_recovery_pct`, `split_gap_pos_frac` + `B = 2,000` (`[20261219, fi]`) 95% CIs.
8. `expA_tahoe_magnitude_paired_deltas.csv`
   - Keys: `stratum`, `weighting`, `basis`, `contrast`, `metric`.
9. `expA_tahoe_ladder_attribution.csv`
   - Keys: `domain`, `metric`, `stratum`, `weighting`, `basis`, `organ_rung`, `ridge_rung`, `nn_arm`.
   - Columns: exact 4-step additive telescoping decomposition `Delta_total (NN - Pooled+unified) = Delta_plate + Delta_organ_given_plate + Delta_ridge_given_organ + Delta_NN_given_ridge` (`telescoping_max_abs_err <= 1e-12`), percentage shares, and denominator-stability CI guard (`ratio_ci_suppressed_denom_crosses_0`).

### Experiment B (Tahoe Zero-Retraining Stratum Debiasing & Contrast Shrinkage — `6` CSVs)
10. `expB_tahoe_calibration_diagnostics.csv`
    - Keys: `fold`, `design`, `model`, `seed`.
    - Columns: `best_oof_instrument` (`gw` vs `gl`), `best_lambda` (incl. `+Inf` null gate), `oof_r2_gw`, `oof_r2_gl`, exact operator-trace `kappa_gw_oof`, `kappa_gl_oof`, `kappa_mc_rel_diff` (`<= 1e-2`), `memorized_noise_trace_abs` (`<= 1e-12`), `v_tr`, `v_demem_tr`, `c_out`, `gamma_iv_oof`, `gamma_iv_demem`, `max_B_train_panel_mean`, `single_context_invariance_max_diff` (`<= 1e-13`), `offset_align_max_resid` (`<= 1e-13`), and training-split `drug` / `drug_plate` energies before vs after `B1`.
11. `expB_tahoe_9metric_4part_levels.csv`
    - Keys: `inference_regime` (`single_context_inductive` vs `multi_context_unlabeled_cohort`), `scoring_basis` (`single_fit_metric_mean`, `seed3_pred_ensemble`, `four_model_ensemble`), `arm_spec`.
12. `expB_tahoe_9metric_4part_paired_deltas.csv`
    - Keys: `inference_regime`, `scoring_basis`, `contrast`, `metric` (all paired deltas computed strictly within identical `scoring_basis`).
13. `expB_tahoe_rankings_and_tail.csv`
    - Keys: `section` (`r1_rankings`, `tail_risk`, `testA`, `sw480_hepg2`), `record_type`, `inference_regime`, `scoring_basis`, `stratum_or_level`, `weighting`, `arm_or_contrast`, `metric`.
14. `expB_tahoe_magnitude_recovery.csv`
    - Keys: `record_type` (`level`, `paired_delta`), `inference_regime`, `scoring_basis`, `stratum`, `weighting`, `arm_or_contrast`, `metric`.
15. `expB_tahoe_master_comparison.csv`
    - Executive side-by-side comparison across all 4 Tahoe domains strictly segregating `single_context_inductive` (`Plate+unified`, `LinearRidge_Mean_DC+Plate+unified`, `NN:unified`, `B1`, `B2`, `B2_demem`) from `multi_context_unlabeled_cohort` (`B3`), and segregating `single_fit_metric_mean` from prediction ensembles.

---

## 3. Parse PBMC Tables (`parse_step_further.py`, `CC BY-NC 4.0`, `15` CSVs)

### Experiment A (Parse Within-Cell-Type Continuous LODO Linear Ridge — `9` CSVs)
16. `expA_parse_ridge_diagnostics.csv` (`group`: `G1`, `G2`, `G3`, `all_3_groups`; LODO penalties `alpha_ct`, `alpha_ct_eq`, `(rho_mt, alpha_mt)`, OOF contrast $R^2$, `zero_cref_h10_h12_exposure`, alignment residuals `<= 1e-14`).
17. `expA_parse_9metric_levels.csv` (`arm_spec`, 11 metrics + `B = 10,000` `K12_strat` 95% CIs).
18. `expA_parse_9metric_paired_deltas.csv` (`contrast`, `metric`, paired 12-donor CIs + guarded ratio attribution).
19. `expA_parse_5models_vs_ladder.csv` (`model`: all 5 `VERIFY_R5_ARMS_DONORS.csv` architectures + `5-model mean` vs `Pooled+unified`, `CellType[_eq]+unified`, `LinearRidge[_MT]_Mean+CellType[_eq]+unified`).
20. `expA_parse_hallmark_rankings.csv` (`scope`, `filter`, `bin`, `arm`; `B = 5,000` 35-multiset donor bootstrap).
21. `expA_parse_hallmark_paired_deltas.csv` (`scope`, `filter`, `bin`, `contrast`; `B = 5,000`).
22. `expA_parse_magnitude_recovery.csv` (`scope`, `arm`; all 3 Level-B scopes, `B = 5,000`).
23. `expA_parse_magnitude_paired_deltas.csv` (`scope`, `contrast`, `metric`; `B = 5,000`).
24. `expA_parse_ladder_attribution.csv` (exact 3-step additive telescoping decomposition `Pooled+unified -> CellType[_eq]+unified -> LinearRidge_Mean+CellType[_eq]+unified -> {ir, replay}:unified` across all 4 Parse domains).

### Experiment B (Parse Zero-Retraining Stratum Debiasing & Contrast Shrinkage — `6` CSVs)
25. `expB_parse_calibration_diagnostics.csv` (`group`, `base_stratum`, `design`, `model`, `seed`; `h7_h9_invariance_max_diff == 0.0`, `memorized_noise_trace_abs <= 1e-12`, `kappa_gl_oof`, `kappa_gw_oof`, `kappa_mc_rel_diff <= 1e-2`, `gamma_iv_oof`, `gamma_iv_demem`, `single_context_invariance_max_diff <= 1e-13`).
26. `expB_parse_9metric_levels.csv` (`base_stratum`, `inference_regime`, `scoring_basis`, `arm_spec`).
27. `expB_parse_9metric_paired_deltas.csv` (`base_stratum`, `inference_regime`, `scoring_basis`, `contrast`, `metric`; strictly within identical `scoring_basis`).
28. `expB_parse_hallmark_rankings.csv` (`record_type`, `base_stratum`, `inference_regime`, `scoring_basis`, `scope`, `filter`, `arm_or_contrast`).
29. `expB_parse_magnitude_recovery.csv` (`record_type`, `base_stratum`, `inference_regime`, `scoring_basis`, `scope`, `arm_or_contrast`, `metric`).
30. `expB_parse_master_comparison.csv` (executive comparison strictly segregating `single_context_inductive` [`B1`, `B2`, `B2_demem`] from `multi_context_unlabeled_cohort` [`B3`] and `single_fit_metric_mean` from `seed3_pred_ensemble` / `two_model_6fit_ensemble`).

---

## 4. External `MIX-seq` 24h Tables (`expC_mixseq_ladder_and_scaling.py`, `CC BY 4.0`, `9` CSVs)

31. `expC_mixseq_cohort_and_classification_audit.csv` (`160` Primary & `121` Sensitivity solid-tumor cell lines, `0` CML/hematopoietic lines, `singlet_ID` CCLE lineage & `disease`, untreated ridge pool and 20-lineage classification accuracy).
32. `expC_mixseq_ladder_9metric_and_4part_levels.csv` (`16` ladder arms $\times$ `2` regimes $\times$ `15` metrics incl. 4-part orthogonal MSE, `B = 5,000` cell-line cluster bootstrap).
33. `expC_mixseq_ladder_9metric_and_4part_paired_deltas.csv` (`21` contrasts $\times$ `2` regimes $\times$ `15` metrics + guarded ratio share).
34. `expC_mixseq_ladder_hallmark_and_magnitude_levels.csv` (`15` arms $\times$ `2` regimes; tie-safe multiset `B = 2,000` Hallmark Spearman & split-control Level-B magnitude recovery).
35. `expC_mixseq_ladder_hallmark_and_magnitude_paired_deltas.csv` (`21` contrasts $\times$ `2` regimes $\times$ `7` Hallmark/Level-B metrics).
36. `expC_mixseq_ladder_fullpool_diagnostic.csv` (`3` control protocols $\times$ `2` regimes $\times$ `7` contrasts $\times$ `9` `C_ref`-free metrics).
37. `expC_mixseq_scaling_per_subsample.csv` ($N_{\text{train}} \in \{8, 14, 28, 56, 107\}$ $\times$ `5` nested chains $\times$ `7` arms, incl. `hvg_jaccard_pct_vs_outer`, `LinearRidge_subHVGmask`, and `own2000HVG` Hallmark/Level-B sensitivity).
38. `expC_mixseq_scaling_summary_and_deltas.csv` (`level` and `paired_delta` rows across $N_{\text{train}} \in \{8, 14, 28, 56, 107\}$ bridging Parse `N=8`, Tahoe `N=28`, and `MIX-seq` `N=107`).
39. `expC_mixseq_per_drug_scaling_and_selectivity.csv` (`13` oncology small molecules across $N_{\text{train}}$, contrasting 4-pool `Trametinib` vs single-pool targeted agents and cytotoxic chemotherapies).

---

## 5. Hyperparameter `+Inf` Convention

Infinite floating-point values (`+Inf`) are valid **only** in explicit ridge/EB shrinkage hyperparameter columns denoting full shrinkage to the lower-rung stratum baseline (`lam_gene`, `lam_global`, `*_lam_gene`, `*_lam_global`, `best_lambda*`, `tau_*`, `alpha_*`, `median_finite_alpha`). All metric, delta, and CI columns are strictly free of `±Inf` (`zero_unexpected_inf_across_all_csvs == True` in `CHECKS.json`).
