# Locked Pre-Execution Protocol: Jean's Follow-Up Tasks 1 & 2 (`scsailor-jean-followup-tasks12-20261219`)

**Timestamp locked (before implementation and execution):** `2026-12-19T20:58:00+11:00`
**Scope:** Strictly Paper 1 (`scSAILOR`, *Nature Communications*), CPU-only (`CUDA_VISIBLE_DEVICES=""`), strictly read-only on all historical directories and prior runs (`r01`, `r02`, `r03`), zero interaction with Task 3 (Zenodo/GitHub release processes), fully compliant with `canonical-study/AGENTS.md §10`.
**Authoritative frozen unified estimator:** `src/scsailor/resolution/unified_offset.py` (`SHA-256: 48ccfb8c76a0229171cbf17ec5e66ee9239e68070f4130a19a2e8547fe5f28b1`, `feature_mode="unstd"`, `min_groups_for_global=4`, `LAM_GRID_DEFAULT`, `B-strict` inner leave-one-group-out perturbation-mean refit).

---

## Task 1 — Complete Tahoe-100M Plate-Matched Baseline Comparison (`task1_tahoe_plate_complete.py`)

1. **Exact Arm Definitions & Bit-Exact Parity with `r03`:**
   - `Pooled_baseline` (`A0 = b_u + r_unit`), `Plate_baseline` (`DA_raw = b_u + kappa_f * r_plate_unit`), `Pooled+const` (`A0 + off_const_u`), `Pooled+unified` (`A0 + off_uni_u`), `Plate+unified` (`DA_raw - D.project_ctx(DA_raw - A0) + off_uni_u`, asserting pre-clip `max|D.project_ctx(Q - A0) - off_uni_u| <= 1e-13`), `Orig:unified`, `IR:unified`, plus all 4 individual architectures (`Summary-statistics`, `DeepSets`, `Attention`, `State (official)`).
   - Verify 84/84 (28/28 per fold) accuracy of zero-leakage untreated-expression ridge plate inference (`UO.infer_stratum_ridge(X_tr, plates_tr, X_te, penalty=1.0)`), proving both `Plate+unified` and `off_uni_u` require zero held-out plate metadata.
   - Exact `r03` bootstrap seeds & draws:
     - 9-metrics + `mse_common` + `mse_contrast` + gene-level 4-part orthogonal MSE (`common`, `drug`, `drug_plate`, `interaction`): `B = 10,000`, `SeedSequence([20261102, fi])`.
     - R1 Hallmark rankings (25 strata × `{entry, drug}`): `B = 5,000`, `SeedSequence([20261216, fi])`, `TIE_TOL = 1e-12`; tail risk (`all_2009`, `pct_lt_0`, `pct_lt_m02`, `p05`) using first `2,000` draws (`single_fit_12` and `four_model_mean`).
     - Test A (81 cell-division pairs): 14-line paired bootstrap (`B = 5,000`, `SeedSequence([20261216, fi])`).
     - Level-B magnitude recovery (`kappa_emp`, `b_emp`, `q_bio`, `split_gap_recovery_pct`, `mse_xp`, `{std, nat}`, both `single_fit_mean` and `four_model_ensemble`): `B = 2,000`, `SeedSequence([20261219, fi])`, exact `w_std_gl` from all `2,087` Set-B entries normalized to mean 1 on `in2009`.
2. **All Missing Pairwise Contrasts & CIs Added:**
   - 9-metrics + 4-part MSE: `Plate+unified - Pooled+unified`, `IR:unified - Plate+unified`, `Orig:unified - Plate+unified`, `IR:unified - Pooled+unified`, `Orig:unified - Pooled+unified`, plus per-architecture `{Orig, IR}:unified:{m}` vs both `Pooled+unified` and `Plate+unified`.
   - R1 Hallmark rankings & Tail Risk & Test A: add `Plate+unified - Pooled+unified`, `IR:unified - Plate+unified`, `Orig:unified - Plate+unified`, and per-architecture `{Orig, IR}:unified:{m} - Plate+unified` & `- Pooled+unified`.
   - Level-B Magnitude Recovery (`std` & `nat`, `single_fit_mean` & `four_model_ensemble`): add `Plate+unified - Pooled+unified`, `IR:unified - Plate+unified`, `Orig:unified - Plate+unified`, `IR:unified - Pooled+unified`, `Orig:unified - Pooled+unified`, plus per-architecture `{Orig, IR}:unified:{m}` vs both `Plate+unified` and `Pooled+unified`, across all 14 strata and all 5 metrics (`kappa_emp`, `b_emp`, `q_bio`, `split_gap_recovery_pct`, `mse_xp`).
   - Exact Neural-Network Attribution Table (`t1_tahoe_magnitude_attribution.csv`): exact additive telescoping decomposition $\Delta_{\text{total}} = \Delta_{\text{plate}} + \Delta_{\text{NN}\mid\text{plate}}$ plus signed shares $S_{\text{NN}} = 100 \cdot \Delta_{\text{NN}\mid\text{plate}} / \Delta_{\text{total}}$ and $S_{\text{plate}} = 100 - S_{\text{NN}}$ with denominator-stability guard (`ratio_ci_suppressed_denom_crosses_0` when `Delta_total` CI crosses 0 or sign consistency < 99.5%).
   - Master Comparison Table (`t1_tahoe_master_comparison.csv`) & bit-exact parity check against `r03` (`<= 1e-12` on every shared point estimate).
   - Pre-execution review addition (Risk R1): record uncalibrated `kappa = 1.0` `Plate_uncal+unified` point metrics in `t1_checks.json` (`plate_uncal_kappa1_diagnostic`) without altering primary CSV schemas.

---

## Task 2 — Parse PBMC Cell-Type-Matched Non-Neural Baseline (`task2_parse_celltype_baseline.py`)

1. **Strict Zero-Donor-Leakage Within-Cell-Type Cytokine Response (`G1`, `G2`, `G3`, 8 train / 4 held-out donors):**
   - Compute `change_tr = tu["truth"] - tr["C"][t_ui]` strictly on the 8 training donors (`tr`), averaged within each `(cell_type, p_code)` pair, with mandatory fallback to pooled training `r_input[p]` whenever a `(cell_type, p_code)` has zero training units (verified: `G1` `CD4 Naive`, `p_code=61` [`IL-4`], `1` unit fallback; `0` in `G2`/`G3`).
   - Report BOTH weighting conventions transparently:
     - **Primary (`CellType_baseline` / `CellType+unified`)**: `tu["weight"]`-weighted mean within `(ct, p)` (exact weighting parity with `r_input` and Tahoe plate baseline).
     - **Co-primary equal-donor sensitivity (`CellType_eq_baseline` / `CellType_eq+unified`)**: equal-donor unweighted mean within `(ct, p)` (guards against the `43.5x` weight of sparse training contexts `Donor7|CD14 Mono` [2 cytokines], `Donor4|CD4 Naive` [8], `Donor4|CD4 Memory` [12] in `G2`/`G3`).
   - Held-out raw prediction: `CT_raw = he["b"][ui] + r_ct[u_ct, u_pc]` (uncalibrated `kappa = 1`, directly matching Jean's definition).
2. **Exact Non-Double-Counting Shared Correction & Untreated Cell-Type Inference Verification:**
   - `CT_rem = CT_raw - PI.ctx_mean(CT_raw - A_, ctx, w)[1][ui]`
   - `CellType+unified = CT_rem + off_uni[ui]` (assert `max|PI.ctx_mean(CellType+unified - A_, ctx, w)[1] - off_uni| <= 1e-14` and `cm_keys == h_labels`).
   - Verify zero-leakage untreated cell-type inference via frozen `UO.infer_stratum_ridge(X_tr, t_ctypes, X_te, penalty=1.0)` (verify 36/36 = 100% accuracy and bit-identical `CellType_inferred+unified == CellType+unified`, zero held-out label dependence).
   - Also run optional diagnostic check `CellType+unified_ct_refit` (refitting `UO.fit_unified_offset` on cell-type-matched residual offsets `o_ct` with inner LODO `r_{p,ct}` refit) and record it both in `t2_parse_celltype_diagnostics.csv` and as pre-execution review sensitivity arms (`CellType+unified_ct_refit`, `CellType_eq+unified_ct_refit`) across 9-metrics, Hallmark rankings, and magnitude recovery.
3. **Complete Four-View Evaluation with Exact 12-Donor Stratified Paired Bootstrap 95% CIs (Bit-Exact `r03` Seeds):**
   - **(a) Exact `.npz` 9-metrics + `mse_common` + `mse_contrast`** (`B = 10,000`, `K12_strat`, `SeedSequence([20261102, 77, gi])`): `Pooled_baseline`, `Pooled+const`, `Pooled+unified`, `CellType_baseline`, `CellType+unified`, `CellType_eq_baseline`, `CellType_eq+unified`, `replay:unified`, `ir:unified`, and per-model `Summary-statistics` & `DeepSets`, with full pairwise paired deltas & 95% CIs + neural-network attribution shares.
   - **(b) 5-Model Section 5 (`VERIFY_R5_ARMS_DONORS.csv`)**: `Summary-statistics`, `DeepSets`, `Attention`, `State`, `CPA` vs BOTH `Pooled+unified` AND `CellType+unified` / `CellType_eq+unified` (matched unclipped-projection Total MSE AND exact clipped Contrast MSE + 12-donor paired 95% CIs + % explained by cell-type matching).
   - **(c) Hallmark Biological Rankings (`pooled_across_celltypes` 10,701 & `within_celltype_4donor` 19,066 + strata/bins)** (`HM_B = 5,000`, `C_don_u`, `SeedSequence([20261217, 33, gi])`, fixing `len(fdb)` guard): all pairwise paired deltas & 95% CIs between `Pooled+unified`, `CellType+unified`, `CellType_eq+unified`, `replay:unified`, `ir:unified`, `sIB`.
   - **(d) Parse PBMC Level-B Magnitude Recovery** (`pooled_12ctx_all50_hallmark`, `pure_donor_ct_centered_all50_hallmark`, `pure_donor_ct_centered_IFN_programs`) with **exact 12-donor stratified cluster bootstrap 95% CIs** (`B = 5,000`, `C_don_u` / `C_don_inv`) for levels AND paired deltas (`CellType+unified - Pooled+unified`, `ir:unified - CellType+unified`, `replay:unified - CellType+unified`, `ir:unified - Pooled+unified`, plus `CellType_eq+unified` equivalents), asserting exact `<= 1e-12` parity with `r03` point estimates on all shared arms!
