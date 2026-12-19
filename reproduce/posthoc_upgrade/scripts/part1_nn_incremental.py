#!/usr/bin/env python3
"""Part 1 (Jean Request #1): Establish the incremental contribution of the neural network.

Directly compares the simple zero-network predictor:
  - Primary:  Pooled + unified      = [S_q + r_p + O_hat_unified(q)]_+
  - Secondary (Tahoe sensitivity):
              Plate-matched + unified = [DA_raw - project_ctx(DA_raw - A0) + O_hat_unified(q)]_+
                (verified max|project_ctx(R_DA - A0) - O_hat_unified| <= 1e-14; zero plate double-counting)
against the complete corrected neural networks:
  - Orig + unified (all 4 screens)
  - IR + unified   (Tahoe-100M 4 models x 3 folds x 3 seeds; Parse PBMC 2 exact-NPZ models x 3 groups x 3 seeds)
  - plus raw Pooled baseline, Plate-specific baseline, NN contrast only (Orig:const / IR:const), and native F1.

Evaluated across:
  1. Total MSE, Common MSE, and Contrast MSE across all 4 screens (exact clipped REPAIRS.csv for all 20/20 Replogle cells;
     matched projection vs exact removal - anchor for Parse 5-model Section 5).
  2. Complete 9-metric suite across Tahoe (B=10,000 14-line paired bootstrap), Parse (B=10,000 12-donor paired bootstrap),
     Jiang (30/30 exact NPZ cells, both target-excluded Supp Table 15 & MULTIMETRIC_L2 parity), and Replogle.
  3. Biological response rankings:
     - Tahoe-100M R1 strata (all_2009, annotated/unclear, weak/strong, 5 rho_train bins [shared & xplate],
       div_204, growth_81, strict_433, curated positive vs cytotoxic negative oncology) across Spearman rho,
       Top-3, Bottom-3, Concordant fraction (B=5,000 paired 14-line bootstrap, cancellation-free baseline formula
       with 1e-12 tie snapping), single-fit (12 fits) & 4-model-mean tail-risk inversions (<0, <-0.2, p05),
       Test A, and SW480 vs HepG2/C3A across ALL 4 models.
     - Parse PBMC Hallmark cross-donor rankings (10,701 pooled & 19,066 within-cell-type entries across 5 rho_train bins
       and reliability filters, B=5,000 exact 35-multiset donor bootstrap).
"""
from __future__ import annotations

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import ctypes
import gc
import json
import re
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
STUDY = Path(os.environ.get("SCSAILOR_STUDY_ROOT", "."))
DELIV = STUDY / "deliverables"
WORK = Path(os.environ.get("SCSAILOR_WORK_ROOT", "work"))
os.environ.setdefault("SCSAILOR_DATA", str(WORK / "data-roots/public-root-names2"))

T9M_DIR = DELIV / "scsailor-tahoe-nine-metrics-20261217"
MS_DIR = DELIV / "scsailor-mechanism-suite-20261217"
CPD = DELIV / "context-pullback-parse-20261110"
CPG = DELIV / "context-pullback-genetic-20261111"

T9M_R01 = WORK / "scsailor-tahoe-nine-metrics-20261217/runs/tahoe-nine-metrics-20261217-r01/results"
HRD_R03 = DELIV / "scsailor-hallmark-ranking-20261213/runs/hallmark-ranking-20261213-r03"
TR_REF = DELIV / "scsailor-tahoe-rescore-20261216/reference"
DRUG_META_PATH = WORK / "external-tahoe-drug-metadata-20261110/drug_metadata.parquet"
FIG1A_CSV = WORK / "scSAILOR_WSL_rescore_20261216/fig_preview/Fig_S_mechanism_and_fig1a_source_data_c.csv"
PARSE_HIST = WORK / "context-pullback-parse-20261110/runs"
PARSE_SUPP = WORK / "scsailor-nc-supplemental-20261212/runs/parse"
GEN_REPAIRS_ROOT = WORK / "context-pullback-genetic-20261111/local-results-repairs-merged"

for p in (HERE, T9M_DIR, MS_DIR, CPD, CPG, DELIV / "supp-weighted-r2-20261023", DELIV / "fig2-extra-metrics-20261009"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scsailor.resolution import unified_offset as UO
import fast_metrics as FM
import rescore_tahoe_nine_metrics as T9M

FOLDS_TAHOE = ("F1", "F2", "F3")
MODELS_TAHOE = ("Summary-statistics", "DeepSets", "Attention", "State (official)")
SEEDS_STR = ("31002", "31003", "31004")
CELL_DIVISION = {"HALLMARK_E2F_TARGETS", "HALLMARK_G2M_CHECKPOINT", "HALLMARK_MITOTIC_SPINDLE"}
ONC_4_ANN_POS = {"Amsacrine", "Trifluridine", "Docetaxel", "Raltitrexed"}
ONC_5_POS_DAR = ONC_4_ANN_POS | {"Darinaparsin"}
ONC_4_CYT_NEG = {
    "Homoharringtonine",
    "Idarubicin (hydrochloride)",
    "Vinblastine (sulfate)",
    "Triamcinolone",
}

BOOT_9M_B = 10000
BOOT_9M_SEED = 20261102
BOOT_R1_B = 5000
BOOT_R1_SEED = 20261216
TIE_TOL = 1e-12


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def trim_mem() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def strip_conc(s_drug: str) -> str:
    return re.sub(r"\s+[\d.]+\s*[unm]?M$", "", str(s_drug)).strip()


def bin_rho_train(v: float) -> str:
    if v <= -0.4:
        return "strong_neg (<= -0.4)"
    if v <= -0.2:
        return "mod_neg (-0.4, -0.2]"
    if v < 0.2:
        return "near_zero (-0.2, +0.2)"
    if v < 0.4:
        return "weak_pos [+0.2, +0.4]"
    return "strong_pos (>= +0.4)"


def snap_ties_rows(X: np.ndarray, keep: np.ndarray, tol: float = TIE_TOL) -> np.ndarray:
    """Snap near-constant vectors (ptp <= tol) to exact constant so float64 noise cannot create fake ranks."""
    out = X.copy()
    if not keep.any():
        return out
    xk = out[:, keep]
    scale = np.maximum(1.0, np.max(np.abs(xk), axis=1))
    ptp = np.ptp(xk, axis=1)
    const_m = ptp <= tol * scale
    if np.any(const_m):
        first_k = int(np.flatnonzero(keep)[0])
        out[const_m, :] = out[const_m, first_k][:, None]
    return out


def fast_spearman_vs_y_tol(X, dy, vy, keep, C, w1, tot, vx_notie, tol: float = TIE_TOL):
    """Multiset Spearman vs precomputed y, with 1e-12 pairwise tie tolerance preventing IEEE-754 mantissa noise."""
    M, L = X.shape
    B = C.shape[0]
    Xs = snap_ties_rows(X, keep, tol=tol)
    xk = np.where(keep[None, :], Xs, 0.0)
    pair_ok = keep[:, None] & keep[None, :]
    diff = xk[:, None, :] - xk[:, :, None]
    scale = np.maximum(1.0, np.max(np.abs(xk), axis=1))[:, None, None]
    diff = np.where(np.abs(diff) <= tol * scale, 0.0, diff)
    Sx = np.where(pair_ok[None, :, :], np.sign(diff), 0.0)
    n_k = int(keep.sum())
    if n_k < 2:
        return np.full((B, M), np.nan, dtype=np.float64)
    eq_cnt = np.sum((Sx == 0.0) & pair_ok[None, :, :], axis=(1, 2))
    has_tie = eq_cnt > n_k
    W_pair = (C[:, :, None] * (w1 * dy)[:, None, :]).reshape(B, L * L)
    num = W_pair @ Sx.reshape(M, L * L).T
    vx = np.broadcast_to(vx_notie[:, None], (B, M)).copy()
    if has_tie.any():
        ti = np.flatnonzero(has_tie)
        Sxt = Sx[ti]
        dxt = (C @ Sxt.transpose(1, 0, 2).reshape(L, len(ti) * L)).reshape(B, len(ti), L)
        vx[:, ti] = np.sum(w1[:, None, :] * dxt * dxt, axis=2)
    den = np.sqrt(vx * vy[:, None])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0.0, num / den, np.nan)


# ==============================================================================
# SECTION 1: TAHOE-100M (9-Metrics, Common/Contrast MSE, R1 Rankings, Tail, Test A, SW480)
# ==============================================================================
def run_tahoe(res_dir: Path, checks: dict) -> None:
    t0 = time.monotonic()
    print("\n=== [Part 1.1] Tahoe-100M Incremental NN Contribution ===", flush=True)
    FA, S, grids, RM = T9M.load_canonical_modules()
    import mechanism_suite as MS
    from block_all import bag_means
    from head import offsets, pool_means
    from stage0_heads import target_file
    from outcome_resolution.data import Fold

    ref_t9m = pd.read_csv(T9M_R01 / "main_108_per_fit.csv", dtype={"seed": str}, float_precision="round_trip")
    ref_t9m_idx = ref_t9m.set_index(["fold", "design", "model", "seed", "arm"])
    ref_folds = pd.read_csv(T9M_R01 / "references_per_fold.csv", float_precision="round_trip").set_index(["fold", "reference"])
    ref_fig1a = pd.read_csv(FIG1A_CSV, float_precision="round_trip")

    # Build Set-B strata (2,087 / 2,009)
    sel02 = pd.read_csv(HRD_R03 / "02_ALL_DRUG_PROGRAM_SELECTION.csv")
    ldp = pd.read_csv(TR_REF / "locked_drug_programs.csv")
    dm = pd.read_parquet(DRUG_META_PATH)
    dm["drug_lower"] = dm["drug"].astype(str).str.lower()
    d93 = sel02[["p_code", "drug"]].drop_duplicates().sort_values("p_code").reset_index(drop=True)
    d93["drug_base"] = d93["drug"].map(strip_conc)
    d93["drug_lower"] = d93["drug_base"].str.lower()
    d93 = d93.merge(dm[["drug_lower", "moa-fine"]], on="drug_lower", how="left").rename(columns={"moa-fine": "moa_fine"})

    setB = sel02[sel02["in_B"].astype(bool)].copy().reset_index(drop=True)
    keys_2009 = set(zip(ldp[ldp.selection == "broad"].fold, ldp[ldp.selection == "broad"].p_code.astype(int), ldp[ldp.selection == "broad"].program))
    keys_433 = set(zip(ldp[ldp.selection == "strict"].fold, ldp[ldp.selection == "strict"].p_code.astype(int), ldp[ldp.selection == "strict"].program))
    keys_81 = set(zip(
        ldp[(ldp.selection == "strict") & ldp.in_D_original_growth.astype(bool)].fold,
        ldp[(ldp.selection == "strict") & ldp.in_D_original_growth.astype(bool)].p_code.astype(int),
        ldp[(ldp.selection == "strict") & ldp.in_D_original_growth.astype(bool)].program,
    ))
    setB["key"] = list(zip(setB["fold"], setB["p_code"].astype(int), setB["program"]))
    setB["in_2009"] = setB["key"].isin(keys_2009)
    setB["in_433"] = setB["key"].isin(keys_433)
    setB["in_81"] = setB["key"].isin(keys_81)
    setB["is_div"] = setB["program"].isin(CELL_DIVISION)
    setB["sign_s"] = np.where(setB["training_control_response"] >= 0.0, 1.0, -1.0)
    setB["sign_x"] = np.where(setB["training_control_response_cross_plate"] >= 0.0, 1.0, -1.0)
    setB["entry_id"] = np.arange(len(setB), dtype=np.int64)
    setB = setB.merge(d93[["p_code", "drug_base", "moa_fine"]], on="p_code", how="left")

    in2009 = setB["in_2009"].to_numpy(bool)
    is_div = setB["is_div"].to_numpy(bool)
    div204 = in2009 & is_div
    rs = setB["training_control_response"].to_numpy(np.float64)
    rx = setB["training_control_response_cross_plate"].to_numpy(np.float64)
    ann = setB["moa_fine"].to_numpy(str) != "unclear"
    db = setB["drug_base"].to_numpy(str)

    strata = [
        ("all_2009", in2009),
        ("all_2009_ann", in2009 & ann),
        ("all_2009_unclear", in2009 & (~ann)),
        ("weak_mod_1183", in2009 & (np.abs(rs) < 0.4)),
        ("weak_mod_ann", in2009 & (np.abs(rs) < 0.4) & ann),
        ("strong_both_826", in2009 & (np.abs(rs) >= 0.4)),
        ("bin_sh_strong_neg", in2009 & (rs <= -0.4)),
        ("bin_sh_mod_neg", in2009 & (rs > -0.4) & (rs <= -0.2)),
        ("bin_sh_near_zero", in2009 & (rs > -0.2) & (rs < 0.2)),
        ("bin_sh_weak_pos", in2009 & (rs >= 0.2) & (rs < 0.4)),
        ("bin_sh_strong_pos", in2009 & (rs >= 0.4)),
        ("bin_xp_strong_neg", in2009 & (rx <= -0.4)),
        ("bin_xp_mod_neg", in2009 & (rx > -0.4) & (rx <= -0.2)),
        ("bin_xp_near_zero", in2009 & (rx > -0.2) & (rx < 0.2)),
        ("bin_xp_weak_pos", in2009 & (rx >= 0.2) & (rx < 0.4)),
        ("bin_xp_strong_pos", in2009 & (rx >= 0.4)),
        ("div_204", div204),
        ("div_204_ann", div204 & ann),
        ("nondiv_1805", in2009 & (~is_div)),
        ("growth_81", setB["in_81"].to_numpy(bool)),
        ("strict_433", setB["in_433"].to_numpy(bool)),
        ("strict_other_352", setB["in_433"].to_numpy(bool) & (~setB["in_81"].to_numpy(bool))),
        ("div_4_ann_pos_onc", div204 & np.isin(db, list(ONC_4_ANN_POS))),
        ("div_5_pos_onc_dar", div204 & np.isin(db, list(ONC_5_POS_DAR))),
        ("div_4_cyt_neg_onc", div204 & np.isin(db, list(ONC_4_CYT_NEG))),
    ]
    n_strata = len(strata)
    drug_arr = setB["drug"].to_numpy(str)
    w_entry_gl = np.zeros((n_strata, len(setB)), dtype=np.float64)
    w_drug_gl = np.zeros((n_strata, len(setB)), dtype=np.float64)
    for si, (_, mk) in enumerate(strata):
        w_entry_gl[si, mk] = 1.0
        idx_m = np.flatnonzero(mk)
        vals, cnts = np.unique(drug_arr[idx_m], return_counts=True)
        dc = dict(zip(vals.tolist(), cnts.tolist()))
        for ei in idx_m:
            w_drug_gl[si, ei] = 1.0 / dc[drug_arr[ei]]

    # Arms for Tahoe:
    # Non-neural deterministic arms (5):
    DET_ARMS = ["Pooled_baseline", "Plate_baseline", "Pooled+unified", "Plate+unified", "Pooled+const"]
    # Model arms per design (4): raw, zero, const (NN contrast only), unified
    MOD_SUB_ARMS = ["raw", "zero", "const", "unified"]

    # 9-metric per-line storage for exact B=10,000 paired bootstrap across F1-F3:
    # per_line_store[fold][arm_key][metric] -> (num_14, den_14)
    per_line_9m: dict[str, dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]] = {f: {} for f in FOLDS_TAHOE}
    per_line_nat: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    m9_fit_rows = []
    ta_rows = []
    sw_rows = []

    # R1 ranking storage:
    # Model arms: 2 designs x 4 sub_arms = 8 model-group arms (each has 4 models x 3 seeds = 12 fits)
    # Deterministic arms: DET_ARMS + sIB_shared + sIB_xplate + Input_bag = 8 det arms
    mod_arm_labels = [f"{d}:{a}" for d in ("Orig", "IR") for a in MOD_SUB_ARMS]
    det_rank_labels = DET_ARMS + ["sIB_shared", "sIB_xplate", "Input_bag"]
    # We also want per-model R1 bootstrap for Orig:unified and IR:unified (8 per-model arms: 2 designs x 4 models)
    per_mod_uni_labels = [f"{d}:unified:{m}" for d in ("Orig", "IR") for m in MODELS_TAHOE]
    boot_rank_names = mod_arm_labels + det_rank_labels + per_mod_uni_labels
    n_rb = len(boot_rank_names)

    acc_e_sum = np.zeros((n_strata, n_rb, BOOT_R1_B), dtype=np.float64)
    acc_e_cnt = np.zeros((n_strata, n_rb, BOOT_R1_B), dtype=np.float64)
    acc_d_sum = np.zeros((n_strata, n_rb, BOOT_R1_B), dtype=np.float64)
    acc_d_cnt = np.zeros((n_strata, n_rb, BOOT_R1_B), dtype=np.float64)
    # Jointly-finite paired delta vs Pooled+unified (handles Plain_baseline's 289 NaNs cleanly!)
    idx_puni_rb = boot_rank_names.index("Pooled+unified")

    pt_rho_mod = np.full((len(setB), len(mod_arm_labels), 4, 3), np.nan, dtype=np.float64)
    pt_t3_mod = np.full((len(setB), len(mod_arm_labels), 4, 3), np.nan, dtype=np.float64)
    pt_b3_mod = np.full((len(setB), len(mod_arm_labels), 4, 3), np.nan, dtype=np.float64)
    pt_cf_mod = np.full((len(setB), len(mod_arm_labels), 4, 3), np.nan, dtype=np.float64)
    pt_det = np.full((len(setB), len(det_rank_labels), 4), np.nan, dtype=np.float64)

    # Tail-risk bootstrap accumulators on all_2009 (B=2,000 subset of BOOT_R1_B for speed, both 4-mod mean & single-fit)
    TAIL_B = 2000
    tail_arms_sf = ["Orig:raw", "IR:raw", "Orig:unified", "IR:unified"]
    tail_arms_det = ["Pooled+unified", "Plate+unified", "sIB_shared", "sIB_xplate"]
    tail_lt0_sf = np.zeros((len(tail_arms_sf), TAIL_B), dtype=np.float64)
    tail_lt02_sf = np.zeros((len(tail_arms_sf), TAIL_B), dtype=np.float64)
    tail_cnt_sf = np.zeros((len(tail_arms_sf), TAIL_B), dtype=np.float64)
    tail_lt0_4m = np.zeros((len(tail_arms_sf), TAIL_B), dtype=np.float64)
    tail_lt02_4m = np.zeros((len(tail_arms_sf), TAIL_B), dtype=np.float64)
    tail_cnt_4m = np.zeros((len(tail_arms_sf), TAIL_B), dtype=np.float64)
    tail_lt0_det = np.zeros((len(tail_arms_det), TAIL_B), dtype=np.float64)
    tail_lt02_det = np.zeros((len(tail_arms_det), TAIL_B), dtype=np.float64)
    tail_cnt_det = np.zeros((len(tail_arms_det), TAIL_B), dtype=np.float64)

    man_df = pd.read_csv(TR_REF / "fit_manifest.csv", dtype={"seed": str})
    man_df = man_df[man_df["design"].isin(["natural", "input-relative"])].copy()
    rc = RM.F["row_correlation"]
    max_da_proj_resid = 0.0
    max_cancelfree_diff = 0.0
    max_parity_t9m = 0.0

    for fi, fold in enumerate(FOLDS_TAHOE):
        tf = time.monotonic()
        fo = Fold.tahoe(fold)
        ctx_keys = fo.context_keys()
        pool = pool_means(fo)
        bags = bag_means(fold)
        with np.load(target_file("natural", fo)) as z:
            tgt, par, pcd, wt = z["target"], z["parent"].astype(int), z["p_code"].astype(int), z["weight"]
            _, off_tr = offsets(tgt, par, pcd, wt, pool, np.ones(tgt.shape[1], bool))
        order = np.array(sorted(off_tr), dtype=np.int64)
        train_keys = [ctx_keys[int(c)] for c in order]
        Y_tr = np.stack([off_tr[int(c)] for c in order], axis=0)
        X_tr = np.stack([bags[("train", k)] for k in train_keys], axis=0)
        lines_tr = np.array([k.split("|")[0] for k in train_keys])
        plates_tr = np.array([k.split("|")[1] for k in train_keys])

        s_fold = S.fold_setup(fold)
        d, D, A0 = s_fold["d"], s_fold["D"], s_fold["A0"].astype(np.float64)
        u = d["u"]
        T = u["truth"].astype(np.float64)
        b_u = d["b"].astype(np.float64)
        r_u = (A0 - b_u).astype(np.float64)
        C_u = d["C"].astype(np.float64)
        DA_raw = T9M.design_aware_raw(s_fold).astype(np.float64) if hasattr(T9M, "design_aware_raw") else (b_u + float(d["kappa"]) * d["r_plate_unit"].astype(np.float64))

        held_keys = sorted(set(u["context"]))
        unit_ctx = pd.Series(np.arange(len(held_keys)), index=held_keys)[u["context"]].to_numpy()
        X_te = np.stack([bags[("heldout", k)] for k in held_keys], axis=0)
        plates_te = np.array([k.split("|")[1] for k in held_keys])

        # Verify ridge plate inference is 28/28 (zero test-metadata dependence)
        pred_pl_ridge = UO.infer_stratum_ridge(X_tr, plates_tr, X_te, penalty=1.0)
        assert np.array_equal(pred_pl_ridge, plates_te), f"Plate inference mismatch on {fold}"

        # Fit frozen canonical unified estimator (min_groups_for_global=4, B-strict inner refit)
        refit_hook = UO.make_refit_offset_hook(tgt, par, pcd, pool, order, lines_tr, weights=wt)
        ufit = UO.fit_unified_offset(
            X_tr, Y_tr, lines_tr, plates_tr,
            refit_hook=refit_hook, feature_mode="unstd", min_groups_for_global=4,
        )
        off_uni_ctx = ufit.predict(X_te, strata_te=plates_te)
        _, _, _ = UO._stratum_center_fit(Y_tr, plates_tr)
        off_const_ctx = np.stack([ufit.y_means[s] for s in plates_te], axis=0)
        off_uni_u = off_uni_ctx[unit_ctx]
        off_const_u = off_const_ctx[unit_ctx]
        del fo, tgt, par, pcd, wt, pool, bags
        gc.collect()

        # Construct non-neural raw predictions & verify zero plate double-counting on Plate+unified!
        DA_rem = DA_raw - D.project_ctx(DA_raw - A0)
        Q_det = {
            "Pooled_baseline": A0,
            "Plate_baseline": DA_raw,
            "Pooled+unified": A0 + off_uni_u,
            "Plate+unified": DA_rem + off_uni_u,
            "Pooled+const": A0 + off_const_u,
        }
        da_proj_resid = float(np.max(np.abs(D.project_ctx(Q_det["Plate+unified"] - A0) - off_uni_u)))
        max_da_proj_resid = max(max_da_proj_resid, da_proj_resid)
        assert da_proj_resid <= 1e-13, f"DA double-counting guard failed: {da_proj_resid}"

        r_bar = RM.training_mean_response(fold)
        ref = T9M.build_references(RM, u, C_u, r_bar)
        tcache = FM.prepare_truth_cache(T, ref, u=u)
        mse_plain = float(ref_folds.loc[(fold, "plain_baseline"), "mse"])
        mse_da = float(ref_folds.loc[(fold, "design_aware_baseline"), "mse"])

        # Verify DA_raw matches references_per_fold.csv to <=1e-12
        uv_da_chk = FM.fast_unit_values(DA_raw, u, ref, tcache, rc, RM.A, RM.pds_rows)
        pl_da_chk = RM.per_line(uv_da_chk, u, ref)
        assert abs(RM.point(pl_da_chk["mse"]) - mse_da) <= 1e-12, "DA_raw mismatch vs references_per_fold.csv"

        # Program matrices for Test A & R1
        W0, orig_names, _ = MS.NC.TL.programs(fold)
        Wf, all_names, _ = MS.HR.programs_all(fold)
        name_to_j = {p: i for i, p in enumerate(all_names)}
        line_u, plate_u, code_u = d["line"], d["plate"], d["code"]
        lines_all = np.array(sorted(set(line_u)))
        lp = np.searchsorted(lines_all, line_u) * 2 + (plate_u == "plate14")
        rows_of = {int(q): np.flatnonzero(code_u == q) for q in np.unique(code_u)}

        g_cls = S.CLASSES[(S.CLASSES.fold == fold) & (S.CLASSES["class"] == "gating") & S.CLASSES.proliferation]
        covered = MS.NC.calibration_drugs(fold)
        pairs = [(int(q), orig_names.index(p)) for q, p in zip(g_cls.p_code, g_cls.program) if p in orig_names and int(q) in covered]
        p_rr = np.concatenate([rows_of[q] for q, _ in pairs])
        p_cc = np.concatenate([np.full(len(rows_of[q]), j) for q, j in pairs])
        p_idx = lp[p_rr]
        p_cnt = np.bincount(p_idx, minlength=2 * len(lines_all)).reshape(-1, 2)
        M_pool = np.bincount(p_idx, weights=((T - C_u) @ W0)[p_rr, p_cc], minlength=2 * len(lines_all)).reshape(-1, 2) / p_cnt

        def fast_test_a(R_W0: np.ndarray) -> float:
            pm = np.bincount(p_idx, weights=R_W0[p_rr, p_cc], minlength=2 * len(lines_all)).reshape(-1, 2) / p_cnt
            return float(0.5 * (MS.HR.rho(pm[:, 0], M_pool[:, 1]) + MS.HR.rho(pm[:, 1], M_pool[:, 0])))

        subB_f = setB[setB["fold"] == fold].reset_index(drop=True)
        Ef = len(subB_f)
        eids = subB_f["entry_id"].to_numpy(np.int64)
        e_j = subB_f["program"].map(name_to_j).to_numpy(np.int64)
        e_q = subB_f["p_code"].to_numpy(np.int64)
        uniq_q = sorted(set(e_q.tolist()))
        q_info = {}
        for q in uniq_q:
            rr = rows_of[q]; idx = lp[rr]
            cnt = np.bincount(idx, minlength=28).reshape(14, 2)
            q_info[q] = (rr, idx, cnt, np.where(cnt > 0, cnt, np.nan))
        q_to_pos = {q: i for i, q in enumerate(uniq_q)}
        e_qpos = np.array([q_to_pos[int(q)] for q in e_q], dtype=np.int64)
        n_prog_all = Wf.shape[1]

        def scatter(R_mat: np.ndarray) -> np.ndarray:
            tmp = np.empty((len(uniq_q), 14, 2, n_prog_all), dtype=np.float64)
            for qi, q in enumerate(uniq_q):
                rr, idx, _, denom = q_info[q]
                arr = np.zeros((28, n_prog_all), dtype=np.float64)
                np.add.at(arr, idx, R_mat[rr])
                tmp[qi] = arr.reshape(14, 2, n_prog_all) / denom[:, :, None]
            return tmp[e_qpos, :, :, e_j]

        keep_f = np.zeros((Ef, 14), dtype=bool)
        for ei in range(Ef):
            _, _, cnt, _ = q_info[int(e_q[ei])]
            keep_f[ei] = (cnt[:, 0] > 0) & (cnt[:, 1] > 0)
        M_f = scatter((T - C_u) @ Wf)
        P_inp_f = scatter(b_u @ Wf)
        sgn_s_f = subB_f["sign_s"].to_numpy(np.float64)
        sgn_x_f = subB_f["sign_x"].to_numpy(np.float64)

        sw_pairs = []
        if fold == "F1":
            idx_sw = int(np.flatnonzero(lines_all == "CVCL_0546")[0])
            idx_hg = int(np.flatnonzero(lines_all == "CVCL_1098")[0])
            for rr_f in ref_fig1a.itertuples(index=False):
                sw_pairs.append((
                    int(rr_f.row), str(rr_f.program), int(rr_f.p_code), str(rr_f.drug_label),
                    orig_names.index(str(rr_f.program)), bool(rr_f.is_darinaparsin_e2f),
                    float(rr_f.diff_orig_refit), float(rr_f.diff_ir),
                    0.5 * (float(rr_f.difference_plate6) + float(rr_f.difference_plate14)),
                ))

        def record_mse_parts_per_line(Xc: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
            """Exact per-line (num_14, den_14) for total, common, and contrast MSE so line bootstrap works on all 3!"""
            err = Xc - T
            c_err = D.project_ctx(err)
            s_err = err - c_err
            w_unit = u["weight"].astype(np.float64)
            idx_l = ref["index"]
            n_l = ref["n"]
            den = np.bincount(idx_l, weights=w_unit, minlength=n_l)
            out_p = {}
            for tag, arr in (("mse_total_chk", err), ("mse_common", c_err), ("mse_contrast", s_err)):
                u_ms = np.mean(arr * arr, axis=1)
                num = np.bincount(idx_l, weights=w_unit * u_ms, minlength=n_l)
                out_p[tag] = (num, den)
            dp = D.parts(err)
            assert abs(float(out_p["mse_common"][0].sum() / den.sum()) - float(dp["common"])) <= 1e-14
            assert abs(float(out_p["mse_contrast"][0].sum() / den.sum()) - float(dp["total"] - dp["common"])) <= 1e-14
            return out_p

        # 1) Score deterministic non-neural baselines
        det_sc_f = np.full((Ef, len(DET_ARMS), 14, 2), np.nan, dtype=np.float64)
        for di_a, aname in enumerate(DET_ARMS):
            Q = Q_det[aname]
            uv = FM.fast_unit_values(Q, u, ref, tcache, rc, RM.A, RM.pds_rows)
            pl = RM.per_line(uv, u, ref)
            Xc = np.maximum(Q, 0.0)
            pl.update(record_mse_parts_per_line(Xc))
            per_line_9m[fold][aname] = pl
            if fold == "F1":
                per_line_nat[aname] = pl
            pts = {m: RM.point(pl[m]) for m in T9M.METRICS}
            pts["mse_common"] = RM.point(pl["mse_common"])
            pts["mse_contrast"] = RM.point(pl["mse_contrast"])
            pts["mse_pct_plain"] = 100.0 * pts["mse"] / mse_plain
            pts["mse_pct_da"] = 100.0 * pts["mse"] / mse_da
            m9_fit_rows.append({"track": "deterministic", "fold": fold, "design": "non_neural", "model": "None", "seed": "det", "arm": aname, **pts})

            # Cancellation-free program delta: max(Q - b_u, -b_u) @ W
            delta_cf = np.maximum(Q - b_u, -b_u)
            delta_std = Xc - b_u
            if aname == "Pooled+unified":
                max_cancelfree_diff = max(max_cancelfree_diff, float(np.max(np.abs((delta_cf @ Wf) - (delta_std @ Wf)))))
            rw0 = delta_cf @ W0
            ta_rows.append({"fold": fold, "design": "non_neural", "model": "None", "seed": "det", "arm": aname, "rho": fast_test_a(rw0)})
            sc_mat = scatter(delta_cf @ Wf)
            # Snap near-constant rows before point metrics
            for p_side in (0, 1):
                for ei in range(Ef):
                    kp = keep_f[ei]
                    v_s = sc_mat[ei, kp, p_side]
                    if len(v_s) > 0 and np.ptp(v_s) <= TIE_TOL * max(1.0, float(np.max(np.abs(v_s)))):
                        sc_mat[ei, kp, p_side] = v_s[0]
            det_sc_f[:, di_a] = sc_mat
            r_v, t3_v, b3_v, cf_v = FM.r1_point_metrics_batch(sc_mat, M_f, keep_f, 3)
            pt_det[eids, di_a, 0] = r_v
            pt_det[eids, di_a, 1] = t3_v
            pt_det[eids, di_a, 2] = b3_v
            pt_det[eids, di_a, 3] = cf_v

            if fold == "F1":
                diffs = []
                for rno, pname, q_pc, dl, j_w0, is_dar, ref_o, ref_i, meas_g in sw_pairs:
                    rr = rows_of[q_pc]; idx = lp[rr]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        val = (np.bincount(idx, weights=rw0[rr, j_w0], minlength=28) / np.bincount(idx, minlength=28)).reshape(14, 2)
                    diffs.append(float(0.5 * (val[idx_sw, 0] + val[idx_sw, 1]) - 0.5 * (val[idx_hg, 0] + val[idx_hg, 1])))
                dar_e2f = [diffs[i] for i, sp in enumerate(sw_pairs) if sp[1] == "HALLMARK_E2F_TARGETS" and sp[2] == 28][0]
                dar_g2m = [diffs[i] for i, sp in enumerate(sw_pairs) if sp[1] == "HALLMARK_G2M_CHECKPOINT" and sp[2] == 28][0]
                sw_rows.append({
                    "design": "non_neural", "model": "None", "arm": aname,
                    "concordant_of_20": int(sum(x > TIE_TOL for x in diffs)),
                    "mean_gap": float(np.mean(diffs)), "min_gap": float(np.min(diffs)),
                    "darinaparsin_E2F_gap": float(dar_e2f), "darinaparsin_G2M_gap": float(dar_g2m),
                })

        # Add sIB_shared, sIB_xplate, Input_bag to pt_det
        for ei in range(Ef):
            kp = keep_f[ei]; eg = int(eids[ei])
            m6, m14 = M_f[ei, kp, 0], M_f[ei, kp, 1]
            m_avg = 0.5 * (m6 + m14)
            ib6, ib14 = P_inp_f[ei, kp, 0], P_inp_f[ei, kp, 1]
            for extra_i, (p6, p14) in enumerate([
                (sgn_s_f[ei] * ib6, sgn_s_f[ei] * ib14),
                (sgn_x_f[ei] * ib6, sgn_x_f[ei] * ib14),
                (ib6, ib14),
            ]):
                pos_d = len(DET_ARMS) + extra_i
                pt_det[eg, pos_d, 0] = 0.5 * (MS.spearman_1d_safe(p6, m14) + MS.spearman_1d_safe(p14, m6))
                pt_det[eg, pos_d, 1] = 0.5 * (MS.topk_precision_tie_safe(p6, m_avg, 3, False)[0] + MS.topk_precision_tie_safe(p14, m_avg, 3, False)[0])
                pt_det[eg, pos_d, 2] = 0.5 * (MS.topk_precision_tie_safe(p6, m_avg, 3, True)[0] + MS.topk_precision_tie_safe(p14, m_avg, 3, True)[0])
                pt_det[eg, pos_d, 3] = MS.concordant_fraction_pair(m6, m14, p6, p14)["concordant_frac"]

        # 2) Score neural network fits (24 main + 12 native on F1)
        P_mod_f = np.full((Ef, len(mod_arm_labels), 4, 3, 14, 2), np.nan, dtype=np.float64)
        sw_store: dict[tuple[str, str, str], list[dict[int, float]]] = {}

        f_man = man_df[man_df["fold"] == fold].sort_values(["design", "model", "seed"])
        fit_queue = [("main", str(r.design), str(r.model), str(r.seed), WORK / str(r.file_under_scsailor_work)) for r in f_man.itertuples(index=False)]
        if fold == "F1":
            for model in MODELS_TAHOE:
                for seed in SEEDS_STR:
                    np_p, _ = T9M._resolve_read_tahoe_path("native", "F1", model, seed)
                    fit_queue.append(("native", "native", model, seed, np_p))

        for track, design, model, seed, fpath in fit_queue:
            P = grids.load(str(fpath), "outer", u).astype(np.float64)
            base_rem = P - D.project_ctx(P - A0)
            d_short = "Orig" if design == "natural" else ("IR" if design == "input-relative" else "native")
            mi = MODELS_TAHOE.index(model)
            si = SEEDS_STR.index(seed)

            for sa_i, sub_a in enumerate(MOD_SUB_ARMS):
                if sub_a == "raw":
                    Q = P
                elif sub_a == "zero":
                    Q = base_rem
                elif sub_a == "const":
                    Q = base_rem + off_const_u
                else:
                    Q = base_rem + off_uni_u
                uv = FM.fast_unit_values(Q, u, ref, tcache, rc, RM.A, RM.pds_rows)
                pl = RM.per_line(uv, u, ref)
                Xc = np.maximum(Q, 0.0)
                pl.update(record_mse_parts_per_line(Xc))
                pts = {m: RM.point(pl[m]) for m in T9M.METRICS}
                pts["mse_common"] = RM.point(pl["mse_common"])
                pts["mse_contrast"] = RM.point(pl["mse_contrast"])
                pts["mse_pct_plain"] = 100.0 * pts["mse"] / mse_plain
                pts["mse_pct_da"] = 100.0 * pts["mse"] / mse_da
                m9_fit_rows.append({"track": track, "fold": fold, "design": design, "model": model, "seed": seed, "arm": sub_a, **pts})

                if track == "main":
                    per_line_9m[fold][f"{d_short}:{sub_a}:{model}:{seed}"] = pl
                    if sub_a == "raw":
                        rrow = ref_t9m_idx.loc[(fold, design, model, seed, "raw_model")]
                        max_parity_t9m = max(max_parity_t9m, max(abs(pts[m] - float(rrow[m])) for m in T9M.METRICS))
                        assert max_parity_t9m <= 1e-6
                    delta_b = Xc - b_u
                    rw0 = delta_b @ W0
                    ta_rows.append({"fold": fold, "design": design, "model": model, "seed": seed, "arm": sub_a, "rho": fast_test_a(rw0)})
                    sc_mat = scatter(delta_b @ Wf)
                    ma_idx = mod_arm_labels.index(f"{d_short}:{sub_a}")
                    P_mod_f[:, ma_idx, mi, si] = sc_mat
                    r_v, t3_v, b3_v, cf_v = FM.r1_point_metrics_batch(sc_mat, M_f, keep_f, 3)
                    pt_rho_mod[eids, ma_idx, mi, si] = r_v
                    pt_t3_mod[eids, ma_idx, mi, si] = t3_v
                    pt_b3_mod[eids, ma_idx, mi, si] = b3_v
                    pt_cf_mod[eids, ma_idx, mi, si] = cf_v

                    if fold == "F1":
                        sw_d = {}
                        for rno, pname, q_pc, dl, j_w0, is_dar, ref_o, ref_i, meas_g in sw_pairs:
                            rr = rows_of[q_pc]; idx = lp[rr]
                            with np.errstate(invalid="ignore", divide="ignore"):
                                val = (np.bincount(idx, weights=rw0[rr, j_w0], minlength=28) / np.bincount(idx, minlength=28)).reshape(14, 2)
                            sw_d[rno] = float(0.5 * (val[idx_sw, 0] + val[idx_sw, 1]) - 0.5 * (val[idx_hg, 0] + val[idx_hg, 1]))
                        sw_store.setdefault((design, model, sub_a), []).append(sw_d)
                else:
                    per_line_nat[f"native:{sub_a}:{model}:{seed}"] = pl
                del Xc
            del P, base_rem

        if fold == "F1":
            for (design, model, sub_a), sds in sw_store.items():
                diffs = [float(np.mean([sd[rno] for sd in sds])) for rno, *_ in sw_pairs]
                dar_e2f = [diffs[i] for i, sp in enumerate(sw_pairs) if sp[1] == "HALLMARK_E2F_TARGETS" and sp[2] == 28][0]
                dar_g2m = [diffs[i] for i, sp in enumerate(sw_pairs) if sp[1] == "HALLMARK_G2M_CHECKPOINT" and sp[2] == 28][0]
                sw_rows.append({
                    "design": design, "model": model, "arm": sub_a,
                    "concordant_of_20": int(sum(x > 0.0 for x in diffs)),
                    "mean_gap": float(np.mean(diffs)), "min_gap": float(np.min(diffs)),
                    "darinaparsin_E2F_gap": float(dar_e2f), "darinaparsin_G2M_gap": float(dar_g2m),
                })

        # 3) R1 paired stratified 14-line bootstrap (B = 5,000) + Tail-risk (B = 2,000)
        Cf = MS.make_boot_counts(14, BOOT_R1_B, [BOOT_R1_SEED, fi])
        We_f = w_entry_gl[:, eids]
        Wd_f = w_drug_gl[:, eids]
        in2009_f = in2009[eids]
        n_ma = len(mod_arm_labels)
        n_mod_rows = n_ma * 12
        idx_tail_sf = [mod_arm_labels.index(a) for a in tail_arms_sf]

        CHUNK = 64
        for c0 in range(0, Ef, CHUNK):
            c1 = min(c0 + CHUNK, Ef)
            cm = c1 - c0
            bv = np.empty((cm, n_rb, BOOT_R1_B), dtype=np.float64)
            bf = np.empty((cm, n_rb, BOOT_R1_B), dtype=np.float64)
            for loc, ei in enumerate(range(c0, c1)):
                kp = keep_f[ei]
                w1 = Cf * kp[None, :]
                tot = w1.sum(axis=1)
                vx_nt = (tot ** 3 - np.sum(w1 ** 3, axis=1)) / 3.0
                pok = kp[:, None] & kp[None, :]
                m6k = np.where(kp, M_f[ei, :, 0], 0.0)
                m14k = np.where(kp, M_f[ei, :, 1], 0.0)
                Sm6 = np.where(pok, np.sign(m6k[None, :] - m6k[:, None]), 0.0)
                Sm14 = np.where(pok, np.sign(m14k[None, :] - m14k[:, None]), 0.0)
                dy6 = Cf @ Sm6; dy14 = Cf @ Sm14
                vy6 = np.sum(w1 * dy6 * dy6, axis=1)
                vy14 = np.sum(w1 * dy14 * dy14, axis=1)

                X6 = np.vstack([
                    P_mod_f[ei, :, :, :, :, 0].reshape(n_mod_rows, 14),
                    det_sc_f[ei, :, :, 0],
                    P_inp_f[ei, :, 0][None, :],
                    -P_inp_f[ei, :, 0][None, :],
                ])
                X14 = np.vstack([
                    P_mod_f[ei, :, :, :, :, 1].reshape(n_mod_rows, 14),
                    det_sc_f[ei, :, :, 1],
                    P_inp_f[ei, :, 1][None, :],
                    -P_inp_f[ei, :, 1][None, :],
                ])
                r6 = fast_spearman_vs_y_tol(X6, dy14, vy14, kp, Cf, w1, tot, vx_nt)
                r14 = fast_spearman_vs_y_tol(X14, dy6, vy6, kp, Cf, w1, tot, vx_nt)
                rxp = 0.5 * (r6 + r14)

                mod_all = rxp[:, :n_mod_rows].reshape(BOOT_R1_B, n_ma, 4, 3)
                # 4-model x 3-seed mean
                mod_12 = mod_all.reshape(BOOT_R1_B, n_ma, 12)
                fm12 = np.isfinite(mod_12); c12 = fm12.sum(axis=2)
                with np.errstate(invalid="ignore", divide="ignore"):
                    mm12 = np.where(c12 > 0, np.where(fm12, mod_12, 0.0).sum(axis=2) / c12, np.nan)
                # Per-model 3-seed means for Orig:unified and IR:unified
                idx_ou = mod_arm_labels.index("Orig:unified")
                idx_iu = mod_arm_labels.index("IR:unified")
                pm_sub = np.concatenate([mod_all[:, idx_ou], mod_all[:, idx_iu]], axis=1)  # (B, 8, 3)
                fm3 = np.isfinite(pm_sub); c3 = fm3.sum(axis=2)
                with np.errstate(invalid="ignore", divide="ignore"):
                    mm_pm = np.where(c3 > 0, np.where(fm3, pm_sub, 0.0).sum(axis=2) / c3, np.nan)

                det_part = rxp[:, n_mod_rows:n_mod_rows + len(DET_ARMS)]
                pos_ib = n_mod_rows + len(DET_ARMS)
                neg_ib = pos_ib + 1
                col_s = pos_ib if sgn_s_f[ei] > 0 else neg_ib
                col_x = pos_ib if sgn_x_f[ei] > 0 else neg_ib
                all_m = np.column_stack([mm12, det_part, rxp[:, col_s], rxp[:, col_x], rxp[:, pos_ib], mm_pm]).T
                ok = np.isfinite(all_m)
                bv[loc] = np.where(ok, all_m, 0.0)
                bf[loc] = ok.astype(np.float64)

                # Tail-risk accumulation on all_2009 (first TAIL_B draws)
                if in2009_f[ei]:
                    sf_sub = mod_12[:TAIL_B, idx_tail_sf, :]  # (TAIL_B, 4_arms, 12_fits)
                    f_sf = np.isfinite(sf_sub)
                    tail_lt0_sf += np.sum(f_sf & (sf_sub < 0.0), axis=2).T
                    tail_lt02_sf += np.sum(f_sf & (sf_sub < -0.2), axis=2).T
                    tail_cnt_sf += np.sum(f_sf, axis=2).T

                    m4_sub = mm12[:TAIL_B, idx_tail_sf]  # (TAIL_B, 4_arms)
                    f_m4 = np.isfinite(m4_sub)
                    tail_lt0_4m += (f_m4 & (m4_sub < 0.0)).T.astype(np.float64)
                    tail_lt02_4m += (f_m4 & (m4_sub < -0.2)).T.astype(np.float64)
                    tail_cnt_4m += f_m4.T.astype(np.float64)

                    det_t = np.column_stack([
                        det_part[:TAIL_B, DET_ARMS.index("Pooled+unified")],
                        det_part[:TAIL_B, DET_ARMS.index("Plate+unified")],
                        rxp[:TAIL_B, col_s],
                        rxp[:TAIL_B, col_x],
                    ])  # (TAIL_B, 4)
                    f_dt = np.isfinite(det_t)
                    tail_lt0_det += (f_dt & (det_t < 0.0)).T.astype(np.float64)
                    tail_lt02_det += (f_dt & (det_t < -0.2)).T.astype(np.float64)
                    tail_cnt_det += f_dt.T.astype(np.float64)

            acc_e_sum += np.einsum("se,eab->sab", We_f[:, c0:c1], bv)
            acc_e_cnt += np.einsum("se,eab->sab", We_f[:, c0:c1], bf)
            acc_d_sum += np.einsum("se,eab->sab", Wd_f[:, c0:c1], bv)
            acc_d_cnt += np.einsum("se,eab->sab", Wd_f[:, c0:c1], bf)

        print(f"  [Tahoe {fold}] done in {time.monotonic()-tf:.1f}s (RSS {rss_mb():.0f} MB)", flush=True)
        del P_mod_f, det_sc_f
        trim_mem()

    # Save Tahoe fit-level 9-metrics, Test A, and SW480 across ALL 4 models + non-neural baselines
    df_m9 = pd.DataFrame(m9_fit_rows)
    df_m9.to_csv(res_dir / "p1_tahoe_9metric_per_fit.csv", index=False)
    pd.DataFrame(ta_rows).to_csv(res_dir / "p1_tahoe_testA.csv", index=False)
    pd.DataFrame(sw_rows).to_csv(res_dir / "p1_tahoe_sw480_all_models.csv", index=False)

    # Compute paired 3-fold B=10,000 14-line bootstrap CIs for Tahoe 9-metrics + total/common/contrast MSE!
    K_f = {
        fold: np.stack([
            np.bincount(p, minlength=14)
            for p in np.random.default_rng(np.random.SeedSequence([BOOT_9M_SEED, fi])).integers(0, 14, size=(BOOT_9M_B, 14))
        ]).astype(np.float64)
        for fi, fold in enumerate(FOLDS_TAHOE)
    }
    ALL_M9_COLS = list(T9M.METRICS) + ["mse_common", "mse_contrast"]

    def boot_curve_arm(fold: str, arm_spec: str, metric: str) -> tuple[float, np.ndarray]:
        Kf = K_f[fold]
        if arm_spec in DET_ARMS:
            num, den = per_line_9m[fold][arm_spec][metric]
            return float(num.sum() / den.sum()), (Kf @ num) / (Kf @ den)
        # Format: "Orig:unified" (4-model mean) or "Orig:unified:State (official)" (1-model 3-seed mean)
        parts = arm_spec.split(":")
        d_s, sub_a = parts[0], parts[1]
        mods = [parts[2]] if len(parts) == 3 else list(MODELS_TAHOE)
        pts_l, b_l = [], []
        for m in mods:
            for s in SEEDS_STR:
                num, den = per_line_9m[fold][f"{d_s}:{sub_a}:{m}:{s}"][metric]
                pts_l.append(float(num.sum() / den.sum()))
                b_l.append((Kf @ num) / (Kf @ den))
        return float(np.mean(pts_l)), np.mean(b_l, axis=0)

    # Summary table of levels + paired contrasts vs Pooled+unified and Plate+unified
    mse_da_3f = float(np.mean([float(ref_folds.loc[(f, "design_aware_baseline"), "mse"]) for f in FOLDS_TAHOE]))
    mse_pl_3f = float(np.mean([float(ref_folds.loc[(f, "plain_baseline"), "mse"]) for f in FOLDS_TAHOE]))

    eval_specs = (
        DET_ARMS
        + ["Orig:raw", "Orig:zero", "Orig:const", "Orig:unified", "IR:raw", "IR:zero", "IR:const", "IR:unified"]
        + [f"Orig:unified:{m}" for m in MODELS_TAHOE]
        + [f"IR:unified:{m}" for m in MODELS_TAHOE]
    )
    level_rows = []
    curves_3f: dict[tuple[str, str], tuple[float, np.ndarray]] = {}
    for spec in eval_specs:
        row = {"arm_spec": spec}
        for m in ALL_M9_COLS:
            f_pts, f_bs = zip(*(boot_curve_arm(f, spec, m) for f in FOLDS_TAHOE))
            pt_3f = float(np.mean(f_pts))
            b_3f = np.mean(f_bs, axis=0)
            curves_3f[(spec, m)] = (pt_3f, b_3f)
            row[m] = pt_3f
            row[f"{m}_ci95_lo"] = float(np.quantile(b_3f, 0.025))
            row[f"{m}_ci95_hi"] = float(np.quantile(b_3f, 0.975))
        row["mse_pct_da"] = 100.0 * row["mse"] / mse_da_3f
        row["mse_pct_plain"] = 100.0 * row["mse"] / mse_pl_3f
        row["common_pct_da"] = 100.0 * row["mse_common"] / mse_da_3f
        row["contrast_pct_da"] = 100.0 * row["mse_contrast"] / mse_da_3f
        level_rows.append(row)
    pd.DataFrame(level_rows).to_csv(res_dir / "p1_tahoe_9metric_levels.csv", index=False)

    contrast_pairs = [
        ("Orig:unified", "Pooled+unified"),
        ("IR:unified", "Pooled+unified"),
        ("Orig:unified", "Plate+unified"),
        ("IR:unified", "Plate+unified"),
        ("Plate+unified", "Pooled+unified"),
        ("IR:unified", "Orig:unified"),
        ("IR:const", "Pooled+const"),
        ("Orig:const", "Pooled+const"),
    ] + [(f"Orig:unified:{m}", "Pooled+unified") for m in MODELS_TAHOE] + [(f"IR:unified:{m}", "Pooled+unified") for m in MODELS_TAHOE] + [(f"IR:unified:{m}", "Plate+unified") for m in MODELS_TAHOE]

    delta_9m_rows = []
    for a1, a2 in contrast_pairs:
        for m in ALL_M9_COLS:
            p1, b1 = curves_3f[(a1, m)]
            p2, b2 = curves_3f[(a2, m)]
            d_pt = p1 - p2
            d_b = b1 - b2
            rec = {
                "contrast": f"{a1} - {a2}", "arm_1": a1, "arm_2": a2, "metric": m,
                "arm_1_val": p1, "arm_2_val": p2,
                "delta": d_pt,
                "ci95_lo": float(np.quantile(d_b, 0.025)),
                "ci95_hi": float(np.quantile(d_b, 0.975)),
            }
            if m in ("mse", "mse_common", "mse_contrast"):
                # Fixed DA & Plain percentage points + direct % ratio vs arm_2
                rec["delta_pp_of_da"] = 100.0 * d_pt / mse_da_3f
                rec["ci95_lo_pp_of_da"] = float(np.quantile(100.0 * d_b / mse_da_3f, 0.025))
                rec["ci95_hi_pp_of_da"] = float(np.quantile(100.0 * d_b / mse_da_3f, 0.975))
                rec["delta_pp_of_plain"] = 100.0 * d_pt / mse_pl_3f
                if m == "mse":
                    dr_b = 100.0 * (b1 - b2) / b2
                    rec["direct_pct_vs_arm2"] = 100.0 * d_pt / p2
                    rec["direct_pct_ci95_lo"] = float(np.quantile(dr_b, 0.025))
                    rec["direct_pct_ci95_hi"] = float(np.quantile(dr_b, 0.975))
            rec["ci95_excludes_0"] = bool(rec["ci95_lo"] > 0.0 or rec["ci95_hi"] < 0.0)
            delta_9m_rows.append(rec)
    pd.DataFrame(delta_9m_rows).to_csv(res_dir / "p1_tahoe_9metric_paired_deltas.csv", index=False)

    # Native F1 separate sensitivity vs F1 Pooled+unified & Plate+unified
    K_nat = np.stack([np.bincount(p, minlength=14) for p in np.random.default_rng(BOOT_9M_SEED).integers(0, 14, size=(BOOT_9M_B, 14))]).astype(np.float64)
    mse_da_f1 = float(ref_folds.loc[("F1", "design_aware_baseline"), "mse"])
    nat_rows = []
    for m_spec in ["4-model mean"] + list(MODELS_TAHOE):
        mods = list(MODELS_TAHOE) if m_spec == "4-model mean" else [m_spec]
        for metric in ("mse", "mse_common", "mse_contrast", "weighted_r2", "weighted_r2_contrast", "cosine_pds"):
            pts_n, bs_n = [], []
            for m in mods:
                for s in SEEDS_STR:
                    num, den = per_line_nat[f"native:unified:{m}:{s}"][metric]
                    pts_n.append(float(num.sum() / den.sum()))
                    bs_n.append((K_nat @ num) / (K_nat @ den))
            p_n, b_n = float(np.mean(pts_n)), np.mean(bs_n, axis=0)
            for ref_a in ("Pooled+unified", "Plate+unified"):
                nr, dr = per_line_nat[ref_a][metric]
                p_r, b_r = float(nr.sum() / dr.sum()), (K_nat @ nr) / (K_nat @ dr)
                db_v = b_n - b_r
                nat_rows.append({
                    "scope": m_spec, "metric": metric, "ref_arm": ref_a,
                    "native_unified": p_n, "ref_val": p_r, "delta": p_n - p_r,
                    "ci95_lo": float(np.quantile(db_v, 0.025)), "ci95_hi": float(np.quantile(db_v, 0.975)),
                    "native_pct_da": 100.0 * p_n / mse_da_f1 if "mse" in metric else np.nan,
                    "ref_pct_da": 100.0 * p_r / mse_da_f1 if "mse" in metric else np.nan,
                })
    pd.DataFrame(nat_rows).to_csv(res_dir / "p1_tahoe_native_f1_vs_non_neural.csv", index=False)

    # Summarize R1 rankings + paired bootstrap deltas vs Pooled+unified & Plate+unified
    with np.errstate(invalid="ignore", divide="ignore"):
        boot_e = np.where(acc_e_cnt > 0, acc_e_sum / acc_e_cnt, np.nan)
        boot_d = np.where(acc_d_cnt > 0, acc_d_sum / acc_d_cnt, np.nan)

    # Point estimates for all boot_rank_names
    pt_rho_all = np.full((len(setB), n_rb), np.nan, dtype=np.float64)
    pt_t3_all = np.full((len(setB), n_rb), np.nan, dtype=np.float64)
    pt_b3_all = np.full((len(setB), n_rb), np.nan, dtype=np.float64)
    pt_cf_all = np.full((len(setB), n_rb), np.nan, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pt_rho_all[:, :len(mod_arm_labels)] = np.nanmean(pt_rho_mod.reshape(len(setB), len(mod_arm_labels), 12), axis=2)
        pt_t3_all[:, :len(mod_arm_labels)] = np.nanmean(pt_t3_mod.reshape(len(setB), len(mod_arm_labels), 12), axis=2)
        pt_b3_all[:, :len(mod_arm_labels)] = np.nanmean(pt_b3_mod.reshape(len(setB), len(mod_arm_labels), 12), axis=2)
        pt_cf_all[:, :len(mod_arm_labels)] = np.nanmean(pt_cf_mod.reshape(len(setB), len(mod_arm_labels), 12), axis=2)
        off_d = len(mod_arm_labels)
        nd = len(det_rank_labels)
        pt_rho_all[:, off_d:off_d + nd] = pt_det[:, :, 0]
        pt_t3_all[:, off_d:off_d + nd] = pt_det[:, :, 1]
        pt_b3_all[:, off_d:off_d + nd] = pt_det[:, :, 2]
        pt_cf_all[:, off_d:off_d + nd] = pt_det[:, :, 3]
        off_pm = off_d + nd
        for di_u, d_s in enumerate(("Orig", "IR")):
            ma_i = mod_arm_labels.index(f"{d_s}:unified")
            for mi in range(4):
                col = off_pm + di_u * 4 + mi
                pt_rho_all[:, col] = np.nanmean(pt_rho_mod[:, ma_i, mi, :], axis=1)
                pt_t3_all[:, col] = np.nanmean(pt_t3_mod[:, ma_i, mi, :], axis=1)
                pt_b3_all[:, col] = np.nanmean(pt_b3_mod[:, ma_i, mi, :], axis=1)
                pt_cf_all[:, col] = np.nanmean(pt_cf_mod[:, ma_i, mi, :], axis=1)

    # Verify 0 NaNs on Pooled+unified, Plate+unified, Orig:unified, IR:unified across all_2009
    nan_counts = {
        a: int(np.sum(~np.isfinite(pt_rho_all[in2009, boot_rank_names.index(a)])))
        for a in ("Pooled_baseline", "Plate_baseline", "Pooled+unified", "Plate+unified", "Orig:unified", "IR:unified")
    }
    assert nan_counts["Pooled+unified"] == 0 and nan_counts["Plate+unified"] == 0
    assert nan_counts["Orig:unified"] == 0 and nan_counts["IR:unified"] == 0

    r1_sum_rows = []
    r1_del_rows = []
    r1_pairs = [
        ("Orig:unified", "Pooled+unified"),
        ("IR:unified", "Pooled+unified"),
        ("Orig:unified", "Plate+unified"),
        ("IR:unified", "Plate+unified"),
        ("Pooled+unified", "sIB_shared"),
        ("Pooled+unified", "sIB_xplate"),
        ("IR:unified", "Orig:unified"),
        ("IR:raw", "Pooled+unified"),
    ] + [(f"IR:unified:{m}", "Pooled+unified") for m in MODELS_TAHOE]

    for si, (sname, mk) in enumerate(strata):
        n_ent = int(mk.sum())
        for wt_name, w_vec, boot_arr in (("entry", w_entry_gl[si], boot_e[si]), ("drug", w_drug_gl[si], boot_d[si])):
            for ai, aname in enumerate(boot_rank_names):
                ok = mk & np.isfinite(pt_rho_all[:, ai])
                ws = float(w_vec[ok].sum())
                rho_pt = float((w_vec[ok] @ pt_rho_all[ok, ai]) / ws) if ws > 0 else np.nan
                ok_t = mk & np.isfinite(pt_t3_all[:, ai])
                t3_pt = float((w_vec[ok_t] @ pt_t3_all[ok_t, ai]) / w_vec[ok_t].sum()) if ok_t.any() else np.nan
                b3_pt = float((w_vec[ok_t] @ pt_b3_all[ok_t, ai]) / w_vec[ok_t].sum()) if ok_t.any() else np.nan
                ok_c = mk & np.isfinite(pt_cf_all[:, ai])
                cf_pt = float((w_vec[ok_c] @ pt_cf_all[ok_c, ai]) / w_vec[ok_c].sum()) if ok_c.any() else np.nan
                bv_a = boot_arr[ai]
                fb = bv_a[np.isfinite(bv_a)]
                r1_sum_rows.append({
                    "stratum": sname, "n_entries": n_ent, "weighting": wt_name, "arm": aname,
                    "n_finite": int(ok.sum()),
                    "rho": rho_pt,
                    "rho_ci95_lo": float(np.quantile(fb, 0.025)) if len(fb) else np.nan,
                    "rho_ci95_hi": float(np.quantile(fb, 0.975)) if len(fb) else np.nan,
                    "top3": t3_pt, "bot3": b3_pt, "concordant": cf_pt,
                })
            for a1, a2 in r1_pairs:
                i1, i2 = boot_rank_names.index(a1), boot_rank_names.index(a2)
                pok = mk & np.isfinite(pt_rho_all[:, i1]) & np.isfinite(pt_rho_all[:, i2])
                ws = float(w_vec[pok].sum())
                d_pt = float((w_vec[pok] @ (pt_rho_all[pok, i1] - pt_rho_all[pok, i2])) / ws) if ws > 0 else np.nan
                db_v = boot_arr[i1] - boot_arr[i2]
                fdb = db_v[np.isfinite(db_v)]
                lo = float(np.quantile(fdb, 0.025)) if len(fdb) else np.nan
                hi = float(np.quantile(fdb, 0.975)) if len(fdb) else np.nan
                r1_del_rows.append({
                    "stratum": sname, "n_entries": n_ent, "weighting": wt_name,
                    "contrast": f"{a1} - {a2}", "arm_1": a1, "arm_2": a2,
                    "delta_rho": d_pt, "ci95_lo": lo, "ci95_hi": hi,
                    "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                })

    pd.DataFrame(r1_sum_rows).to_csv(res_dir / "p1_tahoe_r1_rankings.csv", index=False)
    pd.DataFrame(r1_del_rows).to_csv(res_dir / "p1_tahoe_r1_paired_deltas.csv", index=False)

    # Tail-risk summary on all_2009 (both 12-fit single-fit and 4-model mean vs deterministic Pooled+unified)
    tail_rows = []
    pt_sf_map = {}
    pt_4m_map = {}
    b_lt0_sf_pct = 100.0 * tail_lt0_sf / np.maximum(tail_cnt_sf, 1.0)
    b_lt02_sf_pct = 100.0 * tail_lt02_sf / np.maximum(tail_cnt_sf, 1.0)
    b_lt0_4m_pct = 100.0 * tail_lt0_4m / np.maximum(tail_cnt_4m, 1.0)
    b_lt02_4m_pct = 100.0 * tail_lt02_4m / np.maximum(tail_cnt_4m, 1.0)
    b_lt0_dt_pct = 100.0 * tail_lt0_det / np.maximum(tail_cnt_det, 1.0)
    b_lt02_dt_pct = 100.0 * tail_lt02_det / np.maximum(tail_cnt_det, 1.0)

    for k, aname in enumerate(tail_arms_sf):
        mi_a = mod_arm_labels.index(aname)
        sf_vals = pt_rho_mod[in2009, mi_a].reshape(-1)
        sf_fin = sf_vals[np.isfinite(sf_vals)]
        m4_vals = pt_rho_all[in2009, boot_rank_names.index(aname)]
        m4_fin = m4_vals[np.isfinite(m4_vals)]
        pt_sf_map[aname] = (100.0 * float(np.mean(sf_fin < 0.0)), 100.0 * float(np.mean(sf_fin < -0.2)), float(np.quantile(sf_fin, 0.05)))
        pt_4m_map[aname] = (100.0 * float(np.mean(m4_fin < 0.0)), 100.0 * float(np.mean(m4_fin < -0.2)), float(np.quantile(m4_fin, 0.05)))
        tail_rows.append({"arm": aname, "level": "single_fit_12", "n_obs": len(sf_fin), "pct_lt_0": pt_sf_map[aname][0], "pct_lt_m02": pt_sf_map[aname][1], "p05": pt_sf_map[aname][2]})
        tail_rows.append({"arm": aname, "level": "four_model_mean", "n_obs": len(m4_fin), "pct_lt_0": pt_4m_map[aname][0], "pct_lt_m02": pt_4m_map[aname][1], "p05": pt_4m_map[aname][2]})

    pt_dt_map = {}
    for k, aname in enumerate(tail_arms_det):
        dt_vals = pt_rho_all[in2009, boot_rank_names.index(aname)]
        dt_fin = dt_vals[np.isfinite(dt_vals)]
        pt_dt_map[aname] = (100.0 * float(np.mean(dt_fin < 0.0)), 100.0 * float(np.mean(dt_fin < -0.2)), float(np.quantile(dt_fin, 0.05)))
        tail_rows.append({"arm": aname, "level": "deterministic_1", "n_obs": len(dt_fin), "pct_lt_0": pt_dt_map[aname][0], "pct_lt_m02": pt_dt_map[aname][1], "p05": pt_dt_map[aname][2]})

    # Paired tail differences vs Pooled+unified (both single-fit and 4-model mean!)
    ip_dt = tail_arms_det.index("Pooled+unified")
    for k, aname in enumerate(tail_arms_sf):
        for lvl, pt_t, b0, b02 in (
            ("single_fit_vs_Pooled+unified", pt_sf_map[aname], b_lt0_sf_pct[k] - b_lt0_dt_pct[ip_dt], b_lt02_sf_pct[k] - b_lt02_dt_pct[ip_dt]),
            ("four_model_mean_vs_Pooled+unified", pt_4m_map[aname], b_lt0_4m_pct[k] - b_lt0_dt_pct[ip_dt], b_lt02_4m_pct[k] - b_lt02_dt_pct[ip_dt]),
        ):
            tail_rows.append({
                "arm": f"{aname} - Pooled+unified", "level": lvl, "n_obs": 2009,
                "pct_lt_0": pt_t[0] - pt_dt_map["Pooled+unified"][0],
                "pct_lt_0_ci95_lo": float(np.quantile(b0, 0.025)),
                "pct_lt_0_ci95_hi": float(np.quantile(b0, 0.975)),
                "pct_lt_m02": pt_t[1] - pt_dt_map["Pooled+unified"][1],
                "pct_lt_m02_ci95_lo": float(np.quantile(b02, 0.025)),
                "pct_lt_m02_ci95_hi": float(np.quantile(b02, 0.975)),
                "p05": pt_t[2] - pt_dt_map["Pooled+unified"][2],
            })
    pd.DataFrame(tail_rows).to_csv(res_dir / "p1_tahoe_tail_risk.csv", index=False)

    checks["tahoe_da_proj_max_resid"] = max_da_proj_resid
    checks["tahoe_cancelfree_max_diff"] = max_cancelfree_diff
    checks["tahoe_t9m_max_parity_diff"] = max_parity_t9m
    checks["tahoe_r1_nan_counts_all2009"] = nan_counts
    print(f"[Part 1.1 Tahoe] Complete in {time.monotonic()-t0:.1f}s | nan_counts={nan_counts}", flush=True)


# ==============================================================================
# SECTION 2: PARSE PBMC (Exact 36-NPZ 9-Metrics + Common/Contrast, 5-Model Sec 5, Hallmark)
# ==============================================================================
def run_parse(res_dir: Path, checks: dict) -> None:
    t0 = time.monotonic()
    print("\n=== [Part 1.2] Parse PBMC Incremental NN Contribution ===", flush=True)
    import compute_metrics as CM
    import ifn_solid as PS
    import items_1_3 as PI
    import jean_checks as PJ
    import multimetric_parse as PM
    import pullback_parse as PP
    import wr2_adapted as WA

    GROUPS = ("G1", "G2", "G3")
    HM_B = 5000
    C_don_u, C_don_inv = {}, {}
    for gi, grp in enumerate(GROUPS):
        rng = np.random.default_rng(np.random.SeedSequence([20261217, 33, gi]))
        picks = rng.integers(0, 4, size=(HM_B, 4))
        cd = np.stack([np.bincount(p, minlength=4) for p in picks]).astype(np.float64)
        uc, inv = np.unique(cd, axis=0, return_inverse=True)
        C_don_u[grp] = uc; C_don_inv[grp] = inv

    # Arms for Parse 9-metrics & Hallmark:
    # Deterministic: Pooled_baseline (anchor), Pooled+const, Pooled+unified
    # Model arms (Summary & DeepSets, local_replay & input_relative): raw, zero, const, unified, old_genewise
    PARSE_DET = ["Pooled_baseline", "Pooled+const", "Pooled+unified"]
    PARSE_MOD_SUB = ["raw", "zero", "const", "unified", "old_genewise"]
    hm_arm_names = (
        PARSE_DET
        + [f"replay:{a}" for a in PARSE_MOD_SUB]
        + [f"ir:{a}" for a in PARSE_MOD_SUB]
        + ["Input_bag", "sIB"]
    )
    n_hm_arms = len(hm_arm_names)
    acc_hm: dict[tuple, dict] = {}
    all_hm_keys: set[tuple] = set()

    def get_acc(grp, key, U_g):
        all_hm_keys.add(key)
        gk = (grp, *key)
        a = acc_hm.get(gk)
        if a is None:
            a = {"s": np.zeros((n_hm_arms, U_g)), "c": np.zeros((n_hm_arms, U_g)), "n": 0}
            acc_hm[gk] = a
        return a

    def vec_spearman(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        rx_m = rankdata(X, axis=0); ry_m = rankdata(Y, axis=0)
        dx = rx_m - rx_m.mean(axis=0, keepdims=True); dy = ry_m - ry_m.mean(axis=0, keepdims=True)
        den = np.sqrt((dx * dx).sum(axis=0) * (dy * dy).sum(axis=0))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0.0, (dx * dy).sum(axis=0) / den, np.nan)

    tables_9m: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    donor_off_mse: dict[tuple[str, str], float] = {}
    donor_exact_anchor: dict[str, tuple[float, float, float]] = {}  # donor -> (total, common, specific)
    donor_exact_puni: dict[str, tuple[float, float, float]] = {}
    rc = CM.F["row_correlation"]

    for group in GROUPS:
        g = PM.group_setup(group)
        _, sd = PI.group_data(group)
        tr, he = sd["train"], sd["heldout"]
        u, ui, A_, ctx, w = g["u"], g["ui"], g["u"]["anchor"].astype(np.float64), g["u"]["context"], g["u"]["weight"].astype(np.float64)
        T = u["truth"].astype(np.float64)
        t_labels = [str(x) for x in tr["labels"]]
        h_labels = [str(x) for x in he["labels"]]
        t_donors = np.array([PS.donor(c) for c in t_labels])
        t_ctypes = np.array([PP.cell_type(c) for c in t_labels])
        h_donors = np.array([PS.donor(c) for c in h_labels])
        h_ctypes = np.array([PP.cell_type(c) for c in h_labels])

        X_tr = tr["b"].astype(np.float64)
        Y_tr = tr["o"].astype(np.float64)
        X_te = he["b"].astype(np.float64)

        # Build B-strict refit hook for Parse using frozen UO.fit_unified_offset
        tu = tr["units"]
        t_ci_map = {c: i for i, c in enumerate(t_labels)}
        t_ui = np.array([t_ci_map[str(c)] for c in tu["context"]], dtype=np.int64)
        refit_hook = UO.make_refit_offset_hook(
            tu["truth"].astype(np.float64),
            t_ui,
            tu["p_code"].astype(np.int64),
            {i: tr["C"][i].astype(np.float64) for i in range(len(t_labels))},
            np.arange(len(t_labels), dtype=np.int64),
            t_donors,
            weights=tu["weight"].astype(np.float64),
        )
        ufit = UO.fit_unified_offset(
            X_tr, Y_tr, t_donors, t_ctypes,
            refit_hook=refit_hook, feature_mode="unstd", min_groups_for_global=4,
        )
        off_uni = ufit.predict(X_te, strata_te=h_ctypes)
        off_const = g["K"].astype(np.float64)
        off_old = g["H"].astype(np.float64)
        offs = {
            "zero": np.zeros_like(off_uni),
            "const": off_const,
            "unified": off_uni,
            "old_genewise": off_old,
        }

        O_te_true = he["m"].astype(np.float64)
        w_ctx = np.bincount(ui, weights=w, minlength=len(h_labels))
        for aname, arr in offs.items():
            sq_ctx = np.mean((arr - O_te_true) ** 2, axis=1)
            for dn in sorted(set(h_donors)):
                md = h_donors == dn
                donor_off_mse[(dn, aname)] = float(np.sum(w_ctx[md] * sq_ctx[md]) / np.sum(w_ctx[md]))

        tcache = FM.prepare_truth_cache(T, g["ref"])

        def parse_per_donor_mse_parts(Xc: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
            err = Xc - T
            c_err = PI.ctx_mean(err, ctx, w)[1][ui]
            s_err = err - c_err
            idx_d = g["index"]
            den12 = np.bincount(idx_d, weights=w, minlength=12)
            out_d = {}
            for tag, arr in (("mse_common", c_err), ("mse_contrast", s_err)):
                ums = np.mean(arr * arr, axis=1)
                num12 = np.bincount(idx_d, weights=w * ums, minlength=12)
                out_d[tag] = (num12, den12)
            return out_d

        W_dict = PP.programs(group)
        hm_names = sorted(k for k in W_dict if k.startswith("HALLMARK_"))
        W_mat = np.column_stack([W_dict[k] for k in hm_names]).astype(np.float64)
        n_hm = len(hm_names)
        b_u = X_te[ui]

        # Score deterministic non-neural baselines
        det_W = np.empty((len(PARSE_DET), len(T), n_hm), dtype=np.float64)
        for di_a, dname_a in enumerate(PARSE_DET):
            Q_d = A_ if dname_a == "Pooled_baseline" else (A_ + offs["const"][ui] if dname_a == "Pooled+const" else A_ + offs["unified"][ui])
            uv = FM.fast_unit_values(Q_d, u, g["ref"], tcache, rc, WA, CM.pds_rows)
            pdon = PM.per_donor(uv, u, g["index"])
            Xc_d = np.maximum(Q_d, 0.0)
            pdon.update(parse_per_donor_mse_parts(Xc_d))
            PM.add(tables_9m.setdefault(dname_a, {}), pdon)
            det_W[di_a] = np.maximum(Q_d - b_u, -b_u) @ W_mat
            if dname_a in ("Pooled_baseline", "Pooled+unified"):
                for dn in sorted(set(h_donors)):
                    id_d = PM.DONORS.index(dn)
                    tot_v = float(pdon["mse"][0][id_d] / pdon["mse"][1][id_d])
                    com_v = float(pdon["mse_common"][0][id_d] / pdon["mse_common"][1][id_d])
                    spc_v = float(pdon["mse_contrast"][0][id_d] / pdon["mse_contrast"][1][id_d])
                    if dname_a == "Pooled_baseline":
                        donor_exact_anchor[dn] = (tot_v, com_v, spc_v)
                    else:
                        donor_exact_puni[dn] = (tot_v, com_v, spc_v)

        # Score 12 model NPZ fits for this group
        mod_W = np.empty((2, len(PARSE_MOD_SUB), 2, 3, len(T), n_hm), dtype=np.float64)
        root = PARSE_SUPP if group == "G2" else PARSE_HIST
        for mi, model in enumerate(("summary", "deepsets")):
            mlab = "Summary-statistics" if model == "summary" else "DeepSets"
            for si, s_int in enumerate(PP.SEEDS):
                for di, (dname, folder_tag) in enumerate((("replay", "natural-plain"), ("ir", "natural-input-relative"))):
                    p_npz = root / group / folder_tag / f"{model}-{s_int}" / "PREDICTIONS.npz"
                    Q = PS.read_rows(p_npz, g["keys"])[0].astype(np.float64)
                    base_rem = Q - PI.ctx_mean(Q - A_, ctx, w)[1][ui]
                    for sa_i, sub_a in enumerate(PARSE_MOD_SUB):
                        P_arm = Q if sub_a == "raw" else (base_rem if sub_a == "zero" else base_rem + offs[sub_a][ui])
                        uv = FM.fast_unit_values(P_arm, u, g["ref"], tcache, rc, WA, CM.pds_rows)
                        pdon = PM.per_donor(uv, u, g["index"])
                        Xc = np.maximum(P_arm, 0.0)
                        pdon.update(parse_per_donor_mse_parts(Xc))
                        PM.add(tables_9m.setdefault(f"{dname}:{sub_a}:{mlab}:{s_int}", {}), pdon)
                        mod_W[di, sa_i, mi, si] = (Xc - b_u) @ W_mat

        # Parse Hallmark cross-donor rankings (CA_input_vs_TminusCB_ref)
        all_ctx = sorted(set(h_labels) | set(t_labels))
        ref_map = PJ.reference_means(group, all_ctx)
        h_refm = np.stack([ref_map[c].astype(np.float64) for c in h_labels])
        t_refm = np.stack([ref_map[c].astype(np.float64) for c in t_labels])
        t_C_in = tr["C"].astype(np.float64) @ W_mat
        t_C_ref = t_refm @ W_mat
        t_TW = tu["truth"].astype(np.float64) @ W_mat
        t_pc = tu["p_code"].astype(np.int64)

        hd_list = sorted(set(h_donors.tolist()))
        hd_to_i = {d: i for i, d in enumerate(hd_list)}
        h_ctx_don = np.array([hd_to_i[d] for d in h_donors], dtype=np.int64)
        uc4 = C_don_u[group]
        U_g = uc4.shape[0]
        C_ctx = uc4[:, h_ctx_don]

        h_C_ref_W = h_refm @ W_mat
        h_b_W = X_te @ W_mat
        h_TW = T @ W_mat
        h_pc = u["p_code"].astype(np.int64)
        uniq_pc = sorted(set(t_pc.tolist()) & set(h_pc.tolist()))
        uniq_ct = sorted(set(h_ctypes.tolist()))
        ct_ctx_idx = {ct: np.flatnonzero(h_ctypes == ct) for ct in uniq_ct}
        td_list = sorted(set(t_donors.tolist()))
        td_to_i = {d: i for i, d in enumerate(td_list)}

        n_mod_tot = 2 * len(PARSE_MOD_SUB)
        h_pred_flat = mod_W.reshape(n_mod_tot, 6, len(T), n_hm)

        def accum_hm(scope_m, rt_v, rb, fnames):
            bname = bin_rho_train(rt_v)
            n_det_c = len(PARSE_DET)
            det_r = rb[:, :n_det_c].T  # (3, U_g)
            mod = rb[:, n_det_c:n_det_c + n_mod_tot * 6].reshape(U_g, n_mod_tot, 6)
            fm = np.isfinite(mod); cm = fm.sum(axis=2)
            with np.errstate(invalid="ignore", divide="ignore"):
                mm = np.where(cm > 0, np.where(fm, mod, 0.0).sum(axis=2) / cm, np.nan).T
            pos_ib = n_det_c + n_mod_tot * 6
            sgn_col = pos_ib if rt_v >= 0.0 else (pos_ib + 1)
            v_all = np.vstack([det_r, mm, rb[:, pos_ib][None, :], rb[:, sgn_col][None, :]])
            fa = np.isfinite(v_all)
            vz = np.where(fa, v_all, 0.0); ff = fa.astype(np.float64)
            for fn in fnames:
                for bl in (bname, "all"):
                    ac = get_acc(group, (scope_m, fn, bl), U_g)
                    ac["s"] += vz; ac["c"] += ff; ac["n"] += 1

        for pc_v in uniq_pc:
            t_rows = np.flatnonzero(t_pc == pc_v)
            if len(t_rows) < 5:
                continue
            t_cis = t_ui[t_rows]
            t_tw_p = t_TW[t_rows]
            rt_AB = vec_spearman(t_C_in[t_cis], t_tw_p - t_C_ref[t_cis])
            rel_sc = vec_spearman(t_tw_p - t_C_in[t_cis], t_tw_p - t_C_ref[t_cis])
            ct_mat = {}
            for ct in uniq_ct:
                rm = t_ctypes[t_cis] == ct
                if rm.sum() >= 4:
                    ct_mat[ct] = (np.array([td_to_i[t_donors[c]] for c in t_cis[rm]]), t_tw_p[rm] - t_C_ref[t_cis[rm]])
            rel_xct = np.full(n_hm, np.nan)
            pair_rs = []
            for i1 in range(len(uniq_ct)):
                for i2 in range(i1 + 1, len(uniq_ct)):
                    c1, c2 = uniq_ct[i1], uniq_ct[i2]
                    if c1 in ct_mat and c2 in ct_mat:
                        d1, v1 = ct_mat[c1]; d2, v2 = ct_mat[c2]
                        m1 = {int(d): k for k, d in enumerate(d1)}; m2 = {int(d): k for k, d in enumerate(d2)}
                        sh = sorted(set(m1) & set(m2))
                        if len(sh) >= 4:
                            pair_rs.append(vec_spearman(v1[[m1[d] for d in sh]], v2[[m2[d] for d in sh]]))
            if pair_rs:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    rel_xct = np.nanmean(np.stack(pair_rs, axis=0), axis=0)

            h_rows = np.flatnonzero(h_pc == pc_v)
            if len(h_rows) < 4:
                continue
            h_cis = ui[h_rows]
            keep12 = np.zeros(12, dtype=bool); keep12[h_cis] = True
            if int(keep12.sum()) < 4:
                continue
            Y_ref = np.zeros((12, n_hm))
            Y_ref[h_cis] = h_TW[h_rows] - h_C_ref_W[h_cis]
            X_det12 = np.zeros((len(PARSE_DET), 12, n_hm))
            X_det12[:, h_cis, :] = det_W[:, h_rows, :]
            X_mod12 = np.zeros((n_mod_tot * 6, 12, n_hm))
            X_mod12[:, h_cis, :] = h_pred_flat[:, :, h_rows, :].reshape(n_mod_tot * 6, len(h_rows), n_hm)

            w1 = C_ctx * keep12[None, :]; tot = w1.sum(axis=1)
            vx_nt = (tot ** 3 - np.sum(w1 ** 3, axis=1)) / 3.0
            pok = keep12[:, None] & keep12[None, :]
            for hi in range(n_hm):
                if not np.isfinite(rt_AB[hi]):
                    continue
                fnames = ["all_evaluable"]
                if np.isfinite(rel_sc[hi]) and rel_sc[hi] >= 0.6:
                    fnames.append("train_split_ctrl_r>=0.6")
                if np.isfinite(rel_xct[hi]) and rel_xct[hi] >= 0.4:
                    fnames.append("train_cross_ct_r>=0.4")
                X_all = np.vstack([X_det12[:, :, hi], X_mod12[:, :, hi], h_b_W[:, hi][None, :], -h_b_W[:, hi][None, :]])
                yk = np.where(keep12, Y_ref[:, hi], 0.0)
                Sy = np.where(pok, np.sign(yk[None, :] - yk[:, None]), 0.0)
                dy = C_ctx @ Sy; vy = np.sum(w1 * dy * dy, axis=1)
                rb = fast_spearman_vs_y_tol(X_all, dy, vy, keep12, C_ctx, w1, tot, vx_nt)
                accum_hm("pooled_across_celltypes", float(rt_AB[hi]), rb, fnames)

            for ct in uniq_ct:
                t_rm = t_ctypes[t_cis] == ct
                if int(t_rm.sum()) < 5:
                    continue
                rt_ct = vec_spearman(t_C_in[t_cis[t_rm]], t_tw_p[t_rm] - t_C_ref[t_cis[t_rm]])
                c_idx_h = ct_ctx_idx[ct]
                if not np.all(keep12[c_idx_h]):
                    continue
                d_ord = np.array([hd_to_i[h_donors[ci]] for ci in c_idx_h])
                C4 = uc4[:, d_ord]; tot4 = np.full(U_g, 4.0)
                vx4 = (64.0 - np.sum(C4 ** 3, axis=1)) / 3.0
                k4 = np.ones(4, dtype=bool)
                for hi in range(n_hm):
                    if not np.isfinite(rt_ct[hi]):
                        continue
                    fnames = ["all_evaluable"]
                    if np.isfinite(rel_sc[hi]) and rel_sc[hi] >= 0.6:
                        fnames.append("train_split_ctrl_r>=0.6")
                    if np.isfinite(rel_xct[hi]) and rel_xct[hi] >= 0.4:
                        fnames.append("train_cross_ct_r>=0.4")
                    X_all4 = np.vstack([X_det12[:, c_idx_h, hi], X_mod12[:, c_idx_h, hi], h_b_W[c_idx_h, hi][None, :], -h_b_W[c_idx_h, hi][None, :]])
                    yk4 = Y_ref[c_idx_h, hi]
                    Sy4 = np.sign(yk4[None, :] - yk4[:, None])
                    dy4 = C4 @ Sy4; vy4 = np.sum(C4 * dy4 * dy4, axis=1)
                    rb4 = fast_spearman_vs_y_tol(X_all4, dy4, vy4, k4, C4, C4, tot4, vx4)
                    accum_hm("within_celltype_4donor", float(rt_ct[hi]), rb4, fnames)
        del g, sd, tr, he, mod_W, det_W
        trim_mem()

    # Parse 9-metric B=10,000 paired stratified 12-donor bootstrap (4 donors per group G1, G2, G3)
    rng_p = np.random.default_rng(PM.BOOT_SEED)
    # PM.bootstrap uses stratified 3x4 donor resampling across G1, G2, G3! Verify exact PM.bootstrap helper:
    K12 = PM.draws(BOOT_9M_B) if hasattr(PM, "draws") else np.hstack([
        np.stack([np.bincount(p, minlength=4) for p in rng_p.integers(0, 4, size=(BOOT_9M_B, 4))]).astype(np.float64)
        for _ in range(3)
    ])
    # Note: map donor indices to group donor positions if K12 isn't ordered by group!
    # Even cleaner: generate group-stratified 12-donor counts aligned with PM.DONORS!
    K12_strat = np.zeros((BOOT_9M_B, 12), dtype=np.float64)
    for gi, grp in enumerate(GROUPS):
        g_tmp = PM.group_setup(grp)
        g_dons = sorted({PS.donor(str(c)) for c in set(g_tmp["u"]["context"])})
        g_idx = [PM.DONORS.index(dn) for dn in g_dons]
        rng_g = np.random.default_rng(np.random.SeedSequence([BOOT_9M_SEED, 77, gi]))
        picks = rng_g.integers(0, 4, size=(BOOT_9M_B, 4))
        counts4 = np.stack([np.bincount(p, minlength=4) for p in picks]).astype(np.float64)
        for loc_i, glob_i in enumerate(g_idx):
            K12_strat[:, glob_i] = counts4[:, loc_i]
        del g_tmp

    PARSE_M_COLS = list(PM.METRICS) + ["mse_common", "mse_contrast"]

    def parse_curve(spec: str, metric: str) -> tuple[float, np.ndarray]:
        if spec in PARSE_DET:
            num, den = tables_9m[spec][metric]
            return float(num.sum() / den.sum()), (K12_strat @ num) / (K12_strat @ den)
        parts = spec.split(":")
        d_s, sub_a = parts[0], parts[1]
        mods = [parts[2]] if len(parts) == 3 else ["Summary-statistics", "DeepSets"]
        pts_l, bs_l = [], []
        for m in mods:
            for s_int in PP.SEEDS:
                num, den = tables_9m[f"{d_s}:{sub_a}:{m}:{s_int}"][metric]
                pts_l.append(float(num.sum() / den.sum()))
                bs_l.append((K12_strat @ num) / (K12_strat @ den))
        return float(np.mean(pts_l)), np.mean(bs_l, axis=0)

    p_specs = (
        PARSE_DET
        + [f"{d}:{a}" for d in ("replay", "ir") for a in PARSE_MOD_SUB]
        + [f"{d}:{a}:{m}" for d in ("replay", "ir") for a in ("raw", "unified", "const") for m in ("Summary-statistics", "DeepSets")]
    )
    mse_anch_p = parse_curve("Pooled_baseline", "mse")[0]
    p_lvl_rows = []
    p_curves: dict[tuple[str, str], tuple[float, np.ndarray]] = {}
    for spec in p_specs:
        row = {"arm_spec": spec}
        for m in PARSE_M_COLS:
            pt, bc = parse_curve(spec, m)
            p_curves[(spec, m)] = (pt, bc)
            row[m] = pt
            row[f"{m}_ci95_lo"] = float(np.quantile(bc, 0.025))
            row[f"{m}_ci95_hi"] = float(np.quantile(bc, 0.975))
        row["mse_pct_anchor"] = 100.0 * row["mse"] / mse_anch_p
        row["common_pct_anchor"] = 100.0 * row["mse_common"] / mse_anch_p
        row["contrast_pct_anchor"] = 100.0 * row["mse_contrast"] / mse_anch_p
        p_lvl_rows.append(row)
    pd.DataFrame(p_lvl_rows).to_csv(res_dir / "p1_parse_9metric_levels.csv", index=False)

    p_pairs = [
        ("replay:unified", "Pooled+unified"),
        ("ir:unified", "Pooled+unified"),
        ("ir:unified", "replay:unified"),
        ("replay:unified:Summary-statistics", "Pooled+unified"),
        ("replay:unified:DeepSets", "Pooled+unified"),
        ("ir:unified:Summary-statistics", "Pooled+unified"),
        ("ir:unified:DeepSets", "Pooled+unified"),
    ]
    p_del_rows = []
    for a1, a2 in p_pairs:
        for m in PARSE_M_COLS:
            p1, b1 = p_curves[(a1, m)]
            p2, b2 = p_curves[(a2, m)]
            d_pt = p1 - p2; d_b = b1 - b2
            rec = {
                "contrast": f"{a1} - {a2}", "arm_1": a1, "arm_2": a2, "metric": m,
                "arm_1_val": p1, "arm_2_val": p2, "delta": d_pt,
                "ci95_lo": float(np.quantile(d_b, 0.025)),
                "ci95_hi": float(np.quantile(d_b, 0.975)),
                "ci90_lo": float(np.quantile(d_b, 0.05)),
                "ci90_hi": float(np.quantile(d_b, 0.95)),
            }
            if m in ("mse", "mse_common", "mse_contrast"):
                rec["delta_pp_of_anchor"] = 100.0 * d_pt / mse_anch_p
                rec["ci95_lo_pp_of_anchor"] = float(np.quantile(100.0 * d_b / mse_anch_p, 0.025))
                rec["ci95_hi_pp_of_anchor"] = float(np.quantile(100.0 * d_b / mse_anch_p, 0.975))
                if m == "mse":
                    dr_b = 100.0 * (b1 - b2) / b2
                    rec["direct_pct_vs_arm2"] = 100.0 * d_pt / p2
                    rec["direct_pct_ci95_lo"] = float(np.quantile(dr_b, 0.025))
                    rec["direct_pct_ci95_hi"] = float(np.quantile(dr_b, 0.975))
            rec["ci95_excludes_0"] = bool(rec["ci95_lo"] > 0.0 or rec["ci95_hi"] < 0.0)
            p_del_rows.append(rec)
    pd.DataFrame(p_del_rows).to_csv(res_dir / "p1_parse_9metric_paired_deltas.csv", index=False)

    # Parse 5-Model Section 5 MSE & Contrast MSE (Zero Clipping-Basis Bias!)
    vr5 = pd.read_csv(CPD / "verification/VERIFY_R5_ARMS_DONORS.csv", float_precision="round_trip")
    vr5_s = vr5[vr5["seed"].astype(str).isin(["31002", "31003", "31004"])].copy()
    vr5_s["seed"] = vr5_s["seed"].astype(int)
    model_map = {"summary": "Summary-statistics", "deepsets": "DeepSets", "state": "Attention", "pub_state": "State", "cpa": "CPA"}
    d_names12 = list(PM.DONORS)

    # Note: In VERIFY_R5, `total/shared/specific` store `weight * mse_donor` (`weight = 0.25` per donor in each 4-donor group,
    # verified in expC_finish_ifn_and_sec5.py:130-168)! Dividing by `weight` recovers exact per-donor MSE (`~0.007`).
    # Assert exact equality between VERIFY_R5 summary 31002 `removal` (`total / weight`) and our `replay:zero:Summary-statistics:31002`!
    sr_chk = vr5_s[(vr5_s.model == "summary") & (vr5_s.seed == 31002) & (vr5_s.arm == "removal")].set_index("donor").loc[d_names12]
    num_chk, den_chk = tables_9m["replay:zero:Summary-statistics:31002"]["mse"]
    our_rem_d = num_chk / den_chk
    vr5_rem_d = sr_chk["total"].to_numpy(np.float64) / sr_chk["weight"].to_numpy(np.float64)
    vr5_scale_diff = float(np.max(np.abs(vr5_rem_d - our_rem_d)))
    assert vr5_scale_diff <= 1e-6, f"VERIFY_R5 scale mismatch: {vr5_scale_diff}"

    anch_tot_12 = np.array([donor_exact_anchor[dn][0] for dn in d_names12])
    anch_spc_12 = np.array([donor_exact_anchor[dn][2] for dn in d_names12])
    puni_tot_exact_12 = np.array([donor_exact_puni[dn][0] for dn in d_names12])
    puni_spc_exact_12 = np.array([donor_exact_puni[dn][2] for dn in d_names12])
    delta_off_12 = np.array([donor_off_mse[(dn, "unified")] - donor_off_mse[(dn, "zero")] for dn in d_names12])
    puni_proj_matched = anch_tot_12 + delta_off_12  # matched unclipped-projection basis!

    s5_rows = []
    for mk, mlab in model_map.items():
        sub = vr5_s[vr5_s["model"] == mk]
        orig_tots, rem_tots, rem_spcs = [], [], []
        for s_int in (31002, 31003, 31004):
            so = sub[(sub.seed == s_int) & (sub.arm == "original")].set_index("donor").loc[d_names12]
            sr = sub[(sub.seed == s_int) & (sub.arm == "removal")].set_index("donor").loc[d_names12]
            wo = sr["weight"].to_numpy(np.float64)
            orig_tots.append(so["total"].to_numpy(np.float64) / wo)
            rem_tots.append(sr["total"].to_numpy(np.float64) / wo)
            rem_spcs.append(sr["specific"].to_numpy(np.float64) / wo)
        # Verify unclipped projection accuracy against exact `readers - removal` on Donor1!
        rd1_r = sub[(sub.seed == 31002) & (sub.arm == "readers")].set_index("donor").loc["Donor1"]
        rr1_r = sub[(sub.seed == 31002) & (sub.arm == "removal")].set_index("donor").loc["Donor1"]
        d1_exact_diff = float(rd1_r["total"] / rd1_r["weight"] - rr1_r["total"] / rr1_r["weight"])
        do1 = donor_off_mse[("Donor1", "old_genewise")] - donor_off_mse[("Donor1", "zero")]
        assert abs(d1_exact_diff - do1) <= 1e-4, f"Donor1 projection check failed: {d1_exact_diff} vs {do1}"

        orig_12 = np.mean(orig_tots, axis=0)
        rem_12 = np.mean(rem_tots, axis=0)
        spc_12 = np.mean(rem_spcs, axis=0)
        nn_uni_12 = rem_12 + delta_off_12

        # Matched-basis difference: (NN+uni_proj) - (Plain+uni_proj) == rem_12 - anch_tot_12 identically!
        assert np.max(np.abs((nn_uni_12 - puni_proj_matched) - (rem_12 - anch_tot_12))) <= 1e-15
        d_tot_12 = rem_12 - anch_tot_12
        d_tot_vs_exact_puni_12 = nn_uni_12 - puni_tot_exact_12
        d_spc_12 = spc_12 - anch_spc_12
        b_dtot = (K12_strat @ d_tot_12) / 12.0
        b_dspc = (K12_strat @ d_spc_12) / 12.0
        anch_mean = float(anch_tot_12.mean())
        s5_rows.append({
            "model": mlab,
            "d1_readers_proj_abs_err": abs(d1_exact_diff - do1),
            "anchor_mse_exact": anch_mean,
            "plain_uni_mse_exact": float(puni_tot_exact_12.mean()),
            "plain_uni_mse_proj": float(puni_proj_matched.mean()),
            "nn_orig_mse_exact": float(orig_12.mean()),
            "nn_rem_mse_exact": float(rem_12.mean()),
            "nn_uni_mse_proj": float(nn_uni_12.mean()),
            "nn_uni_pct_anchor_proj": 100.0 * float(nn_uni_12.mean()) / anch_mean,
            "plain_uni_pct_anchor_proj": 100.0 * float(puni_proj_matched.mean()) / anch_mean,
            "plain_uni_pct_anchor_exact": 100.0 * float(puni_tot_exact_12.mean()) / anch_mean,
            "delta_total_mse_matched": float(d_tot_12.mean()),
            "delta_total_mse_vs_exact_puni": float(d_tot_vs_exact_puni_12.mean()),
            "delta_total_pp_of_anchor": 100.0 * float(d_tot_12.mean()) / anch_mean,
            "delta_total_pp_ci95_lo": float(np.quantile(100.0 * b_dtot / anch_mean, 0.025)),
            "delta_total_pp_ci95_hi": float(np.quantile(100.0 * b_dtot / anch_mean, 0.975)),
            "delta_contrast_mse_exact": float(d_spc_12.mean()),
            "delta_contrast_pp_of_anchor": 100.0 * float(d_spc_12.mean()) / anch_mean,
            "delta_contrast_pp_ci95_lo": float(np.quantile(100.0 * b_dspc / anch_mean, 0.025)),
            "delta_contrast_pp_ci95_hi": float(np.quantile(100.0 * b_dspc / anch_mean, 0.975)),
        })
    pd.DataFrame(s5_rows).to_csv(res_dir / "p1_parse_sec5_5models_vs_non_neural.csv", index=False)

    # Summarize Parse Hallmark rankings + paired deltas vs Pooled+unified
    hm_rows = []
    hm_del_rows = []
    for key in sorted(all_hm_keys):
        scope_m, fn, bl = key
        s_tot = np.zeros((n_hm_arms, HM_B), dtype=np.float64)
        c_tot = np.zeros((n_hm_arms, HM_B), dtype=np.float64)
        n_tot = 0
        pt_s = np.zeros(n_hm_arms, dtype=np.float64)
        pt_c = np.zeros(n_hm_arms, dtype=np.float64)
        for grp in GROUPS:
            ac = acc_hm.get((grp, *key))
            if ac is None:
                continue
            n_tot += ac["n"]
            inv = C_don_inv[grp]
            uc = C_don_u[grp]
            i_ones = int(np.flatnonzero(np.all(uc == 1.0, axis=1))[0])
            pt_s += ac["s"][:, i_ones]
            pt_c += ac["c"][:, i_ones]
            s_tot += ac["s"][:, inv]
            c_tot += ac["c"][:, inv]
        if n_tot == 0:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            pts_v = np.where(pt_c > 0, pt_s / pt_c, np.nan)
            bs_v = np.where(c_tot > 0, s_tot / c_tot, np.nan)
        for ai, aname in enumerate(hm_arm_names):
            fb = bs_v[ai][np.isfinite(bs_v[ai])]
            hm_rows.append({
                "scope": scope_m, "filter": fn, "bin": bl, "n_entries": n_tot, "arm": aname,
                "n_finite": int(pt_c[ai]), "rho": float(pts_v[ai]),
                "ci95_lo": float(np.quantile(fb, 0.025)) if len(fb) else np.nan,
                "ci95_hi": float(np.quantile(fb, 0.975)) if len(fb) else np.nan,
            })
        for a1, a2 in [
            ("replay:unified", "Pooled+unified"),
            ("ir:unified", "Pooled+unified"),
            ("ir:raw", "Pooled+unified"),
            ("ir:raw", "ir:unified"),
            ("Pooled+unified", "sIB"),
            ("ir:unified", "sIB"),
        ]:
            i1, i2 = hm_arm_names.index(a1), hm_arm_names.index(a2)
            db_v = bs_v[i1] - bs_v[i2]
            fdb = db_v[np.isfinite(db_v)]
            lo = float(np.quantile(fdb, 0.025)) if len(fdb) else np.nan
            hi = float(np.quantile(fdb, 0.975)) if len(fb) else np.nan
            hm_del_rows.append({
                "scope": scope_m, "filter": fn, "bin": bl, "n_entries": n_tot,
                "contrast": f"{a1} - {a2}", "delta_rho": float(pts_v[i1] - pts_v[i2]),
                "ci95_lo": lo, "ci95_hi": hi,
                "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
            })
    pd.DataFrame(hm_rows).to_csv(res_dir / "p1_parse_hallmark_rankings.csv", index=False)
    pd.DataFrame(hm_del_rows).to_csv(res_dir / "p1_parse_hallmark_paired_deltas.csv", index=False)
    checks["parse_vr5_scale_max_diff"] = vr5_scale_diff
    print(f"[Part 1.2 Parse] Complete in {time.monotonic()-t0:.1f}s", flush=True)


# ==============================================================================
# SECTION 3: GENETIC SCREENS (Replogle-Nadig 4 folds & Jiang et al. 6 folds)
# ==============================================================================
def run_genetic(res_dir: Path, checks: dict) -> None:
    t0 = time.monotonic()
    print("\n=== [Part 1.3] Genetic Screens (Replogle-Nadig & Jiang et al.) Incremental NN Contribution ===", flush=True)
    import pullback_genetic as PG
    import multimetric_genetic as MG
    from repairs_genetic import target_columns
    PG.LEVEL = "L2"

    mm_l2 = pd.read_csv(CPG / "MULTIMETRIC_L2.csv")
    mm_l2["seed_str"] = mm_l2["seed"].astype(str)
    mm_idx = mm_l2.set_index(["dataset", "fold", "model", "seed_str", "arm", "metric"])["value"]

    ALL_FOLDS = {"replogle": ("F1", "F2", "F3", "F4"), "jiang": ("F1", "F2", "F3", "F4", "F5", "F6")}
    MODELS_GEN = ("summary", "deepsets", "attention", "state_official", "cpa")
    SEEDS_GEN = (31002, 31003, 31004)

    mse_rows = []
    m9_rows = []
    replogle_zero_verified = True

    def unit_values_target_masked(pred: np.ndarray, u: dict, ref: dict, idx_t: np.ndarray, col_t: np.ndarray) -> dict:
        """Exact Supp Table 15 convention: mask knocked-down target gene on the 6 correlation/PDS metrics,
        exclude via gene_weight on wR2/wR2_c, retain all 2,000 genes on MSE."""
        x = np.maximum(pred, 0.0)
        t_true, w, ctx = u["truth"], u["weight"], u["context"]
        rc_fn = MG.FROZEN["row_correlation"]
        a_full = x - ref["C"]; b_full = t_true - ref["C"]
        xr_full = x - ref["R"]; tr_full = t_true - ref["R"]
        xy_full = x - ref["ybar"]; ty_full = t_true - ref["ybar"]

        # Mask target gene (idx_t, col_t) by setting masked column to row mean of remaining 1,999 genes
        # for correlation/rank metrics, and zeroing for top-50 / cosine-PDS!
        n, p = x.shape
        mask_2d = np.ones((n, p), dtype=bool)
        if len(idx_t):
            mask_2d[idx_t, col_t] = False

        def masked_corr(u_mat: np.ndarray, v_mat: np.ndarray, spearman: bool = False) -> np.ndarray:
            out = np.full(n, np.nan, dtype=np.float64)
            for i in range(n):
                m_i = mask_2d[i]
                ui_v = u_mat[i, m_i]; vi_v = v_mat[i, m_i]
                if spearman:
                    ui_v = rankdata(ui_v); vi_v = rankdata(vi_v)
                du = ui_v - ui_v.mean(); dv = vi_v - vi_v.mean()
                den = np.sqrt(np.sum(du * du) * np.sum(dv * dv))
                if den > 0.0:
                    out[i] = np.sum(du * dv) / den
            return out

        a_zero = np.where(mask_2d, a_full, 0.0)
        b_zero = np.where(mask_2d, b_full, 0.0)
        return {
            "mse": np.mean((x - t_true) ** 2, axis=1),
            "weighted_r2": MG.A.r2_units(ref["d"], xy_full, ref["gene_weight"]),
            "weighted_r2_contrast": MG.A.r2_units(ref["d"], x - MG.A.context_mean(x, w, ctx), ref["gene_weight"]),
            "pearson_delta": masked_corr(a_full, b_full, False),
            "spearman_delta": masked_corr(a_full, b_full, True),
            "direction_top50": MG.top50(a_zero, b_zero),
            "cosine_pds": MG.pds_rows(a_zero, b_zero, ctx, u["p_code"], w),
            "systema_pearson_delta": masked_corr(xr_full, tr_full, False),
            "systema_pearson_delta_observed": masked_corr(xy_full, ty_full, False),
        }

    for dataset, folds in ALL_FOLDS.items():
        for fold in folds:
            F = PG.load_fold(dataset, fold)
            off_dict, _ = PG.offsets(F)
            tr_keys = sorted(off_dict)
            he_keys = sorted(set(F["held"]["context"]))
            X_tr = np.stack([F["bags"][("train", k)] for k in tr_keys], axis=0)
            Y_tr = np.stack([off_dict[k] for k in tr_keys], axis=0)
            X_te = np.stack([F["bags"][("heldout", k)] for k in he_keys], axis=0)
            lines_tr = np.array([PG.line_of(dataset, k) for k in tr_keys])
            strata_tr = np.array([PG.group_of(dataset, k) for k in tr_keys])
            strata_te = np.array([PG.group_of(dataset, k) for k in he_keys])

            # Build B-strict refit hook using frozen UO.fit_unified_offset (min_groups_for_global=4!)
            tu = F["train"]
            t_kmap = {k: i for i, k in enumerate(tr_keys)}
            t_cid = np.array([t_kmap[c] for c in tu["context"]], dtype=np.int64)
            refit_hook = UO.make_refit_offset_hook(
                tu["truth"].astype(np.float64),
                t_cid,
                tu["p_code"].astype(np.int64),
                {i: F["pool"][k].astype(np.float64) for i, k in enumerate(tr_keys)},
                np.arange(len(tr_keys), dtype=np.int64),
                lines_tr,
                weights=tu["weight"].astype(np.float64),
            )
            ufit = UO.fit_unified_offset(
                X_tr, Y_tr, lines_tr, strata_tr,
                refit_hook=refit_hook, feature_mode="unstd", min_groups_for_global=4,
            )
            off_uni = ufit.predict(X_te, strata_te=strata_te)
            if dataset == "replogle":
                if not np.all(off_uni == 0.0):
                    replogle_zero_verified = False
                assert np.all(off_uni == 0.0), f"Replogle {fold} n=3 guard failed!"

            u = F["held"]
            ctx, w, T = u["context"], u["weight"].astype(np.float64), u["truth"].astype(np.float64)
            w_sum = float(w.sum())
            ctx_to_i = {k: i for i, k in enumerate(he_keys)}
            ui = np.array([ctx_to_i[c] for c in ctx], dtype=np.int64)
            off_u = off_uni[ui]

            anchor_canon = np.stack([F["bags"][("heldout", c)] for c in ctx]) + F["r_input"][u["p_code"]]
            idx_t, col_t = target_columns(dataset, fold, u)
            target_1d = np.full(len(ctx), -1, dtype=np.int64)
            target_1d[idx_t] = col_t
            ref_g = MG.references(dataset, fold, F, target_1d)

            def gen_mse_parts(Xc: np.ndarray) -> tuple[float, float, float]:
                err = Xc - T
                c_d = PG.ctx_mean(err, ctx, w)
                c_e = np.stack([c_d[k] for k in he_keys], axis=0)[ui]
                s_e = err - c_e
                tot_v = float(np.sum(w * np.mean(err * err, axis=1)) / w_sum)
                com_v = float(np.sum(w * np.mean(c_e * c_e, axis=1)) / w_sum)
                spc_v = float(np.sum(w * np.mean(s_e * s_e, axis=1)) / w_sum)
                return tot_v, com_v, spc_v

            # Score Canonical Pooled_baseline & Canonical Pooled+unified
            for can_name, Q_c in (("Canonical_Pooled_baseline", anchor_canon), ("Canonical_Pooled+unified", anchor_canon + off_u)):
                Xc_c = np.maximum(Q_c, 0.0)
                tot_c, com_c, spc_c = gen_mse_parts(Xc_c)
                if can_name == "Canonical_Pooled_baseline":
                    anch_can_tot = tot_c
                mse_rows.append({
                    "dataset": dataset, "fold": fold, "model": "None", "seed": "det", "arm": can_name,
                    "basis": "exact_canonical",
                    "total_mse": tot_c, "common_mse": com_c, "contrast_mse": spc_c,
                    "anchor_mse": anch_can_tot,
                    "total_pct_anchor": 100.0 * tot_c / anch_can_tot,
                    "common_pct_anchor": 100.0 * com_c / anch_can_tot,
                    "contrast_pct_anchor": 100.0 * spc_c / anch_can_tot,
                })
                for conv_name, uv_fn in (
                    ("target_masked_S15", lambda Qv: unit_values_target_masked(Qv, u, ref_g, idx_t, col_t)),
                    ("parity_MULTIMETRIC_L2", lambda Qv: MG.unit_values(Qv, u, ref_g)),
                ):
                    uv = uv_fn(Q_c)
                    pts = {m: MG.weighted(uv[m], w) for m in MG.METRICS}
                    pts["mse_pct_anchor"] = 100.0 * pts["mse"] / anch_can_tot
                    m9_rows.append({"dataset": dataset, "fold": fold, "model": "None", "seed": "det", "arm": can_name, "convention": conv_name, "basis": "exact_canonical", **pts})

            # Load REPAIRS.csv for Replogle exact purged-NPZ lookup!
            rep_df = None
            if dataset == "replogle":
                rep_df = pd.read_csv(GEN_REPAIRS_ROOT / "replogle" / fold / "REPAIRS.csv", float_precision="round_trip")
                rep_df = rep_df[rep_df["level"] == "L2"].copy()
                rep_df["seed_str"] = rep_df["seed"].astype(str)

            for model in MODELS_GEN:
                raws = []
                anchor_own = None
                missing_npz = False
                for s_int in SEEDS_GEN:
                    try:
                        G = MG.held(dataset, fold, model, s_int, F)
                    except (FileNotFoundError, ValueError):
                        missing_npz = True
                        break
                    raws.append(G["raw"].astype(np.float64))
                    if anchor_own is None:
                        anchor_own = G["anchor"].astype(np.float64)
                    del G

                if not missing_npz:
                    assert anchor_own is not None
                    anch_own_tot, anch_own_com, anch_own_spc = gen_mse_parts(np.maximum(anchor_own, 0.0))
                    puni_own_Q = anchor_own + off_u
                    puni_own_tot, puni_own_com, puni_own_spc = gen_mse_parts(np.maximum(puni_own_Q, 0.0))

                    # Record model's own Pooled+unified reference
                    mse_rows.append({
                        "dataset": dataset, "fold": fold, "model": model, "seed": "own_anchor", "arm": "Own_Pooled+unified",
                        "basis": "exact_npz",
                        "total_mse": puni_own_tot, "common_mse": puni_own_com, "contrast_mse": puni_own_spc,
                        "anchor_mse": anch_own_tot,
                        "total_pct_anchor": 100.0 * puni_own_tot / anch_own_tot,
                        "common_pct_anchor": 100.0 * puni_own_com / anch_own_tot,
                        "contrast_pct_anchor": 100.0 * puni_own_spc / anch_own_tot,
                    })
                    for conv_name, uv_fn in (
                        ("target_masked_S15", lambda Qv: unit_values_target_masked(Qv, u, ref_g, idx_t, col_t)),
                        ("parity_MULTIMETRIC_L2", lambda Qv: MG.unit_values(Qv, u, ref_g)),
                    ):
                        uv_po = uv_fn(puni_own_Q)
                        pts_po = {m: MG.weighted(uv_po[m], w) for m in MG.METRICS}
                        pts_po["mse_pct_anchor"] = 100.0 * pts_po["mse"] / anch_own_tot
                        m9_rows.append({"dataset": dataset, "fold": fold, "model": model, "seed": "own_anchor", "arm": "Own_Pooled+unified", "convention": conv_name, "basis": "exact_npz", **pts_po})

                    eval_items = [(str(s), r) for s, r in zip(SEEDS_GEN, raws)] + [("average", np.mean(raws, axis=0))]
                    for skey, P in eval_items:
                        c_d = PG.ctx_mean(P - anchor_own, ctx, w)
                        rem = P - np.stack([c_d[k] for k in he_keys], axis=0)[ui]
                        for aname, Q_m in (("Orig:raw", P), ("Orig:zero", rem), ("Orig:unified", rem + off_u)):
                            tot_m, com_m, spc_m = gen_mse_parts(np.maximum(Q_m, 0.0))
                            mse_rows.append({
                                "dataset": dataset, "fold": fold, "model": model, "seed": skey, "arm": aname,
                                "basis": "exact_npz",
                                "total_mse": tot_m, "common_mse": com_m, "contrast_mse": spc_m,
                                "anchor_mse": anch_own_tot,
                                "total_pct_anchor": 100.0 * tot_m / anch_own_tot,
                                "common_pct_anchor": 100.0 * com_m / anch_own_tot,
                                "contrast_pct_anchor": 100.0 * spc_m / anch_own_tot,
                            })
                            if skey == "average" or aname == "Orig:unified":
                                for conv_name, uv_fn in (
                                    ("target_masked_S15", lambda Qv: unit_values_target_masked(Qv, u, ref_g, idx_t, col_t)),
                                    ("parity_MULTIMETRIC_L2", lambda Qv: MG.unit_values(Qv, u, ref_g)),
                                ):
                                    uv_m = uv_fn(Q_m)
                                    pts_m = {m: MG.weighted(uv_m[m], w) for m in MG.METRICS}
                                    pts_m["mse_pct_anchor"] = 100.0 * pts_m["mse"] / anch_own_tot
                                    m9_rows.append({"dataset": dataset, "fold": fold, "model": model, "seed": skey, "arm": aname, "convention": conv_name, "basis": "exact_npz", **pts_m})
                else:
                    # Exact Replogle purged-NPZ lookup from REPAIRS.csv & MULTIMETRIC_L2.csv (off_uni == 0 identically!)
                    assert dataset == "replogle" and rep_df is not None
                    sub_r = rep_df[rep_df["model"] == model]
                    ra_avg = sub_r[(sub_r["seed_str"] == "average") & (sub_r["arm"] == "anchor")].iloc[0]
                    anch_own_tot = float(ra_avg["total"])
                    mse_rows.append({
                        "dataset": dataset, "fold": fold, "model": model, "seed": "own_anchor", "arm": "Own_Pooled+unified",
                        "basis": "exact_REPAIRS_csv_off_zero",
                        "total_mse": float(ra_avg["total"]), "common_mse": float(ra_avg["common"]), "contrast_mse": float(ra_avg["difference"]),
                        "anchor_mse": anch_own_tot,
                        "total_pct_anchor": 100.0,
                        "common_pct_anchor": 100.0 * float(ra_avg["common"]) / anch_own_tot,
                        "contrast_pct_anchor": 100.0 * float(ra_avg["difference"]) / anch_own_tot,
                    })
                    for skey in [str(s) for s in SEEDS_GEN] + ["average"]:
                        for our_a, csv_a in (("Orig:raw", "original"), ("Orig:zero", "removal"), ("Orig:unified", "removal")):
                            rr_c = sub_r[(sub_r["seed_str"] == skey) & (sub_r["arm"] == csv_a)].iloc[0]
                            ra_c = sub_r[(sub_r["seed_str"] == skey) & (sub_r["arm"] == "anchor")].iloc[0]
                            a_tot_s = float(ra_c["total"])
                            mse_rows.append({
                                "dataset": dataset, "fold": fold, "model": model, "seed": skey, "arm": our_a,
                                "basis": "exact_REPAIRS_csv_off_zero",
                                "total_mse": float(rr_c["total"]), "common_mse": float(rr_c["common"]), "contrast_mse": float(rr_c["difference"]),
                                "anchor_mse": a_tot_s,
                                "total_pct_anchor": float(rr_c["total_pct_of_anchor"]),
                                "common_pct_anchor": 100.0 * float(rr_c["common"]) / a_tot_s,
                                "contrast_pct_anchor": 100.0 * float(rr_c["difference"]) / a_tot_s,
                            })
                            if skey == "average" or our_a == "Orig:unified":
                                pts_m = {}
                                for m in MG.METRICS:
                                    val = float(mm_idx.loc[(dataset, fold, model, skey, csv_a, m)])
                                    if m == "mse":
                                        pts_m["mse_pct_anchor"] = val
                                        pts_m["mse"] = val * a_tot_s / 100.0
                                    else:
                                        pts_m[m] = val
                                m9_rows.append({"dataset": dataset, "fold": fold, "model": model, "seed": skey, "arm": our_a, "convention": "parity_MULTIMETRIC_L2", "basis": "exact_MULTIMETRIC_L2_off_zero", **pts_m})
            del F
            trim_mem()

    df_gmse = pd.DataFrame(mse_rows)
    df_gm9 = pd.DataFrame(m9_rows)
    df_gmse.to_csv(res_dir / "p1_genetic_mse_parts_per_fit.csv", index=False)
    df_gm9.to_csv(res_dir / "p1_genetic_9metric_per_fit.csv", index=False)

    # Build clean fold-level paired summary: (Orig:unified) - (Own_Pooled+unified) across all 5 models & 5-model mean
    g_sum_rows = []
    for dataset in ("replogle", "jiang"):
        n_f = 4 if dataset == "replogle" else 6
        sub_d = df_gmse[df_gmse["dataset"] == dataset]
        for basis_s in ("seed_mean", "average"):
            for m_scope in ["5-model mean"] + list(MODELS_GEN):
                mods = list(MODELS_GEN) if m_scope == "5-model mean" else [m_scope]
                f_tot_d, f_com_d, f_spc_d, f_nn_pct, f_pl_pct = [], [], [], [], []
                for fold in ALL_FOLDS[dataset]:
                    nn_t, nn_c, nn_s, pl_t, pl_c, pl_s = [], [], [], [], [], []
                    for m in mods:
                        po = sub_d[(sub_d.fold == fold) & (sub_d.model == m) & (sub_d.arm == "Own_Pooled+unified")].iloc[0]
                        if basis_s == "average":
                            rn = sub_d[(sub_d.fold == fold) & (sub_d.model == m) & (sub_d.arm == "Orig:unified") & (sub_d.seed == "average")].iloc[0]
                            nn_t.append(float(rn["total_pct_anchor"])); nn_c.append(float(rn["common_pct_anchor"])); nn_s.append(float(rn["contrast_pct_anchor"]))
                        else:
                            rns = sub_d[(sub_d.fold == fold) & (sub_d.model == m) & (sub_d.arm == "Orig:unified") & (sub_d.seed.isin(["31002", "31003", "31004"]))]
                            nn_t.append(float(rns["total_pct_anchor"].mean())); nn_c.append(float(rns["common_pct_anchor"].mean())); nn_s.append(float(rns["contrast_pct_anchor"].mean()))
                        pl_t.append(float(po["total_pct_anchor"])); pl_c.append(float(po["common_pct_anchor"])); pl_s.append(float(po["contrast_pct_anchor"]))
                    f_nn_pct.append(float(np.mean(nn_t))); f_pl_pct.append(float(np.mean(pl_t)))
                    f_tot_d.append(float(np.mean(nn_t) - np.mean(pl_t)))
                    f_com_d.append(float(np.mean(nn_c) - np.mean(pl_c)))
                    f_spc_d.append(float(np.mean(nn_s) - np.mean(pl_s)))
                g_sum_rows.append({
                    "dataset": dataset, "n_folds": n_f, "basis": basis_s, "model_scope": m_scope,
                    "nn_unified_pct_anchor": float(np.mean(f_nn_pct)),
                    "pooled_unified_pct_anchor": float(np.mean(f_pl_pct)),
                    "delta_total_pp_anchor": float(np.mean(f_tot_d)),
                    "delta_common_pp_anchor": float(np.mean(f_com_d)),
                    "delta_contrast_pp_anchor": float(np.mean(f_spc_d)),
                    "folds_nn_lower_total_mse": int(sum(x < 0.0 for x in f_tot_d)),
                    "folds_nn_lower_contrast_mse": int(sum(x < 0.0 for x in f_spc_d)),
                    "fold_min_delta_total_pp": float(np.min(f_tot_d)),
                    "fold_max_delta_total_pp": float(np.max(f_tot_d)),
                })
    pd.DataFrame(g_sum_rows).to_csv(res_dir / "p1_genetic_summary_vs_non_neural.csv", index=False)

    checks["replogle_n3_guard_exact_zero"] = replogle_zero_verified
    print(f"[Part 1.3 Genetic] Complete in {time.monotonic()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res_dir = args.out / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    checks: dict = {}
    run_tahoe(res_dir, checks)
    run_parse(res_dir, checks)
    run_genetic(res_dir, checks)
    checks["part1_wall_sec"] = float(time.monotonic() - t0)
    checks["part1_peak_rss_mb"] = rss_mb()
    (res_dir / "p1_checks.json").write_text(json.dumps(checks, indent=2))
    print(f"\n=== [Part 1 ALL COMPLETE] wall={checks['part1_wall_sec']:.1f}s, peak_rss={checks['part1_peak_rss_mb']:.1f} MB ===", flush=True)


if __name__ == "__main__":
    main()
