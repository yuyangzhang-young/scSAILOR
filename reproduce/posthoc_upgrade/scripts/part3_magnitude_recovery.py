#!/usr/bin/env python3
"""Part 3 (Jean Request #3): Demonstrate recovery of biological response magnitude as well as rankings.

Systematically evaluates response-magnitude recovery across cell lines/donors, drugs/cytokines,
biological programs, and the 2x2 (shared offset x neural contrast) factorial:
  1. Synthetic noisy-plate Oracle verification of EIV-free M1 (beta_raw vs beta_rep),
     M2 (ratio-of-sums kappa_emp, b_emp, Q_bio = 2*kappa_emp - b_emp^2), and
     M3 (cross-plate split-selected extreme-line gap G_pred vs G_meas, zero winner's curse).
  2. Level A (cohort drug-mean & within-context total drug response amplitude) vs
     Level B (between-cell-line / between-donor response difference amplitude).
  3. Complete SW480 vs HepG2/C3A 2x2 component decomposition across ALL 4 neural architectures
     and non-neural baselines (explaining why IR:const predicts +0.0111 [20/20] while the
     93-drug shared offset subtracts -0.0059 on colorectal SW480 -> +0.0052 [18/20] vs +0.0431 measured).
  4. System-wide Tahoe-100M Level-B magnitude recovery (M1, M2 [std & nat, single-fit & 4-model ensemble], M3),
     quantitative cross-plate demeaned error accompaniment (Delta_MSE_xp vs Delta_rho),
     4-part orthogonal WLS 45-program MSE decomposition, and post-hoc amplitude multiplier sweep gamma.
  5. 4-axis underestimation audit across cell lines (42 lines + 14-rank cross-plate calibration curve),
     drugs (93 drugs by training selectivity tertiles, rho_train bins, MOA), and 45 Hallmark programs.
  6. Parse PBMC cross-donor magnitude recovery on IFN-alpha/gamma and 50 Hallmark programs
     using disjoint split controls (C_in vs C_ref).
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
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
STUDY = Path(os.environ.get("SCSAILOR_STUDY_ROOT", "."))
DELIV = STUDY / "deliverables"
WORK = Path(os.environ.get("SCSAILOR_WORK_ROOT", "work"))
os.environ.setdefault("SCSAILOR_DATA", str(WORK / "data-roots/public-root-names2"))

T9M_DIR = DELIV / "scsailor-tahoe-nine-metrics-20261217"
MS_DIR = DELIV / "scsailor-mechanism-suite-20261217"
CPD = DELIV / "context-pullback-parse-20261110"

HRD_R03 = DELIV / "scsailor-hallmark-ranking-20261213/runs/hallmark-ranking-20261213-r03"
TR_REF = DELIV / "scsailor-tahoe-rescore-20261216/reference"
DRUG_META_PATH = WORK / "external-tahoe-drug-metadata-20261110/drug_metadata.parquet"
CELL_META_PATH = WORK / "external-cellosaurus-20261109/cell_line_metadata.parquet"
FIG1A_CSV = WORK / "scSAILOR_WSL_rescore_20261216/fig_preview/Fig_S_mechanism_and_fig1a_source_data_c.csv"
PARSE_HIST = WORK / "context-pullback-parse-20261110/runs"
PARSE_SUPP = WORK / "scsailor-nc-supplemental-20261212/runs/parse"

for p in (HERE, T9M_DIR, MS_DIR, CPD, DELIV / "supp-weighted-r2-20261023", DELIV / "fig2-extra-metrics-20261009"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scsailor.resolution import unified_offset as UO
import rescore_tahoe_nine_metrics as T9M

FOLDS_TAHOE = ("F1", "F2", "F3")
MODELS_TAHOE = ("Summary-statistics", "DeepSets", "Attention", "State (official)")
SEEDS_STR = ("31002", "31003", "31004")
CELL_DIVISION = {"HALLMARK_E2F_TARGETS", "HALLMARK_G2M_CHECKPOINT", "HALLMARK_MITOTIC_SPINDLE"}
GAMMA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0)
BOOT_MAG_B = 2000
BOOT_MAG_SEED = 20261219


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


# ==============================================================================
# STEP 0: SYNTHETIC NOISY-PLATE ORACLE UNIT TEST (Verifies Zero EIV / Winner's Curse)
# ==============================================================================
def run_synthetic_oracle_test() -> dict:
    rng = np.random.default_rng(20261219)
    E, L = 800, 14
    mu = rng.normal(0.0, 0.05, size=(E, L))
    mu -= mu.mean(axis=1, keepdims=True)
    eps0 = rng.normal(0.0, 0.05, size=(E, L))
    eps1 = rng.normal(0.0, 0.05, size=(E, L))
    y0 = mu + eps0
    y1 = mu + eps1
    y0 -= y0.mean(axis=1, keepdims=True)
    y1 -= y1.mean(axis=1, keepdims=True)

    c_rep = np.sum(y0 * y1, axis=1) / (L - 1)
    v_meas = 0.5 * (np.sum(y0 * y0, axis=1) + np.sum(y1 * y1, axis=1)) / (L - 1)
    beta_rep = float(c_rep.sum() / v_meas.sum())

    res = {"beta_rep_expected_approx_0p5": beta_rep, "cases": {}}
    for k_true in (0.0, 0.25, 0.5, 1.0):
        x0 = k_true * mu
        x1 = k_true * mu
        c_pred = 0.5 * (np.sum(x0 * y1, axis=1) + np.sum(x1 * y0, axis=1)) / (L - 1)
        v_pred = 0.5 * (np.sum(x0 * x0, axis=1) + np.sum(x1 * x1, axis=1)) / (L - 1)
        beta_raw = float(c_pred.sum() / v_meas.sum())
        kappa_emp = float(c_pred.sum() / c_rep.sum())
        b_emp = float(np.sqrt(max(v_pred.sum(), 0.0) / c_rep.sum()))
        q_bio = float(2.0 * kappa_emp - b_emp * b_emp)

        # Split-selected vs naive average-selected top-3/bottom-3 gap
        ord0 = np.argsort(y0, axis=1)
        ord1 = np.argsort(y1, axis=1)
        g_m_split, g_p_split = [], []
        g_m_naive, g_p_naive = [], []
        ym = 0.5 * (y0 + y1)
        xm = 0.5 * (x0 + x1)
        ord_m = np.argsort(ym, axis=1)
        for e in range(E):
            b1, t1 = ord1[e, :3], ord1[e, -3:]
            b0, t0 = ord0[e, :3], ord0[e, -3:]
            gm = 0.5 * ((y0[e, t1].mean() - y0[e, b1].mean()) + (y1[e, t0].mean() - y1[e, b0].mean()))
            gp = 0.5 * ((x0[e, t1].mean() - x0[e, b1].mean()) + (x1[e, t0].mean() - x1[e, b0].mean()))
            g_m_split.append(gm); g_p_split.append(gp)
            bm, tm = ord_m[e, :3], ord_m[e, -3:]
            g_m_naive.append(ym[e, tm].mean() - ym[e, bm].mean())
            g_p_naive.append(xm[e, tm].mean() - xm[e, bm].mean())
        ratio_split = float(np.sum(g_p_split) / np.sum(g_m_split))
        ratio_naive = float(np.sum(g_p_naive) / np.sum(g_m_naive))
        q_true = 2.0 * k_true - k_true * k_true
        assert abs(kappa_emp - k_true) <= 0.025, f"Synthetic kappa_emp failed: {kappa_emp} vs {k_true}"
        assert abs(q_bio - q_true) <= 0.025, f"Synthetic Q_bio failed: {q_bio} vs {q_true}"
        assert abs(ratio_split - k_true) <= 0.025, f"Synthetic split gap failed: {ratio_split} vs {k_true}"
        res["cases"][str(k_true)] = {
            "beta_raw_attenuated": beta_raw,
            "kappa_emp_debiased": kappa_emp,
            "b_emp_debiased": b_emp,
            "q_bio_debiased": q_bio,
            "q_bio_true": q_true,
            "split_gap_ratio_unbiased": ratio_split,
            "naive_avg_gap_ratio_winners_curse": ratio_naive,
        }
    return res


# ==============================================================================
# HELPER: VECTORIZED PER-ENTRY CROSS-PLATE COVARIANCES & WEIGHTED BOOTSTRAP MOMENTS
# ==============================================================================
def entry_moments_boot(
    X: np.ndarray,      # (E, 14, 2) predicted response
    Y: np.ndarray,      # (E, 14, 2) measured response
    keep: np.ndarray,   # (E, 14) boolean mask of dual-plate lines
    W_boot: np.ndarray, # (B+1, 14) row 0 = ones(14), rows 1..B = multiset counts
) -> dict[str, np.ndarray]:
    """Exact weighted between-line cross-plate covariances across all B+1 bootstrap draws!
    Returns arrays of shape (E, B+1):
      c_rep, v_meas, c_pred, v_pred1p, mse_xp
    using unbiased denominator sum(w) - sum(w^2)/sum(w) on each draw (equals n_e - 1 on draw 0!).
    """
    # Mask invalid lines to 0
    W_ek = W_boot[None, :, :] * keep[:, None, :]  # (E, B+1, 14)
    sw = np.sum(W_ek, axis=2)                     # (E, B+1)
    sw2 = np.sum(W_ek * W_ek, axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        denom = sw - np.where(sw > 0, sw2 / sw, 0.0)  # equals n_e - 1 when W=1!
        valid = denom > 1e-9

        x0 = np.where(keep, X[:, :, 0], 0.0)
        x1 = np.where(keep, X[:, :, 1], 0.0)
        y0 = np.where(keep, Y[:, :, 0], 0.0)
        y1 = np.where(keep, Y[:, :, 1], 0.0)

        mx0 = np.einsum("ebl,el->eb", W_ek, x0) / np.where(sw > 0, sw, 1.0)
        mx1 = np.einsum("ebl,el->eb", W_ek, x1) / np.where(sw > 0, sw, 1.0)
        my0 = np.einsum("ebl,el->eb", W_ek, y0) / np.where(sw > 0, sw, 1.0)
        my1 = np.einsum("ebl,el->eb", W_ek, y1) / np.where(sw > 0, sw, 1.0)

        dx0 = x0[:, None, :] - mx0[:, :, None]
        dx1 = x1[:, None, :] - mx1[:, :, None]
        dy0 = y0[:, None, :] - my0[:, :, None]
        dy1 = y1[:, None, :] - my1[:, :, None]

        s_y0y1 = np.sum(W_ek * dy0 * dy1, axis=2)
        s_y0y0 = np.sum(W_ek * dy0 * dy0, axis=2)
        s_y1y1 = np.sum(W_ek * dy1 * dy1, axis=2)
        s_x0y1 = np.sum(W_ek * dx0 * dy1, axis=2)
        s_x1y0 = np.sum(W_ek * dx1 * dy0, axis=2)
        s_x0x0 = np.sum(W_ek * dx0 * dx0, axis=2)
        s_x1x1 = np.sum(W_ek * dx1 * dx1, axis=2)

        d_safe = np.where(valid, denom, np.nan)
        c_rep = s_y0y1 / d_safe
        v_meas = 0.5 * (s_y0y0 + s_y1y1) / d_safe
        c_pred = 0.5 * (s_x0y1 + s_x1y0) / d_safe
        v_pred1p = 0.5 * (s_x0x0 + s_x1x1) / d_safe
        mse_xp = v_meas + v_pred1p - 2.0 * c_pred
    return {
        "c_rep": c_rep,
        "v_meas": v_meas,
        "c_pred": c_pred,
        "v_pred1p": v_pred1p,
        "mse_xp": mse_xp,
    }


def split_extreme_gaps_boot(
    X: np.ndarray,      # (E, 14, 2)
    Y: np.ndarray,      # (E, 14, 2)
    keep: np.ndarray,   # (E, 14)
    W_boot: np.ndarray, # (B+1, 14)
    k_ext: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-plate split-selected extreme-line gap (select top-k/bot-k weighted lines on plate 1,
    read out on plate 0, and vice versa) across B+1 bootstrap draws! Zero winner's curse."""
    E = X.shape[0]
    Bp1 = W_boot.shape[0]
    gm_out = np.full((E, Bp1), np.nan, dtype=np.float64)
    gp_out = np.full((E, Bp1), np.nan, dtype=np.float64)

    for e in range(E):
        kp = np.flatnonzero(keep[e])
        if len(kp) < 2 * k_ext:
            continue
        y0k, y1k = Y[e, kp, 0], Y[e, kp, 1]
        x0k, x1k = X[e, kp, 0], X[e, kp, 1]
        o0 = np.argsort(y0k, kind="mergesort")
        o1 = np.argsort(y1k, kind="mergesort")
        Wk = W_boot[:, kp]  # (Bp1, n_k)

        def dir_gap(order_sel: np.ndarray, yr: np.ndarray, xr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            # Weighted quantile top-k / bottom-k selection on resampled multiset (draw 0 = exact top-3 / bot-3!)
            Wo = Wk[:, order_sel]  # (Bp1, n_k) sorted ascending by selection plate
            yr_o = yr[order_sel]
            xr_o = xr[order_sel]
            tot = Wo.sum(axis=1)
            ok = tot >= 2 * k_ext
            # Take bottom k_ext weight units and top k_ext weight units fractionally (exact k_ext on draw 0!)
            csum = np.cumsum(Wo, axis=1)
            cprev = csum - Wo
            w_bot = np.clip(np.minimum(csum, float(k_ext)) - cprev, 0.0, None)
            # Reverse for top
            Wo_rev = Wo[:, ::-1]
            cs_r = np.cumsum(Wo_rev, axis=1)
            cp_r = cs_r - Wo_rev
            w_top = np.clip(np.minimum(cs_r, float(k_ext)) - cp_r, 0.0, None)[:, ::-1]
            with np.errstate(invalid="ignore", divide="ignore"):
                gm = np.where(ok, (w_top @ yr_o) / float(k_ext) - (w_bot @ yr_o) / float(k_ext), np.nan)
                gp = np.where(ok, (w_top @ xr_o) / float(k_ext) - (w_bot @ xr_o) / float(k_ext), np.nan)
            return gm, gp

        gm10, gp10 = dir_gap(o1, y0k, x0k)
        gm01, gp01 = dir_gap(o0, y1k, x1k)
        gm_out[e] = 0.5 * (gm10 + gm01)
        gp_out[e] = 0.5 * (gp10 + gp01)
    return gm_out, gp_out


# ==============================================================================
# SECTION 1: TAHOE-100M COMPLETE MAGNITUDE RECOVERY & 4-AXIS UNDERESTIMATION AUDIT
# ==============================================================================
def run_tahoe_magnitude(res_dir: Path, checks: dict) -> None:
    t0 = time.monotonic()
    print("\n=== [Part 3.1] Tahoe-100M Biological Response Magnitude Recovery ===", flush=True)
    FA, S, grids, RM = T9M.load_canonical_modules()
    import mechanism_suite as MS
    from block_all import bag_means
    from head import offsets, pool_means
    from stage0_heads import target_file
    from outcome_resolution.data import Fold

    sel02 = pd.read_csv(HRD_R03 / "02_ALL_DRUG_PROGRAM_SELECTION.csv")
    ldp = pd.read_csv(TR_REF / "locked_drug_programs.csv")
    dm = pd.read_parquet(DRUG_META_PATH)
    dm["drug_lower"] = dm["drug"].astype(str).str.lower()
    cm_df = pd.read_parquet(CELL_META_PATH) if CELL_META_PATH.exists() else pd.DataFrame()
    organ_map = {}
    if len(cm_df) and "Cell_Line_ID" in cm_df.columns and "Organ" in cm_df.columns:
        organ_map = dict(zip(cm_df["Cell_Line_ID"].astype(str), cm_df["Organ"].astype(str)))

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
    setB["entry_id"] = np.arange(len(setB), dtype=np.int64)
    setB = setB.merge(d93[["p_code", "drug_base", "moa_fine"]], on="p_code", how="left")

    in2009 = setB["in_2009"].to_numpy(bool)
    is_div = setB["is_div"].to_numpy(bool)
    div204 = in2009 & is_div
    rs = setB["training_control_response"].to_numpy(np.float64)
    ann = setB["moa_fine"].to_numpy(str) != "unclear"

    strata = [
        ("all_2009", in2009),
        ("all_2009_ann", in2009 & ann),
        ("weak_mod_1183", in2009 & (np.abs(rs) < 0.4)),
        ("strong_both_826", in2009 & (np.abs(rs) >= 0.4)),
        ("bin_sh_strong_neg", in2009 & (rs <= -0.4)),
        ("bin_sh_mod_neg", in2009 & (rs > -0.4) & (rs <= -0.2)),
        ("bin_sh_near_zero", in2009 & (rs > -0.2) & (rs < 0.2)),
        ("bin_sh_weak_pos", in2009 & (rs >= 0.2) & (rs < 0.4)),
        ("bin_sh_strong_pos", in2009 & (rs >= 0.4)),
        ("div_204", div204),
        ("div_204_ann", div204 & ann),
        ("nondiv_1805", in2009 & (~is_div)),
        ("growth_81", setB["in_81"].to_numpy(bool)),
        ("strict_433", setB["in_433"].to_numpy(bool)),
    ]

    man_df = pd.read_csv(TR_REF / "fit_manifest.csv", dtype={"seed": str})
    man_df = man_df[man_df["design"].isin(["natural", "input-relative"])].copy()
    ref_fig1a = pd.read_csv(FIG1A_CSV, float_precision="round_trip")

    # Arms evaluated for Level A & Level B:
    DET_ARMS = ["Pooled_baseline", "Plate_baseline", "Pooled+const", "Pooled+unified", "Plate+unified"]
    MOD_SUB = ["raw", "const", "U1_global", "unified"]
    MOD_GROUP_ARMS = [f"{d}:{a}" for d in ("Orig", "IR") for a in MOD_SUB]
    PER_MOD_ARMS = [f"{d}:{a}:{m}" for d in ("Orig", "IR") for a in ("const", "unified") for m in MODELS_TAHOE]
    ALL_EVAL_SPECS = DET_ARMS + MOD_GROUP_ARMS + PER_MOD_ARMS

    # Per-entry accumulators across F1-F3 (E_tot = len(setB))
    E_tot = len(setB)
    Bp1 = BOOT_MAG_B + 1
    v_train_entry = np.full(E_tot, np.nan, dtype=np.float64)
    c_rep_all = np.full((E_tot, Bp1), np.nan, dtype=np.float64)
    v_meas_all = np.full((E_tot, Bp1), np.nan, dtype=np.float64)
    gm_split_all = np.full((E_tot, Bp1), np.nan, dtype=np.float64)

    # Store single-fit averaged moments (and ensemble moments separately!) for all specs:
    c_pred_sf: dict[str, np.ndarray] = {s: np.full((E_tot, Bp1), np.nan) for s in ALL_EVAL_SPECS}
    v_pred_sf: dict[str, np.ndarray] = {s: np.full((E_tot, Bp1), np.nan) for s in ALL_EVAL_SPECS}
    mse_xp_sf: dict[str, np.ndarray] = {s: np.full((E_tot, Bp1), np.nan) for s in ALL_EVAL_SPECS}
    gp_split_all: dict[str, np.ndarray] = {s: np.full((E_tot, Bp1), np.nan) for s in ALL_EVAL_SPECS}

    # Also store 4-model ensemble prediction variance v_pred_ens for Orig/IR groups (for transparent Jensen comparison)
    v_pred_ens: dict[str, np.ndarray] = {s: np.full((E_tot, Bp1), np.nan) for s in MOD_GROUP_ARMS}

    # Point-only entry metrics for quantitative accompaniment (rho, rmse_xp, mae_xp, mse_xp)
    pt_entry_rho: dict[str, np.ndarray] = {s: np.full(E_tot, np.nan) for s in DET_ARMS + MOD_GROUP_ARMS}
    pt_entry_mse_xp: dict[str, np.ndarray] = {s: np.full(E_tot, np.nan) for s in DET_ARMS + MOD_GROUP_ARMS}
    pt_entry_mae_xp: dict[str, np.ndarray] = {s: np.full(E_tot, np.nan) for s in DET_ARMS + MOD_GROUP_ARMS}

    levelA_rows = []
    sw480_rows = []
    wls_4part_rows = []
    line_axis_rows = []
    rank14_curve_accum = {
        arm: {"meas_sum": np.zeros(14), "pred_sum": np.zeros(14), "cnt": np.zeros(14)}
        for arm in ("Pooled_baseline", "Pooled+unified", "Orig:raw", "Orig:const", "Orig:unified", "IR:raw", "IR:const", "IR:unified")
    }
    gamma_train_opt: dict[tuple[str, str], float] = {}

    for fi, fold in enumerate(FOLDS_TAHOE):
        tf = time.monotonic()
        fo = Fold.tahoe(fold)
        ctx_keys = fo.context_keys()
        pool = pool_means(fo)
        bags = bag_means(fold)
        with np.load(target_file("natural", fo)) as z:
            tgt = z["target"].astype(np.float64)
            par = z["parent"].astype(int)
            pcd = z["p_code"].astype(int)
            wt = z["weight"].astype(np.float64)
            _, off_tr = offsets(tgt, par, pcd, wt, pool, np.ones(tgt.shape[1], bool))
        order = np.array(sorted(off_tr), dtype=np.int64)
        train_keys = [ctx_keys[int(c)] for c in order]
        Y_tr = np.stack([off_tr[int(c)] for c in order], axis=0)
        X_tr = np.stack([bags[("train", k)] for k in train_keys], axis=0)
        C_tr_ctx = np.stack([pool[int(c)] for c in order], axis=0)
        lines_tr = np.array([k.split("|")[0] for k in train_keys])
        plates_tr = np.array([k.split("|")[1] for k in train_keys])

        s_fold = S.fold_setup(fold)
        d, D, A0 = s_fold["d"], s_fold["D"], s_fold["A0"].astype(np.float64)
        u = d["u"]
        T = u["truth"].astype(np.float64)
        b_u = d["b"].astype(np.float64)
        C_u = d["C"].astype(np.float64)
        w_u = u["weight"].astype(np.float64)
        DA_raw = b_u + float(d["kappa"]) * d["r_plate_unit"].astype(np.float64)

        held_keys = sorted(set(u["context"]))
        unit_ctx = pd.Series(np.arange(len(held_keys)), index=held_keys)[u["context"]].to_numpy()
        X_te = np.stack([bags[("heldout", k)] for k in held_keys], axis=0)
        plates_te = np.array([k.split("|")[1] for k in held_keys])
        lines_te_ctx = np.array([k.split("|")[0] for k in held_keys])

        # Fit frozen canonical unified estimator + U1_global component for SW480 mechanistic decomposition
        refit_hook = UO.make_refit_offset_hook(tgt, par, pcd, pool, order, lines_tr, weights=wt)
        ufit = UO.fit_unified_offset(
            X_tr, Y_tr, lines_tr, plates_tr,
            refit_hook=refit_hook, feature_mode="unstd", min_groups_for_global=4,
        )
        off_uni_ctx = ufit.predict(X_te, strata_te=plates_te)
        off_const_ctx = np.stack([ufit.y_means[s] for s in plates_te], axis=0)
        preds_comp, _, _ = UO.fit_predict_all_estimators(
            X_tr, Y_tr, lines_tr, plates_tr, X_te, plates_te,
            modes=("unstd",), bstrict_fn=refit_hook, include_pergene_gate=False,
        )
        off_u1_ctx = preds_comp["U1_global"]
        assert float(np.max(np.abs(preds_comp["U3_shrink0_u1gl_unstd"] - off_uni_ctx))) <= 1e-12
        off_uni_u = off_uni_ctx[unit_ctx]
        off_const_u = off_const_ctx[unit_ctx]
        off_u1_u = off_u1_ctx[unit_ctx]

        # Inner training-only optimal multiplier gamma_hat for Pooled+unified (zero test leakage!)
        # Using ufit's training LOO offset predictions vs training measured responses on Set-B programs:
        Wf, all_names, _ = MS.HR.programs_all(fold)
        W0, orig_names, _ = MS.NC.TL.programs(fold)
        name_to_j = {p: i for i, p in enumerate(all_names)}

        # Compute training cross-plate biological variance v_train_entry for each Set-B entry in this fold!
        subB_f = setB[setB["fold"] == fold].reset_index(drop=True)
        Ef = len(subB_f)
        eids = subB_f["entry_id"].to_numpy(np.int64)
        e_j = subB_f["program"].map(name_to_j).to_numpy(np.int64)
        e_q = subB_f["p_code"].to_numpy(np.int64)

        tr_lines_uniq = np.array(sorted(set(lines_tr)))
        n_trl = len(tr_lines_uniq)
        par_pos_map = {int(c): i for i, c in enumerate(order)}
        par_idx = np.array([par_pos_map[int(c)] for c in par], dtype=np.int64)
        tr_lp = np.searchsorted(tr_lines_uniq, lines_tr[par_idx]) * 2 + (plates_tr[par_idx] == "plate14")
        tr_resp_W = (tgt - C_tr_ctx[par_idx]) @ Wf  # (n_tr_units, 45)
        # Also LOO Pooled+unified training offset response on programs for inner-CV gamma_hat:
        # Reconstruct LOO offset from ufit weights on training set (using stratum-centered X_tr @ Wf as proxy or LOO)
        tr_q_rows = {int(q): np.flatnonzero(pcd == q) for q in np.unique(pcd)}
        tr_v_q = {}
        for q in sorted(set(e_q.tolist())):
            rr_t = tr_q_rows[int(q)]
            idx_t = tr_lp[rr_t]
            cnt_t = np.bincount(idx_t, minlength=2 * n_trl).reshape(n_trl, 2)
            kp_t = (cnt_t[:, 0] > 0) & (cnt_t[:, 1] > 0)
            if int(kp_t.sum()) >= 4:
                arr_t = np.zeros((2 * n_trl, Wf.shape[1]), dtype=np.float64)
                np.add.at(arr_t, idx_t, tr_resp_W[rr_t])
                den_t = np.where(cnt_t > 0, cnt_t, np.nan)
                mat_t = (arr_t.reshape(n_trl, 2, Wf.shape[1]) / den_t[:, :, None])[kp_t]
                m0 = mat_t[:, 0, :] - mat_t[:, 0, :].mean(axis=0, keepdims=True)
                m1 = mat_t[:, 1, :] - mat_t[:, 1, :].mean(axis=0, keepdims=True)
                tr_v_q[int(q)] = np.sum(m0 * m1, axis=0) / (kp_t.sum() - 1)
            else:
                tr_v_q[int(q)] = np.full(Wf.shape[1], np.nan)
        for ei in range(Ef):
            v_train_entry[eids[ei]] = tr_v_q[int(e_q[ei])][e_j[ei]]

        # Compute held-out cell-line untreated extremeness & out-of-training-subspace residual norm!
        # Group X_tr and X_te by cell line (averaging plate 6 & plate 14 untreated bags)
        lines_all = np.array(sorted(set(d["line"])))
        X_tr_line = np.stack([X_tr[lines_tr == ln].mean(axis=0) for ln in tr_lines_uniq], axis=0)
        mu_tr_x = X_tr_line.mean(axis=0)
        Xc_tr_line = X_tr_line - mu_tr_x
        _, _, Vt_tr = np.linalg.svd(Xc_tr_line, full_matrices=False)  # orthonormal basis of 28-line training span!
        X_te_line = np.stack([X_te[lines_te_ctx == ln].mean(axis=0) for ln in lines_all], axis=0)
        Xc_te_line = X_te_line - mu_tr_x
        proj_te = (Xc_te_line @ Vt_tr.T) @ Vt_tr
        orth_te = Xc_te_line - proj_te
        tot_norm_te = np.linalg.norm(Xc_te_line, axis=1)
        orth_norm_te = np.linalg.norm(orth_te, axis=1)
        orth_frac_te = orth_norm_te / np.maximum(tot_norm_te, 1e-12)
        # Growth-program untreated z-score
        g_prog_idx = [name_to_j[p] for p in sorted(CELL_DIVISION) if p in name_to_j]
        tr_g_sc = (X_tr_line @ Wf[:, g_prog_idx]).mean(axis=1)
        te_g_sc = (X_te_line @ Wf[:, g_prog_idx]).mean(axis=1)
        te_growth_z = (te_g_sc - tr_g_sc.mean()) / max(float(tr_g_sc.std()), 1e-12)

        del fo, tgt, par, pcd, wt, pool, bags
        gc.collect()

        # Setup held-out scatter & 14-line bootstrap weights (row 0 = point estimate ones(14), rows 1..B = bootstrap)
        C_boot = MS.make_boot_counts(14, BOOT_MAG_B, [BOOT_MAG_SEED, fi])
        W_boot = np.vstack([np.ones((1, 14), dtype=np.float64), C_boot])  # (B+1, 14)

        line_u, plate_u, code_u = d["line"], d["plate"], d["code"]
        lp = np.searchsorted(lines_all, line_u) * 2 + (plate_u == "plate14")
        rows_of = {int(q): np.flatnonzero(code_u == q) for q in np.unique(code_u)}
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

        M_resp_u = T - C_u
        M_W_u = M_resp_u @ Wf
        M_f = scatter(M_W_u)

        # Precompute 4-part nested orthogonal WLS design projections on unit level (w_u weights):
        # y_unit (N_u, 45) = Grand/Plate (P0) + Between-line shared within plate (P1 - P0)
        #                  + Drug main within plate after line removal (P2 - P1) + Line x Drug residual (I - P2)
        # Exact weighted orthogonal sequential ANOVA so all 4 parts sum to Total MSE to <= 1e-14!
        pl_id_u = (plate_u == "plate14").astype(np.int64)  # 0 or 1
        ctx_id_u = lp                                      # 0..27 (line x plate)
        all_codes = np.unique(code_u)
        code_pos_u = np.searchsorted(all_codes, code_u)
        dp_id_u = code_pos_u * 2 + pl_id_u                 # drug x plate

        def wls_4part_decompose(E_mat: np.ndarray) -> tuple[float, float, float, float, float]:
            """Exact 4-part orthogonal WLS decomposition of weighted mean squared error across (units x 45 programs):
            1) plate_grand: weighted plate mean error
            2) line_shared: weighted context (line|plate) mean error minus plate mean
            3) drug_main:   WLS fit of drug|plate effect on context-centered error (solves unbalanced design orthogonally!)
            4) interaction: remaining line x drug contrast error
            Verifies total == p1 + p2 + p3 + p4 to <= 1e-13!
            """
            ws = float(w_u.sum())
            tot = float(np.sum(w_u[:, None] * (E_mat ** 2)) / (ws * E_mat.shape[1]))
            # Stage 1: plate mean (2 groups)
            e_pl = np.zeros((2, E_mat.shape[1]), dtype=np.float64)
            w_pl = np.bincount(pl_id_u, weights=w_u, minlength=2)
            np.add.at(e_pl, pl_id_u, w_u[:, None] * E_mat)
            m_pl = (e_pl / np.maximum(w_pl[:, None], 1e-30))[pl_id_u]
            r1 = E_mat - m_pl
            p_grand = float(np.sum(w_u[:, None] * (m_pl ** 2)) / (ws * E_mat.shape[1]))

            # Stage 2: context (line|plate) mean of r1 (orthogonal to m_pl because sum_{i in plate} w_i m_ctx_r1 = 0!)
            e_ctx = np.zeros((28, E_mat.shape[1]), dtype=np.float64)
            w_ctx = np.bincount(ctx_id_u, weights=w_u, minlength=28)
            np.add.at(e_ctx, ctx_id_u, w_u[:, None] * r1)
            m_ctx = (e_ctx / np.maximum(w_ctx[:, None], 1e-30))[ctx_id_u]
            r2 = r1 - m_ctx
            p_line = float(np.sum(w_u[:, None] * (m_ctx ** 2)) / (ws * E_mat.shape[1]))

            # Stage 3: drug|plate mean on r2, re-orthogonalized against context!
            # Wait: to guarantee exact Pythagorean orthogonality on an unbalanced (line, drug) grid,
            # project r2 onto the column space of (drug|plate indicators orthogonalized to context indicators)!
            n_dp = len(all_codes) * 2
            Z = np.zeros((len(w_u), n_dp), dtype=np.float64)
            Z[np.arange(len(w_u)), dp_id_u] = 1.0
            # Context-center Z with weights w_u:
            z_ctx = np.zeros((28, n_dp), dtype=np.float64)
            np.add.at(z_ctx, ctx_id_u, w_u[:, None] * Z)
            Zc = Z - (z_ctx / np.maximum(w_ctx[:, None], 1e-30))[ctx_id_u]
            sw_vec = np.sqrt(w_u)
            Zc_w = Zc * sw_vec[:, None]
            r2_w = r2 * sw_vec[:, None]
            coef, _, _, _ = np.linalg.lstsq(Zc_w, r2_w, rcond=1e-12)
            fit_drug_w = Zc_w @ coef
            res_int_w = r2_w - fit_drug_w
            p_drug = float(np.sum(fit_drug_w ** 2) / (ws * E_mat.shape[1]))
            p_int = float(np.sum(res_int_w ** 2) / (ws * E_mat.shape[1]))
            assert abs(tot - (p_grand + p_line + p_drug + p_int)) <= 1e-13 * max(1.0, tot)
            return tot, p_grand, p_line, p_drug, p_int

        # Precompute Zc_w SVD once per fold so wls_4part_decompose runs in 2 milliseconds per arm!!
        ws_fold = float(w_u.sum())
        w_pl_f = np.bincount(pl_id_u, weights=w_u, minlength=2)
        w_ctx_f = np.bincount(ctx_id_u, weights=w_u, minlength=28)
        n_dp_f = len(all_codes) * 2
        Z_f = np.zeros((len(w_u), n_dp_f), dtype=np.float64)
        Z_f[np.arange(len(w_u)), dp_id_u] = 1.0
        z_ctx_f = np.zeros((28, n_dp_f), dtype=np.float64)
        np.add.at(z_ctx_f, ctx_id_u, w_u[:, None] * Z_f)
        Zc_w_f = (Z_f - (z_ctx_f / np.maximum(w_ctx_f[:, None], 1e-30))[ctx_id_u]) * np.sqrt(w_u)[:, None]
        Uz_f, Sz_f, _ = np.linalg.svd(Zc_w_f, full_matrices=False)
        Uz_f = Uz_f[:, Sz_f > 1e-10 * Sz_f[0]]
        del Z_f, z_ctx_f, Zc_w_f

        def fast_wls_4part(E_mat: np.ndarray) -> tuple[float, float, float, float, float]:
            denom_f = ws_fold * E_mat.shape[1]
            tot = float(np.sum(w_u[:, None] * (E_mat ** 2)) / denom_f)
            e_pl = np.zeros((2, E_mat.shape[1]), dtype=np.float64)
            np.add.at(e_pl, pl_id_u, w_u[:, None] * E_mat)
            m_pl = (e_pl / np.maximum(w_pl_f[:, None], 1e-30))[pl_id_u]
            r1 = E_mat - m_pl
            p_grand = float(np.sum(w_u[:, None] * (m_pl ** 2)) / denom_f)
            e_ctx = np.zeros((28, E_mat.shape[1]), dtype=np.float64)
            np.add.at(e_ctx, ctx_id_u, w_u[:, None] * r1)
            m_ctx = (e_ctx / np.maximum(w_ctx_f[:, None], 1e-30))[ctx_id_u]
            r2_w = (r1 - m_ctx) * np.sqrt(w_u)[:, None]
            p_line = float(np.sum(w_u[:, None] * (m_ctx ** 2)) / denom_f)
            proj_d = Uz_f @ (Uz_f.T @ r2_w)
            p_drug = float(np.sum(proj_d ** 2) / denom_f)
            p_int = float(np.sum((r2_w - proj_d) ** 2) / denom_f)
            resid = abs(tot - (p_grand + p_line + p_drug + p_int))
            assert resid <= 1e-13 * max(1.0, tot), f"WLS 4-part residual {resid}"
            return tot, p_grand, p_line, p_drug, p_int

        # Level A helper: cohort drug-mean response magnitude across 93 drugs x (2000 genes or 45 programs)
        def eval_levelA(arm_label: str, delta_gene_u: np.ndarray, delta_prog_u: np.ndarray) -> None:
            for space, P_mat, Y_mat in (("2000_genes", delta_gene_u, M_resp_u), ("45_hallmark_programs", delta_prog_u, M_W_u)):
                # Weighted drug-mean profiles across held-out contexts
                d_pred = np.empty((len(all_codes), P_mat.shape[1]), dtype=np.float64)
                d_meas = np.empty((len(all_codes), Y_mat.shape[1]), dtype=np.float64)
                for ci_q, qv in enumerate(all_codes):
                    rr = rows_of[int(qv)]
                    wr = w_u[rr]; ws_r = wr.sum()
                    d_pred[ci_q] = (wr @ P_mat[rr]) / ws_r
                    d_meas[ci_q] = (wr @ Y_mat[rr]) / ws_r
                xp = d_pred.ravel(); ym = d_meas.ravel()
                xc = xp - xp.mean(); yc = ym - ym.mean()
                slope_dm = float((xc @ yc) / max(float(yc @ yc), 1e-30))
                rms_ratio_dm = float(np.linalg.norm(xp) / max(float(np.linalg.norm(ym)), 1e-30))
                r2_dm = float(1.0 - np.sum((xp - ym) ** 2) / max(float(np.sum(yc ** 2)), 1e-30))
                # Total unit-level response RMS ratio
                rms_ratio_unit = float(
                    np.sqrt(np.sum(w_u[:, None] * (P_mat ** 2))) / max(float(np.sqrt(np.sum(w_u[:, None] * (Y_mat ** 2)))), 1e-30)
                )
                levelA_rows.append({
                    "dataset": "Tahoe-100M", "fold": fold, "space": space, "arm": arm_label,
                    "cohort_drug_mean_slope": slope_dm,
                    "cohort_drug_mean_rms_ratio": rms_ratio_dm,
                    "cohort_drug_mean_r2": r2_dm,
                    "within_unit_total_rms_ratio": rms_ratio_unit,
                })

        # Point entry metrics & rank-14 curve helper
        def record_point_and_rank14(arm_label: str, sc_mat: np.ndarray, in2009_local: np.ndarray) -> None:
            r_v, _, _, _ = T9M_FM_r1(sc_mat, M_f, keep_f)
            pt_entry_rho[arm_label][eids] = r_v
            # Cross-plate demeaned MSE and MAE per entry
            mse_e = np.full(Ef, np.nan)
            mae_e = np.full(Ef, np.nan)
            for ei in range(Ef):
                kp = keep_f[ei]
                n_k = int(kp.sum())
                if n_k < 4:
                    continue
                x0 = sc_mat[ei, kp, 0] - sc_mat[ei, kp, 0].mean()
                x1 = sc_mat[ei, kp, 1] - sc_mat[ei, kp, 1].mean()
                y0 = M_f[ei, kp, 0] - M_f[ei, kp, 0].mean()
                y1 = M_f[ei, kp, 1] - M_f[ei, kp, 1].mean()
                mse_e[ei] = 0.5 * (np.sum((x0 - y1) ** 2) + np.sum((x1 - y0) ** 2)) / (n_k - 1)
                mae_e[ei] = 0.5 * (np.mean(np.abs(x0 - y1)) + np.mean(np.abs(x1 - y0)))
                # 14-rank cross-plate calibration curve on complete 14-line entries in all_2009!
                if in2009_local[ei] and n_k == 14 and arm_label in rank14_curve_accum:
                    # Orient by measured drug sign so rank 1 = lowest magnitude / strongest arrest, rank 14 = highest!
                    # Actually signed centered response ordered ascending by opposite plate rank 1..14 is completely orientation-free!
                    o1 = np.argsort(y1, kind="mergesort")
                    o0 = np.argsort(y0, kind="mergesort")
                    acc = rank14_curve_accum[arm_label]
                    acc["meas_sum"] += 0.5 * (y0[o1] + y1[o0])
                    acc["pred_sum"] += 0.5 * (x0[o1] + x1[o0])
                    acc["cnt"] += 1.0
            pt_entry_mse_xp[arm_label][eids] = mse_e
            pt_entry_mae_xp[arm_label][eids] = mae_e

        import fast_metrics as FM
        def T9M_FM_r1(sc_mat, M_mat, kp_mat):
            sc_c = sc_mat.copy()
            for ps in (0, 1):
                for ei in range(sc_c.shape[0]):
                    kp = kp_mat[ei]
                    vs = sc_c[ei, kp, ps]
                    if len(vs) and np.ptp(vs) <= 1e-12 * max(1.0, float(np.max(np.abs(vs)))):
                        sc_c[ei, kp, ps] = vs[0]
            return FM.r1_point_metrics_batch(sc_c, M_mat, kp_mat, 3)

        in2009_f = in2009[eids]

        # SW480 vs HepG2/C3A setup on F1
        sw_pairs = []
        if fold == "F1":
            idx_sw = int(np.flatnonzero(lines_all == "CVCL_0546")[0])
            idx_hg = int(np.flatnonzero(lines_all == "CVCL_1098")[0])
            for rr_f in ref_fig1a.itertuples(index=False):
                sw_pairs.append((
                    int(rr_f.row), str(rr_f.program), int(rr_f.p_code), str(rr_f.drug_label),
                    orig_names.index(str(rr_f.program)),
                    float(rr_f.difference_plate6), float(rr_f.difference_plate14),
                    0.5 * (float(rr_f.difference_plate6) + float(rr_f.difference_plate14)),
                ))
            # Record measured reference row
            m_g6 = [sp[5] for sp in sw_pairs]
            m_g14 = [sp[6] for sp in sw_pairs]
            m_gm = [sp[7] for sp in sw_pairs]
            sw480_rows.append({
                "design": "Measured", "model": "Truth", "arm": "Measured_replicate_mean",
                "concordant_of_20": int(sum(x > 0 for x in m_gm)),
                "mean_gap": float(np.mean(m_gm)), "median_gap": float(np.median(m_gm)),
                "plate6_mean_gap": float(np.mean(m_g6)), "plate14_mean_gap": float(np.mean(m_g14)),
                "pct_of_measured_mean_gap": 100.0,
            })
            MEAS_SW_GAP = float(np.mean(m_gm))

        # 1) Evaluate deterministic non-neural baselines
        DA_rem = DA_raw - D.project_ctx(DA_raw - A0)
        Q_det = {
            "Pooled_baseline": A0,
            "Plate_baseline": DA_raw,
            "Pooled+const": A0 + off_const_u,
            "Pooled+unified": A0 + off_uni_u,
            "Plate+unified": DA_rem + off_uni_u,
        }
        # First compute measured moments & measured split gaps once for this fold
        base_m = entry_moments_boot(np.zeros_like(M_f), M_f, keep_f, W_boot)
        c_rep_all[eids] = base_m["c_rep"]
        v_meas_all[eids] = base_m["v_meas"]
        gm_sp_f, _ = split_extreme_gaps_boot(np.zeros_like(M_f), M_f, keep_f, W_boot)
        gm_split_all[eids] = gm_sp_f

        det_sc_store = {}
        for aname, Q in Q_det.items():
            delta_g = np.maximum(Q - b_u, -b_u)
            delta_p = delta_g @ Wf
            eval_levelA(aname, delta_g, delta_p)
            tot_w, pg_w, pl_w, pd_w, pi_w = fast_wls_4part(delta_p - M_W_u)
            wls_4part_rows.append({
                "fold": fold, "arm": aname, "total_prog_mse": tot_w,
                "plate_grand_mse": pg_w, "line_shared_mse": pl_w, "drug_main_mse": pd_w, "line_x_drug_int_mse": pi_w,
            })
            sc_mat = scatter(delta_p)
            det_sc_store[aname] = sc_mat
            mom = entry_moments_boot(sc_mat, M_f, keep_f, W_boot)
            c_pred_sf[aname][eids] = mom["c_pred"]
            v_pred_sf[aname][eids] = mom["v_pred1p"]
            mse_xp_sf[aname][eids] = mom["mse_xp"]
            _, gp_sp = split_extreme_gaps_boot(sc_mat, M_f, keep_f, W_boot)
            gp_split_all[aname][eids] = gp_sp
            record_point_and_rank14(aname, sc_mat, in2009_f)

            if fold == "F1":
                rw0 = delta_g @ W0
                g6_l, g14_l, gm_l = [], [], []
                for _, _, q_pc, _, j_w0, _, _, _ in sw_pairs:
                    rr = rows_of[q_pc]; idx = lp[rr]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        val = (np.bincount(idx, weights=rw0[rr, j_w0], minlength=28) / np.bincount(idx, minlength=28)).reshape(14, 2)
                    g6_l.append(float(val[idx_sw, 0] - val[idx_hg, 0]))
                    g14_l.append(float(val[idx_sw, 1] - val[idx_hg, 1]))
                    gm_l.append(0.5 * (g6_l[-1] + g14_l[-1]))
                sw480_rows.append({
                    "design": "non_neural", "model": "None", "arm": aname,
                    "concordant_of_20": int(sum(x > 1e-12 for x in gm_l)),
                    "mean_gap": float(np.mean(gm_l)), "median_gap": float(np.median(gm_l)),
                    "plate6_mean_gap": float(np.mean(g6_l)), "plate14_mean_gap": float(np.mean(g14_l)),
                    "pct_of_measured_mean_gap": 100.0 * float(np.mean(gm_l)) / MEAS_SW_GAP,
                })

        # Also evaluate pure Pooled+U1_global on F1 SW480 so the shared-offset decomposition w0*const + w1*U1 + w2*U2 is 100% transparent!
        if fold == "F1":
            rw0_u1 = np.maximum(A0 + off_u1_u - b_u, -b_u) @ W0
            gm_u1 = []
            for _, _, q_pc, _, j_w0, _, _, _ in sw_pairs:
                rr = rows_of[q_pc]; idx = lp[rr]
                with np.errstate(invalid="ignore", divide="ignore"):
                    val = (np.bincount(idx, weights=rw0_u1[rr, j_w0], minlength=28) / np.bincount(idx, minlength=28)).reshape(14, 2)
                gm_u1.append(0.5 * (float(val[idx_sw, 0] - val[idx_hg, 0]) + float(val[idx_sw, 1] - val[idx_hg, 1])))
            sw480_rows.append({
                "design": "non_neural", "model": "None", "arm": "Pooled+U1_global",
                "concordant_of_20": int(sum(x > 1e-12 for x in gm_u1)),
                "mean_gap": float(np.mean(gm_u1)), "median_gap": float(np.median(gm_u1)),
                "plate6_mean_gap": np.nan, "plate14_mean_gap": np.nan,
                "pct_of_measured_mean_gap": 100.0 * float(np.mean(gm_u1)) / MEAS_SW_GAP,
            })

        # 2) Evaluate neural network fits (2 designs x 4 models x 3 seeds x 4 sub_arms)
        # Stream per (design, model, sub_a) to keep RAM tiny and compute exact single-fit moments BEFORE seed/model averaging!
        f_man = man_df[man_df["fold"] == fold].sort_values(["design", "model", "seed"])
        # Accumulators over 12 fits per MOD_GROUP_ARMS
        grp_cp = {g: np.zeros((Ef, Bp1)) for g in MOD_GROUP_ARMS}
        grp_vp = {g: np.zeros((Ef, Bp1)) for g in MOD_GROUP_ARMS}
        grp_ms = {g: np.zeros((Ef, Bp1)) for g in MOD_GROUP_ARMS}
        grp_sc_sum = {g: np.zeros((Ef, 14, 2)) for g in MOD_GROUP_ARMS}
        grp_dp_sum = {g: np.zeros((len(T), n_prog_all)) for g in MOD_GROUP_ARMS}
        grp_dg_sum = {g: np.zeros_like(T) for g in ("Orig:unified", "IR:unified", "Orig:raw", "IR:raw")}

        pm_cp = {p: np.zeros((Ef, Bp1)) for p in PER_MOD_ARMS}
        pm_vp = {p: np.zeros((Ef, Bp1)) for p in PER_MOD_ARMS}
        pm_ms = {p: np.zeros((Ef, Bp1)) for p in PER_MOD_ARMS}
        pm_sc_sum = {p: np.zeros((Ef, 14, 2)) for p in PER_MOD_ARMS}
        sw_mod_acc: dict[tuple[str, str, str], list[tuple[list[float], list[float], list[float]]]] = {}

        for r in f_man.itertuples(index=False):
            design, model, seed = str(r.design), str(r.model), str(r.seed)
            d_short = "Orig" if design == "natural" else "IR"
            P = grids.load(str(WORK / str(r.file_under_scsailor_work)), "outer", u).astype(np.float64)
            base_rem = P - D.project_ctx(P - A0)
            for sub_a in MOD_SUB:
                if sub_a == "raw":
                    Q = P
                elif sub_a == "const":
                    Q = base_rem + off_const_u
                elif sub_a == "U1_global":
                    Q = base_rem + off_u1_u
                else:
                    Q = base_rem + off_uni_u
                Xc = np.maximum(Q, 0.0)
                dg = Xc - b_u
                dp = dg @ Wf
                sc_mat = scatter(dp)
                mom = entry_moments_boot(sc_mat, M_f, keep_f, W_boot)

                g_key = f"{d_short}:{sub_a}"
                grp_cp[g_key] += mom["c_pred"] / 12.0
                grp_vp[g_key] += mom["v_pred1p"] / 12.0
                grp_ms[g_key] += mom["mse_xp"] / 12.0
                grp_sc_sum[g_key] += sc_mat / 12.0
                grp_dp_sum[g_key] += dp / 12.0
                if g_key in grp_dg_sum:
                    grp_dg_sum[g_key] += dg / 12.0

                if sub_a in ("const", "unified"):
                    p_key = f"{d_short}:{sub_a}:{model}"
                    pm_cp[p_key] += mom["c_pred"] / 3.0
                    pm_vp[p_key] += mom["v_pred1p"] / 3.0
                    pm_ms[p_key] += mom["mse_xp"] / 3.0
                    pm_sc_sum[p_key] += sc_mat / 3.0

                if fold == "F1":
                    rw0 = dg @ W0
                    g6_l, g14_l, gm_l = [], [], []
                    for _, _, q_pc, _, j_w0, _, _, _ in sw_pairs:
                        rr = rows_of[q_pc]; idx = lp[rr]
                        with np.errstate(invalid="ignore", divide="ignore"):
                            val = (np.bincount(idx, weights=rw0[rr, j_w0], minlength=28) / np.bincount(idx, minlength=28)).reshape(14, 2)
                        g6_l.append(float(val[idx_sw, 0] - val[idx_hg, 0]))
                        g14_l.append(float(val[idx_sw, 1] - val[idx_hg, 1]))
                        gm_l.append(0.5 * (g6_l[-1] + g14_l[-1]))
                    sw_mod_acc.setdefault((d_short, model, sub_a), []).append((g6_l, g14_l, gm_l))
                del Xc, dg, dp
            del P, base_rem

        for g_key in MOD_GROUP_ARMS:
            c_pred_sf[g_key][eids] = grp_cp[g_key]
            v_pred_sf[g_key][eids] = grp_vp[g_key]
            mse_xp_sf[g_key][eids] = grp_ms[g_key]
            # Ensemble prediction variance & split gaps (split gaps are linear in X so ensemble == single-fit mean identically!)
            sc_ens = grp_sc_sum[g_key]
            mom_ens = entry_moments_boot(sc_ens, M_f, keep_f, W_boot)
            v_pred_ens[g_key][eids] = mom_ens["v_pred1p"]
            _, gp_sp = split_extreme_gaps_boot(sc_ens, M_f, keep_f, W_boot)
            gp_split_all[g_key][eids] = gp_sp
            record_point_and_rank14(g_key, sc_ens, in2009_f)
            tot_w, pg_w, pl_w, pd_w, pi_w = fast_wls_4part(grp_dp_sum[g_key] - M_W_u)
            wls_4part_rows.append({
                "fold": fold, "arm": f"{g_key}_4mod_ens", "total_prog_mse": tot_w,
                "plate_grand_mse": pg_w, "line_shared_mse": pl_w, "drug_main_mse": pd_w, "line_x_drug_int_mse": pi_w,
            })
            if g_key in grp_dg_sum:
                eval_levelA(g_key, grp_dg_sum[g_key], grp_dp_sum[g_key])

        for p_key in PER_MOD_ARMS:
            c_pred_sf[p_key][eids] = pm_cp[p_key]
            v_pred_sf[p_key][eids] = pm_vp[p_key]
            mse_xp_sf[p_key][eids] = pm_ms[p_key]
            _, gp_sp = split_extreme_gaps_boot(pm_sc_sum[p_key], M_f, keep_f, W_boot)
            gp_split_all[p_key][eids] = gp_sp

        if fold == "F1":
            # Save per-model & 4-model-mean SW480 decomposition rows
            for d_s in ("Orig", "IR"):
                for sub_a in MOD_SUB:
                    all_g6, all_g14, all_gm = [], [], []
                    for m in MODELS_TAHOE:
                        trips = sw_mod_acc[(d_s, m, sub_a)]
                        m_g6 = np.mean([t[0] for t in trips], axis=0)
                        m_g14 = np.mean([t[1] for t in trips], axis=0)
                        m_gm = np.mean([t[2] for t in trips], axis=0)
                        all_g6.append(m_g6); all_g14.append(m_g14); all_gm.append(m_gm)
                        sw480_rows.append({
                            "design": d_s, "model": m, "arm": f"{d_s}:{sub_a}",
                            "concordant_of_20": int(sum(x > 0 for x in m_gm)),
                            "mean_gap": float(np.mean(m_gm)), "median_gap": float(np.median(m_gm)),
                            "plate6_mean_gap": float(np.mean(m_g6)), "plate14_mean_gap": float(np.mean(m_g14)),
                            "pct_of_measured_mean_gap": 100.0 * float(np.mean(m_gm)) / MEAS_SW_GAP,
                        })
                    ens_g6 = np.mean(all_g6, axis=0); ens_g14 = np.mean(all_g14, axis=0); ens_gm = np.mean(all_gm, axis=0)
                    sw480_rows.append({
                        "design": d_s, "model": "4-model mean", "arm": f"{d_s}:{sub_a}",
                        "concordant_of_20": int(sum(x > 0 for x in ens_gm)),
                        "mean_gap": float(np.mean(ens_gm)), "median_gap": float(np.median(ens_gm)),
                        "plate6_mean_gap": float(np.mean(ens_g6)), "plate14_mean_gap": float(np.mean(ens_g14)),
                        "pct_of_measured_mean_gap": 100.0 * float(np.mean(ens_gm)) / MEAS_SW_GAP,
                    })

        # 3) Axis 1: Per-held-out-cell-line magnitude recovery across all_2009 entries in this fold!
        mk2009_f = in2009_f
        for li, lname in enumerate(lines_all):
            # Entries in all_2009 where line `li` is present on both plates
            ok_e = np.flatnonzero(mk2009_f & keep_f[:, li])
            # Demean each entry across its dual-plate lines
            y0_c, y1_c = [], []
            x_arms_c: dict[str, tuple[list[float], list[float]]] = {
                a: ([], []) for a in ("Pooled+unified", "Orig:const", "Orig:unified", "IR:const", "IR:unified")
            }
            for ei in ok_e:
                kp = keep_f[ei]
                y0_c.append(float(M_f[ei, li, 0] - M_f[ei, kp, 0].mean()))
                y1_c.append(float(M_f[ei, li, 1] - M_f[ei, kp, 1].mean()))
                for a in x_arms_c:
                    src = det_sc_store[a] if a in det_sc_store else grp_sc_sum[a]
                    x_arms_c[a][0].append(float(src[ei, li, 0] - src[ei, kp, 0].mean()))
                    x_arms_c[a][1].append(float(src[ei, li, 1] - src[ei, kp, 1].mean()))
            y0_a, y1_a = np.array(y0_c), np.array(y1_c)
            c_rep_l = float(np.mean(y0_a * y1_a))
            v_meas_l = float(0.5 * (np.mean(y0_a ** 2) + np.mean(y1_a ** 2)))
            organ_str = organ_map.get(str(lname), "Unknown")
            is_gut = any(g in organ_str.lower() for g in ("colon", "intestin", "rectum", "cecum", "stomach", "colorectal"))
            rec_l = {
                "fold": fold, "cell_line": str(lname), "organ": organ_str, "is_gut": bool(is_gut),
                "n_entries_2009": len(ok_e),
                "untreated_dist_from_train_mean": float(tot_norm_te[li]),
                "out_of_train_subspace_norm": float(orth_norm_te[li]),
                "out_of_train_subspace_frac": float(orth_frac_te[li]),
                "untreated_growth_z": float(te_growth_z[li]),
                "line_c_rep": c_rep_l,
                "line_rms_bio": float(np.sqrt(max(c_rep_l, 0.0))),
                "line_beta_rep": float(c_rep_l / max(v_meas_l, 1e-30)),
            }
            for a, (x0_l, x1_l) in x_arms_c.items():
                x0_a, x1_a = np.array(x0_l), np.array(x1_l)
                cp_l = float(0.5 * (np.mean(x0_a * y1_a) + np.mean(x1_a * y0_a)))
                vp_l = float(0.5 * (np.mean(x0_a ** 2) + np.mean(x1_a ** 2)))
                rec_l[f"kappa_{a}"] = float(cp_l / c_rep_l) if c_rep_l > 1e-8 else np.nan
                rec_l[f"qbio_ens_{a}"] = float((2.0 * cp_l - vp_l) / c_rep_l) if c_rep_l > 1e-8 else np.nan
                rec_l[f"mse_xp_{a}"] = float(0.5 * (np.mean((x0_a - y1_a) ** 2) + np.mean((x1_a - y0_a) ** 2)))
            line_axis_rows.append(rec_l)

        del grp_dg_sum, grp_dp_sum, grp_sc_sum, det_sc_store
        trim_mem()
        print(f"  [Part 3.1 Tahoe {fold}] done in {time.monotonic()-tf:.1f}s (RSS {rss_mb():.0f} MB)", flush=True)

    # Save Level A, SW480 decomposition, WLS 4-part, Cell-line axis, and 14-rank calibration curve!
    df_lvlA = pd.DataFrame(levelA_rows)
    df_lvlA_3f = df_lvlA.groupby(["dataset", "space", "arm"], as_index=False)[
        ["cohort_drug_mean_slope", "cohort_drug_mean_rms_ratio", "cohort_drug_mean_r2", "within_unit_total_rms_ratio"]
    ].mean()
    df_lvlA_3f["fold"] = "3-fold_mean"
    pd.concat([df_lvlA, df_lvlA_3f], ignore_index=True).to_csv(res_dir / "p3_levelA_cohort_drug_magnitude.csv", index=False)

    pd.DataFrame(sw480_rows).to_csv(res_dir / "p3_sw480_hepg2_decomposition.csv", index=False)

    df_wls = pd.DataFrame(wls_4part_rows)
    df_wls_3f = df_wls.groupby("arm", as_index=False)[
        ["total_prog_mse", "plate_grand_mse", "line_shared_mse", "drug_main_mse", "line_x_drug_int_mse"]
    ].mean()
    df_wls_3f["fold"] = "3-fold_mean"
    pd.concat([df_wls, df_wls_3f], ignore_index=True).to_csv(res_dir / "p3_tahoe_4part_wls_mse_decomp.csv", index=False)

    df_lines = pd.DataFrame(line_axis_rows)
    df_lines.to_csv(res_dir / "p3_underestimation_by_cell_line.csv", index=False)

    r14_rows = []
    for arm, acc in rank14_curve_accum.items():
        for rk in range(14):
            c_v = float(acc["cnt"][rk])
            m_v = float(acc["meas_sum"][rk] / max(c_v, 1.0))
            p_v = float(acc["pred_sum"][rk] / max(c_v, 1.0))
            r14_rows.append({
                "arm": arm, "opposite_plate_rank": rk + 1, "n_entries": int(c_v),
                "mean_measured_centered": m_v, "mean_predicted_centered": p_v,
                "ratio_pred_to_meas": p_v / m_v if abs(m_v) > 1e-6 else np.nan,
            })
    pd.DataFrame(r14_rows).to_csv(res_dir / "p3_tahoe_14rank_calibration_curve.csv", index=False)

    # Compute standardized weights w_std = 1 / max(v_train_entry, floor_p10) and natural weights w_nat = 1.0!
    pos_vt = v_train_entry[np.isfinite(v_train_entry) & (v_train_entry > 0)]
    vt_floor = float(np.quantile(pos_vt, 0.10))
    w_std_gl = 1.0 / np.maximum(np.where(np.isfinite(v_train_entry), v_train_entry, vt_floor), vt_floor)
    w_std_gl /= np.mean(w_std_gl[in2009])  # normalize mean weight on all_2009 to 1.0
    w_nat_gl = np.ones(E_tot, dtype=np.float64)

    # Summarize M1, M2, M3 across all strata & specs with B=2,000 paired 14-line bootstrap 95% CIs!
    def summarize_stratum_moments(mk: np.ndarray, w_e: np.ndarray, w_tag: str, spec: str, use_ens_var: bool = False) -> dict:
        idx = np.flatnonzero(mk)
        wv = w_e[idx]
        cr = c_rep_all[idx]     # (n, Bp1)
        vm = v_meas_all[idx]
        cp = c_pred_sf[spec][idx]
        vp = (v_pred_ens[spec][idx] if (use_ens_var and spec in v_pred_ens) else v_pred_sf[spec][idx])
        ms = (vm + vp - 2.0 * cp) if use_ens_var else mse_xp_sf[spec][idx]
        gm = gm_split_all[idx]
        gp = gp_split_all[spec][idx]

        ok = np.isfinite(cr) & np.isfinite(vm) & np.isfinite(cp) & np.isfinite(vp)
        W2 = np.where(ok, wv[:, None], 0.0)
        S_cr = np.sum(W2 * np.where(ok, cr, 0.0), axis=0)
        S_vm = np.sum(W2 * np.where(ok, vm, 0.0), axis=0)
        S_cp = np.sum(W2 * np.where(ok, cp, 0.0), axis=0)
        S_vp = np.sum(W2 * np.where(ok, vp, 0.0), axis=0)
        S_ms = np.sum(W2 * np.where(ok, ms, 0.0), axis=0) / np.maximum(np.sum(W2, axis=0), 1e-30)

        with np.errstate(invalid="ignore", divide="ignore"):
            beta_rep_b = S_cr / S_vm
            beta_raw_b = S_cp / S_vm
            kappa_b = np.where(S_cr > 1e-12, S_cp / S_cr, np.nan)
            b_emp_b = np.where(S_cr > 1e-12, np.sqrt(np.maximum(S_vp, 0.0) / S_cr), np.nan)
            q_bio_b = np.where(S_cr > 1e-12, (2.0 * S_cp - S_vp) / S_cr, np.nan)

        ok_g = np.isfinite(gm) & np.isfinite(gp)
        Wg = np.where(ok_g, 1.0, 0.0)  # M3 extreme gap is always in natural log-expression units!
        cnt_g = np.maximum(np.sum(Wg, axis=0), 1.0)
        gm_b = np.sum(np.where(ok_g, gm, 0.0), axis=0) / cnt_g
        gp_b = np.sum(np.where(ok_g, gp, 0.0), axis=0) / cnt_g
        with np.errstate(invalid="ignore", divide="ignore"):
            gr_b = np.where(gm_b > 1e-9, 100.0 * gp_b / gm_b, np.nan)
        pos_gp_frac = float(np.mean(gp[ok_g[:, 0], 0] > 1e-12)) if np.any(ok_g[:, 0]) else np.nan

        def ci(arr_b: np.ndarray) -> tuple[float, float, float]:
            pt = float(arr_b[0])
            fb = arr_b[1:][np.isfinite(arr_b[1:])]
            if len(fb) < 10:
                return pt, np.nan, np.nan
            return pt, float(np.quantile(fb, 0.025)), float(np.quantile(fb, 0.975))

        k_pt, k_lo, k_hi = ci(kappa_b)
        b_pt, b_lo, b_hi = ci(b_emp_b)
        q_pt, q_lo, q_hi = ci(q_bio_b)
        br_pt, br_lo, br_hi = ci(beta_raw_b)
        brep_pt, _, _ = ci(beta_rep_b)
        gm_pt, _, _ = ci(gm_b)
        gp_pt, gp_lo, gp_hi = ci(gp_b)
        gr_pt, gr_lo, gr_hi = ci(gr_b)
        ms_pt, ms_lo, ms_hi = ci(S_ms)

        return {
            "n_entries": int(len(idx)),
            "weighting": w_tag,
            "basis": "four_model_ensemble" if use_ens_var else "single_fit_mean",
            "arm": spec,
            "beta_rep": brep_pt,
            "beta_raw": br_pt, "beta_raw_ci95_lo": br_lo, "beta_raw_ci95_hi": br_hi,
            "kappa_emp": k_pt, "kappa_ci95_lo": k_lo, "kappa_ci95_hi": k_hi,
            "b_emp": b_pt, "b_ci95_lo": b_lo, "b_ci95_hi": b_hi,
            "q_bio": q_pt, "q_bio_ci95_lo": q_lo, "q_bio_ci95_hi": q_hi,
            "mse_xp": ms_pt, "mse_xp_ci95_lo": ms_lo, "mse_xp_ci95_hi": ms_hi,
            "split_gap_meas": gm_pt,
            "split_gap_pred": gp_pt, "split_gap_pred_ci95_lo": gp_lo, "split_gap_pred_ci95_hi": gp_hi,
            "split_gap_recovery_pct": gr_pt, "split_gap_recovery_pct_ci95_lo": gr_lo, "split_gap_recovery_pct_ci95_hi": gr_hi,
            "split_gap_pos_frac": pos_gp_frac,
            "_q_boot": q_bio_b, "_k_boot": kappa_b, "_gr_boot": gr_b, "_ms_boot": S_ms,
        }

    mag_rows = []
    mag_delta_rows = []
    for sname, mk in strata:
        for w_tag, w_vec in (("std", w_std_gl), ("nat", w_nat_gl)):
            cache_s = {}
            for spec in ALL_EVAL_SPECS:
                rec = summarize_stratum_moments(mk, w_vec, w_tag, spec, use_ens_var=False)
                cache_s[spec] = rec
                mag_rows.append({"stratum": sname, **{k: v for k, v in rec.items() if not k.startswith("_")}})
            # Also record 4-model ensemble Q_bio on key strata
            if sname in ("all_2009", "div_204", "growth_81", "strict_433", "strong_both_826", "weak_mod_1183"):
                for gspec in ("Orig:const", "Orig:unified", "IR:const", "IR:unified"):
                    rec_e = summarize_stratum_moments(mk, w_vec, w_tag, gspec, use_ens_var=True)
                    mag_rows.append({"stratum": sname, **{k: v for k, v in rec_e.items() if not k.startswith("_")}})

            # Paired deltas on kappa_emp, Q_bio, split_gap_recovery_pct, and mse_xp
            for a1, a2 in [
                ("Pooled+unified", "Pooled_baseline"),
                ("Orig:unified", "Orig:raw"),
                ("IR:unified", "IR:raw"),
                ("Orig:unified", "Pooled+unified"),
                ("IR:unified", "Pooled+unified"),
                ("IR:const", "Pooled_baseline"),
                ("IR:unified", "Orig:unified"),
            ]:
                r1, r2 = cache_s[a1], cache_s[a2]
                for mkey, bkey in (("kappa_emp", "_k_boot"), ("q_bio", "_q_boot"), ("split_gap_recovery_pct", "_gr_boot"), ("mse_xp", "_ms_boot")):
                    db = r1[bkey] - r2[bkey]
                    pt_d = float(db[0])
                    fdb = db[1:][np.isfinite(db[1:])]
                    lo = float(np.quantile(fdb, 0.025)) if len(fdb) >= 10 else np.nan
                    hi = float(np.quantile(fdb, 0.975)) if len(fdb) >= 10 else np.nan
                    mag_delta_rows.append({
                        "stratum": sname, "weighting": w_tag, "contrast": f"{a1} - {a2}",
                        "metric": mkey, "delta": pt_d, "ci95_lo": lo, "ci95_hi": hi,
                        "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                    })

    pd.DataFrame(mag_rows).to_csv(res_dir / "p3_tahoe_levelB_strata_magnitude.csv", index=False)
    pd.DataFrame(mag_delta_rows).to_csv(res_dir / "p3_tahoe_levelB_paired_deltas.csv", index=False)

    # Quantitative Prediction Accompaniment Test: Do ranking improvements (Delta_rho > 0) accompany
    # quantitative between-line error improvements (Delta_MSE_xp < 0, Delta_MAE_xp < 0)?
    accomp_rows = []
    for a1, a2 in [
        ("Orig:unified", "Orig:raw"),
        ("IR:unified", "IR:raw"),
        ("Pooled+unified", "Pooled_baseline"),
        ("Orig:unified", "Pooled+unified"),
        ("IR:unified", "Pooled+unified"),
        ("IR:const", "Pooled_baseline"),
    ]:
        for sname, mk in (("all_2009", in2009), ("div_204", div204), ("growth_81", setB["in_81"].to_numpy(bool)), ("strict_433", setB["in_433"].to_numpy(bool))):
            dr = pt_entry_rho[a1][mk] - pt_entry_rho[a2][mk]
            dm_mse = pt_entry_mse_xp[a1][mk] - pt_entry_mse_xp[a2][mk]
            dm_mae = pt_entry_mae_xp[a1][mk] - pt_entry_mae_xp[a2][mk]
            ok = np.isfinite(dr) & np.isfinite(dm_mse)
            # Also for Pooled_baseline (whose rho is NaN on unclipped rows), treat NaN flat baseline rho as 0.0
            dr_z = np.where(np.isfinite(pt_entry_rho[a1][mk]), pt_entry_rho[a1][mk], 0.0) - np.where(np.isfinite(pt_entry_rho[a2][mk]), pt_entry_rho[a2][mk], 0.0)
            ok_z = np.isfinite(dm_mse)
            sp_r = float(spearmanr(dr_z[ok_z], -dm_mse[ok_z]).statistic) if ok_z.sum() >= 5 else np.nan
            accomp_rows.append({
                "contrast": f"{a1} vs {a2}", "stratum": sname, "n_entries": int(ok_z.sum()),
                "mean_delta_rho_joint_finite": float(np.mean(dr[ok])) if ok.any() else np.nan,
                "mean_delta_rho_nan_as_0": float(np.mean(dr_z[ok_z])),
                "mean_delta_mse_xp": float(np.mean(dm_mse[ok_z])),
                "mean_delta_mae_xp": float(np.mean(dm_mae[ok_z])),
                "pct_entries_rho_improved": 100.0 * float(np.mean(dr_z[ok_z] > 0.0)),
                "pct_entries_mse_xp_reduced": 100.0 * float(np.mean(dm_mse[ok_z] < 0.0)),
                "pct_joint_rho_up_AND_mse_down": 100.0 * float(np.mean((dr_z[ok_z] > 0.0) & (dm_mse[ok_z] < 0.0))),
                "spearman_delta_rho_vs_mse_reduction": sp_r,
            })
    pd.DataFrame(accomp_rows).to_csv(res_dir / "p3_tahoe_quantitative_accompaniment.csv", index=False)

    # Variance-Bias Post-Hoc Amplitude Multiplier Sweep gamma in GAMMA_GRID on all_2009 & div_204!
    # Scaling centered predictions by gamma multiplies C_pred by gamma, V_pred by gamma^2, G_pred by gamma, and leaves Spearman rho invariant (for gamma > 0)!
    gamma_rows = []
    for sname, mk in (("all_2009", in2009), ("div_204", div204), ("growth_81", setB["in_81"].to_numpy(bool))):
        for w_tag, w_vec in (("std", w_std_gl), ("nat", w_nat_gl)):
            for spec in ("Pooled+unified", "Orig:unified", "IR:unified"):
                for use_ens in (False, True):
                    if spec == "Pooled+unified" and use_ens:
                        continue
                    base_r = summarize_stratum_moments(mk, w_vec, w_tag, spec, use_ens_var=use_ens)
                    k0, b0, gr0 = base_r["kappa_emp"], base_r["b_emp"], base_r["split_gap_recovery_pct"]
                    gamma_star_emp = k0 / max(b0 * b0, 1e-12)
                    q_star_emp = (k0 * k0) / max(b0 * b0, 1e-12)
                    for gam in GAMMA_GRID:
                        q_g = 2.0 * gam * k0 - (gam * gam) * (b0 * b0)
                        gamma_rows.append({
                            "stratum": sname, "weighting": w_tag,
                            "basis": "four_model_ensemble" if use_ens else "single_fit_mean",
                            "arm": spec, "gamma": gam,
                            "scaled_kappa_emp": gam * k0,
                            "scaled_b_emp": gam * b0,
                            "scaled_q_bio": q_g,
                            "scaled_split_gap_recovery_pct": gam * gr0,
                            "oracle_opt_gamma_on_stratum": gamma_star_emp,
                            "max_achievable_q_bio_at_opt_gamma": q_star_emp,
                        })
    pd.DataFrame(gamma_rows).to_csv(res_dir / "p3_tahoe_amplitude_sweep_gamma.csv", index=False)

    # Axis 2: Underestimation stratified across all 93 Drugs & Training Drug-Selectivity Tertiles!
    drug_rows = []
    for p_code, df_d in setB[setB["in_2009"]].groupby("p_code"):
        idx_d = df_d["entry_id"].to_numpy(np.int64)
        vt_mean = float(np.nanmean(v_train_entry[idx_d])) if np.any(np.isfinite(v_train_entry[idx_d])) else np.nan
        cr_d = float(np.nansum(w_std_gl[idx_d] * c_rep_all[idx_d, 0]))
        vm_d = float(np.nansum(w_std_gl[idx_d] * v_meas_all[idx_d, 0]))
        gm_slice = gm_split_all[idx_d, 0]
        gm_d = float(np.nanmean(gm_slice)) if np.any(np.isfinite(gm_slice)) else np.nan
        rec_d = {
            "p_code": int(p_code), "drug": str(df_d["drug"].iloc[0]),
            "drug_base": str(df_d["drug_base"].iloc[0]), "moa_fine": str(df_d["moa_fine"].iloc[0]),
            "n_entries_2009": len(idx_d),
            "mean_train_bio_var": vt_mean,
            "mean_abs_rho_train": float(np.mean(np.abs(df_d["training_control_response"]))),
            "heldout_beta_rep_std": cr_d / max(vm_d, 1e-30),
            "split_gap_meas": gm_d,
        }
        for spec in ("Pooled+unified", "Orig:const", "Orig:unified", "IR:const", "IR:unified"):
            cp_d = float(np.nansum(w_std_gl[idx_d] * c_pred_sf[spec][idx_d, 0]))
            vp_d = float(np.nansum(w_std_gl[idx_d] * v_pred_sf[spec][idx_d, 0]))
            gp_slice = gp_split_all[spec][idx_d, 0]
            gp_d = float(np.nanmean(gp_slice)) if np.any(np.isfinite(gp_slice)) else np.nan
            rec_d[f"kappa_{spec}"] = cp_d / cr_d if cr_d > 1e-9 else np.nan
            rec_d[f"qbio_{spec}"] = (2.0 * cp_d - vp_d) / cr_d if cr_d > 1e-9 else np.nan
            rec_d[f"gap_pct_{spec}"] = 100.0 * gp_d / gm_d if gm_d > 1e-6 else np.nan
            rec_d[f"rho_{spec}"] = float(np.nanmean(pt_entry_rho[spec][idx_d]))
        drug_rows.append(rec_d)
    df_drugs = pd.DataFrame(drug_rows)
    df_drugs["train_selectivity_tertile"] = pd.qcut(df_drugs["mean_train_bio_var"], 3, labels=["T1_low_selectivity", "T2_mid_selectivity", "T3_high_selectivity"])
    df_drugs.to_csv(res_dir / "p3_underestimation_by_drug.csv", index=False)

    # Also summarize the 3 training drug-selectivity tertiles explicitly!
    tert_rows = []
    for tlab, df_t in df_drugs.groupby("train_selectivity_tertile", observed=True):
        mk_t = in2009 & setB["p_code"].isin(set(df_t["p_code"])).to_numpy(bool)
        for spec in ("Pooled+unified", "Orig:const", "Orig:unified", "IR:const", "IR:unified"):
            r_std = summarize_stratum_moments(mk_t, w_std_gl, "std", spec, use_ens_var=False)
            r_nat = summarize_stratum_moments(mk_t, w_nat_gl, "nat", spec, use_ens_var=False)
            tert_rows.append({
                "train_selectivity_tertile": str(tlab), "n_drugs": len(df_t), "n_entries": int(mk_t.sum()),
                "arm": spec,
                "kappa_std": r_std["kappa_emp"], "q_bio_std": r_std["q_bio"],
                "kappa_nat": r_nat["kappa_emp"], "q_bio_nat": r_nat["q_bio"],
                "split_gap_meas": r_std["split_gap_meas"], "split_gap_pred": r_std["split_gap_pred"],
                "split_gap_recovery_pct": r_std["split_gap_recovery_pct"],
            })
    pd.DataFrame(tert_rows).to_csv(res_dir / "p3_underestimation_by_drug_selectivity_tertile.csv", index=False)

    # Axis 3: Underestimation stratified across all 45 Hallmark biological programs!
    prog_rows = []
    for pname, df_p in setB[setB["in_2009"]].groupby("program"):
        mk_p = in2009 & (setB["program"].to_numpy(str) == str(pname))
        rec_p = {"program": str(pname), "is_cell_division": str(pname) in CELL_DIVISION, "n_entries_2009": int(mk_p.sum())}
        for spec in ("Pooled+unified", "Orig:const", "Orig:unified", "IR:const", "IR:unified"):
            r_p = summarize_stratum_moments(mk_p, w_std_gl, "std", spec, use_ens_var=False)
            if spec == "Pooled+unified":
                rec_p["beta_rep"] = r_p["beta_rep"]
                rec_p["split_gap_meas"] = r_p["split_gap_meas"]
            rec_p[f"kappa_{spec}"] = r_p["kappa_emp"]
            rec_p[f"qbio_{spec}"] = r_p["q_bio"]
            rec_p[f"gap_pct_{spec}"] = r_p["split_gap_recovery_pct"]
            rec_p[f"rho_{spec}"] = float(np.nanmean(pt_entry_rho[spec][mk_p]))
        prog_rows.append(rec_p)
    pd.DataFrame(prog_rows).sort_values("kappa_IR:unified", ascending=False).to_csv(res_dir / "p3_underestimation_by_program.csv", index=False)

    print(f"[Part 3.1 Tahoe Magnitude] Complete in {time.monotonic()-t0:.1f}s", flush=True)


# ==============================================================================
# SECTION 2: PARSE PBMC CROSS-DONOR MAGNITUDE RECOVERY (IFN-alpha/gamma & 50 Hallmark)
# ==============================================================================
def run_parse_magnitude(res_dir: Path, checks: dict) -> None:
    t0 = time.monotonic()
    print("\n=== [Part 3.2] Parse PBMC Cross-Donor Magnitude Recovery (Disjoint Split Controls) ===", flush=True)
    import ifn_solid as PS
    import items_1_3 as PI
    import jean_checks as PJ
    import multimetric_parse as PM
    import pullback_parse as PP

    GROUPS = ("G1", "G2", "G3")
    PARSE_ARMS = ["Pooled_baseline", "Pooled+const", "Pooled+unified",
                  "replay:raw", "replay:const", "replay:unified",
                  "ir:raw", "ir:const", "ir:unified"]

    # Collect per-entry split-control moments across G1-G3:
    # On Parse, each context q has two disjoint control pools:
    #   Y_in  = T - C_in   (256-cell training/anchor pool C_q or input bag b_q)
    #   Y_ref = T - C_ref  (independent reference pool from PJ.reference_means!)
    # Because C_in (and b_q subset of C_in) is disjoint from C_ref:
    #   - Prediction X uses b_q (disjoint from C_ref!), so Cov(X, Y_ref) has ZERO shared-control bias!
    #   - Replicate biological donor variance C_split_rep = Cov(T - C_in, T - C_ref) has ZERO shared control-noise inflation
    #     (and only single-pool treated noise; we report both raw slope against Var(Y_ref), split-control kappa_split = Cov(X, Y_ref)/Cov(Y_in, Y_ref),
    #      and split-selected extreme-donor gap: select top-1 vs bottom-1 donor in each 4-donor cell-type on Y_in and read out on Y_ref / X, or top-3 vs bot-3 across 12 contexts!).
    entry_records = []
    levelA_p_rows = []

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

        tu = tr["units"]
        t_ci_map = {c: i for i, c in enumerate(t_labels)}
        t_ui = np.array([t_ci_map[str(c)] for c in tu["context"]], dtype=np.int64)
        refit_hook = UO.make_refit_offset_hook(
            tu["truth"].astype(np.float64), t_ui, tu["p_code"].astype(np.int64),
            {i: tr["C"][i].astype(np.float64) for i in range(len(t_labels))},
            np.arange(len(t_labels), dtype=np.int64), t_donors, weights=tu["weight"].astype(np.float64),
        )
        ufit = UO.fit_unified_offset(X_tr, Y_tr, t_donors, t_ctypes, refit_hook=refit_hook, feature_mode="unstd", min_groups_for_global=4)
        off_uni = ufit.predict(X_te, strata_te=h_ctypes)
        off_const = g["K"].astype(np.float64)

        all_ctx = sorted(set(h_labels) | set(t_labels))
        ref_map = PJ.reference_means(group, all_ctx)
        h_C_ref = np.stack([ref_map[c].astype(np.float64) for c in h_labels])
        h_C_in = he["C"].astype(np.float64)
        b_u = X_te[ui]
        C_ref_u = h_C_ref[ui]
        C_in_u = h_C_in[ui]

        W_dict = PP.programs(group)
        prog_names = sorted(k for k in W_dict if k.startswith("HALLMARK_"))
        W_mat = np.column_stack([W_dict[k] for k in prog_names]).astype(np.float64)
        n_pr = len(prog_names)
        idx_ifna = prog_names.index("HALLMARK_INTERFERON_ALPHA_RESPONSE")
        idx_ifng = prog_names.index("HALLMARK_INTERFERON_GAMMA_RESPONSE")

        # Build arm predictions in program space (and gene space for Level A)
        arm_prog: dict[str, np.ndarray] = {}
        for dname_a, Q_d in (
            ("Pooled_baseline", A_),
            ("Pooled+const", A_ + off_const[ui]),
            ("Pooled+unified", A_ + off_uni[ui]),
        ):
            dg = np.maximum(Q_d - b_u, -b_u)
            dp = dg @ W_mat
            arm_prog[dname_a] = dp
            # Level A cohort cytokine-mean response recovery
            h_pc = u["p_code"].astype(np.int64)
            u_pcs = np.unique(h_pc)
            mp_g = np.stack([w[h_pc == pc] @ dg[h_pc == pc] / w[h_pc == pc].sum() for pc in u_pcs])
            my_g = np.stack([w[h_pc == pc] @ (T[h_pc == pc] - C_ref_u[h_pc == pc]) / w[h_pc == pc].sum() for pc in u_pcs])
            xc = mp_g.ravel() - mp_g.mean(); yc = my_g.ravel() - my_g.mean()
            levelA_p_rows.append({
                "dataset": "Parse_PBMC", "fold": group, "space": "2000_genes", "arm": dname_a,
                "cohort_drug_mean_slope": float((xc @ yc) / max(float(yc @ yc), 1e-30)),
                "cohort_drug_mean_rms_ratio": float(np.linalg.norm(mp_g) / max(float(np.linalg.norm(my_g)), 1e-30)),
                "cohort_drug_mean_r2": float(1.0 - np.sum((mp_g - my_g) ** 2) / max(float(np.sum(yc ** 2)), 1e-30)),
            })

        # Average 2 models x 3 seeds = 6 fits for replay & ir (computing single-fit variances separately!)
        mod_prog_fits: dict[str, list[np.ndarray]] = {f"{d}:{s}": [] for d in ("replay", "ir") for s in ("raw", "const", "unified")}
        root = PARSE_SUPP if group == "G2" else PARSE_HIST
        for model in ("summary", "deepsets"):
            for s_int in PP.SEEDS:
                for dname, folder_tag in (("replay", "natural-plain"), ("ir", "natural-input-relative")):
                    p_npz = root / group / folder_tag / f"{model}-{s_int}" / "PREDICTIONS.npz"
                    Q = PS.read_rows(p_npz, g["keys"])[0].astype(np.float64)
                    base_rem = Q - PI.ctx_mean(Q - A_, ctx, w)[1][ui]
                    for sub_a, P_arm in (("raw", Q), ("const", base_rem + off_const[ui]), ("unified", base_rem + off_uni[ui])):
                        dg = np.maximum(P_arm, 0.0) - b_u
                        mod_prog_fits[f"{dname}:{sub_a}"].append(dg @ W_mat)
        for k_m, lst in mod_prog_fits.items():
            arm_prog[k_m] = np.mean(lst, axis=0)

        # Evaluate cross-context / cross-donor magnitude recovery across cytokines x Hallmark programs:
        #   Scope 1: pooled_12ctx (across 12 held-out donor x cell-type contexts per cytokine; top-3 vs bot-3 split-control selected!)
        #   Scope 2: celltype_centered_12ctx_IFN (IFN-alpha & IFN-gamma on IFN-alpha/beta/gamma/omega/lambda cytokines, cell-type-mean subtracted to isolate pure 4-donor differences!)
        Y_ref_W = (T - C_ref_u) @ W_mat
        Y_in_W = (T - C_in_u) @ W_mat
        h_pc = u["p_code"].astype(np.int64)
        p_names_map = dict(zip(u["p_code"].astype(int), [str(x) for x in u.get("perturbation", u["p_code"])]))
        # Check IFN cytokine codes from PS if available
        ifn_p_codes = set()
        if hasattr(PS, "ifn_codes"):
            try:
                ifn_p_codes = set(int(x) for x in PS.ifn_codes(group))
            except Exception:
                pass
        if not ifn_p_codes:
            for pc_v, pstr in p_names_map.items():
                if "IFN" in pstr.upper():
                    ifn_p_codes.add(int(pc_v))

        for pc_v in sorted(set(h_pc.tolist())):
            h_rows = np.flatnonzero(h_pc == pc_v)
            if len(h_rows) < 8:
                continue
            cis = ui[h_rows]
            cts = h_ctypes[cis]
            n_c = len(h_rows)

            for scope_p, p_indices, ct_center in (
                ("pooled_12ctx_all50_hallmark", list(range(n_pr)), False),
                ("pure_donor_ct_centered_all50_hallmark", list(range(n_pr)), True),
                ("pure_donor_ct_centered_IFN_programs", [idx_ifna, idx_ifng], True),
            ):
                for j_pr in p_indices:
                    yr = Y_ref_W[h_rows, j_pr].copy()
                    yi = Y_in_W[h_rows, j_pr].copy()
                    if ct_center:
                        for ct_u in set(cts):
                            m_ct = cts == ct_u
                            yr[m_ct] -= yr[m_ct].mean()
                            yi[m_ct] -= yi[m_ct].mean()
                    else:
                        yr -= yr.mean()
                        yi -= yi.mean()
                    v_ref = float(np.sum(yr * yr) / (n_c - 1))
                    c_sp = float(np.sum(yr * yi) / (n_c - 1))
                    # Split-control selected top-3 vs bottom-3 gap (select on Y_in, read out on disjoint Y_ref and X!)
                    ord_i = np.argsort(yi, kind="mergesort")
                    b3, t3 = ord_i[:3], ord_i[-3:]
                    gm_sp = float(yr[t3].mean() - yr[b3].mean())

                    for aname in PARSE_ARMS:
                        if aname in mod_prog_fits:
                            cps, vps, mss, gps = [], [], [], []
                            for fit_mat in mod_prog_fits[aname]:
                                x = fit_mat[h_rows, j_pr].copy()
                                if ct_center:
                                    for ct_u in set(cts):
                                        m_ct = cts == ct_u
                                        x[m_ct] -= x[m_ct].mean()
                                else:
                                    x -= x.mean()
                                cp_v = float(np.sum(x * yr) / (n_c - 1))
                                vp_v = float(np.sum(x * x) / (n_c - 1))
                                cps.append(cp_v); vps.append(vp_v)
                                mss.append(float(np.sum((x - yr) ** 2) / (n_c - 1)))
                                gps.append(float(x[t3].mean() - x[b3].mean()))
                            cp_f, vp_f, ms_f, gp_f = float(np.mean(cps)), float(np.mean(vps)), float(np.mean(mss)), float(np.mean(gps))
                        else:
                            x = arm_prog[aname][h_rows, j_pr].copy()
                            if ct_center:
                                for ct_u in set(cts):
                                    m_ct = cts == ct_u
                                    x[m_ct] -= x[m_ct].mean()
                            else:
                                x -= x.mean()
                            cp_f = float(np.sum(x * yr) / (n_c - 1))
                            vp_f = float(np.sum(x * x) / (n_c - 1))
                            ms_f = float(np.sum((x - yr) ** 2) / (n_c - 1))
                            gp_f = float(x[t3].mean() - x[b3].mean())
                        entry_records.append({
                            "group": group, "scope": scope_p, "p_code": int(pc_v),
                            "program": prog_names[j_pr], "arm": aname,
                            "v_ref": v_ref, "c_split_rep": c_sp, "c_pred": cp_f, "v_pred": vp_f,
                            "mse_contrast": ms_f, "gm_split": gm_sp, "gp_split": gp_f,
                        })
        del g, sd, tr, he, mod_prog_fits, arm_prog
        trim_mem()

    if len(levelA_p_rows):
        df_la_p = pd.DataFrame(levelA_p_rows)
        df_la_all = pd.read_csv(res_dir / "p3_levelA_cohort_drug_magnitude.csv")
        pd.concat([df_la_all, df_la_p], ignore_index=True).to_csv(res_dir / "p3_levelA_cohort_drug_magnitude.csv", index=False)

    df_pe = pd.DataFrame(entry_records)
    # Group-stratified bootstrap over the 3 groups x cytokines for Parse summary
    p_sum_rows = []
    for scope_p, df_s in df_pe.groupby("scope"):
        for aname in PARSE_ARMS:
            sub_a = df_s[df_s["arm"] == aname]
            S_vr = float(sub_a["v_ref"].sum())
            S_cs = float(sub_a["c_split_rep"].sum())
            S_cp = float(sub_a["c_pred"].sum())
            S_vp = float(sub_a["v_pred"].sum())
            gm_m = float(sub_a["gm_split"].mean())
            gp_m = float(sub_a["gp_split"].mean())
            p_sum_rows.append({
                "scope": scope_p, "n_entries": len(sub_a), "arm": aname,
                "beta_split_rep": S_cs / max(S_vr, 1e-30),
                "beta_raw_vs_ref": S_cp / max(S_vr, 1e-30),
                "kappa_split_emp": S_cp / max(S_cs, 1e-30),
                "b_split_emp": float(np.sqrt(max(S_vp, 0.0) / max(S_cs, 1e-30))),
                "q_bio_split": (2.0 * S_cp - S_vp) / max(S_cs, 1e-30),
                "mean_mse_contrast": float(sub_a["mse_contrast"].mean()),
                "split_gap_meas": gm_m, "split_gap_pred": gp_m,
                "split_gap_recovery_pct": 100.0 * gp_m / max(gm_m, 1e-12),
            })
    pd.DataFrame(p_sum_rows).to_csv(res_dir / "p3_parse_magnitude_recovery.csv", index=False)
    print(f"[Part 3.2 Parse Magnitude] Complete in {time.monotonic()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res_dir = args.out / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    checks: dict = {}
    synth = run_synthetic_oracle_test()
    (res_dir / "p3_synthetic_oracle_check.json").write_text(json.dumps(synth, indent=2))
    checks["synthetic_oracle_1p0_kappa"] = synth["cases"]["1.0"]["kappa_emp_debiased"]
    checks["synthetic_oracle_1p0_qbio"] = synth["cases"]["1.0"]["q_bio_debiased"]
    checks["synthetic_oracle_1p0_split_gap"] = synth["cases"]["1.0"]["split_gap_ratio_unbiased"]
    run_tahoe_magnitude(res_dir, checks)
    run_parse_magnitude(res_dir, checks)
    checks["part3_wall_sec"] = float(time.monotonic() - t0)
    checks["part3_peak_rss_mb"] = rss_mb()
    (res_dir / "p3_checks.json").write_text(json.dumps(checks, indent=2))
    print(f"\n=== [Part 3 ALL COMPLETE] wall={checks['part3_wall_sec']:.1f}s, peak_rss={checks['part3_peak_rss_mb']:.1f} MB ===", flush=True)


if __name__ == "__main__":
    main()
