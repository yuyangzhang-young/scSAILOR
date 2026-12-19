#!/usr/bin/env python3
"""Single-pass Tahoe-100M runner for Experiments A & B (`scsailor-jean-step-further-20261219`).

Experiment A (Tahoe Discrete-to-Continuous Non-Neural Baseline Ladder, `CC BY 4.0`):
  - Reproduces `Pooled_baseline`, `Plate_baseline`, `Pooled+const`, `Pooled+unified`, `Plate+unified`,
    and all 24/fold neural arms to bit-exact parity (`<= 1e-12`) with `jean-followup-tasks12-20261219-r02`
    and `jean-three-analyses-20261219-r03` across 42 solid-tumor lines (`0` CML).
  - Rung A1 (Cancer Organ / Tissue-of-Origin Matching, `12+` organs in `LINE_NAMES.csv`):
      * `Organ_unshrunk+Plate+unified` (diagnostic `tau = 0` with `r_plate` fallback)
      * `Organ+Plate+unified` (28-line inner-LOLO Empirical-Bayes count-shrunk known organ)
      * `Organ_inferred+Plate+unified` (100% zero-metadata hard ridge organ + inferred plate)
      * `Organ_soft+Plate+unified` (100% zero-metadata Euclidean simplex-projected soft ridge organ mixture)
  - Rung A2 (Continuous Non-Neural Linear Ridge on 256-Cell Untreated Expression):
      * `LinearRidge_Mean_DC+Plate+unified` (100% zero-metadata 28-line inner-LOLO double-centered `unstd` KRR)
      * `LinearRidge_Mean_DC_perdrug+Plate+unified` (diagnostic per-drug `alpha*_{f,q}`)
      * `LinearRidge_Mean+Plate+unified`, `LinearRidge_Var+Plate+unified`, `LinearRidge_Cells+Plate+unified`
        (archived `a2_readers.py` LOLO ridge ladder aligned with frozen `unified_offset.py`).

Experiment B (Tahoe Zero-Retraining Stratum-Mean Debiasing & Within-Stratum Contrast Shrinkage):
  - Operates on all 72 full train+outer `.npz` neural fits (`Summary-statistics`, `DeepSets`,
    `Attention`, `State (official)` x `{Orig, IR}` x 3 seeds x 3 folds) with zero retraining and
    zero held-out truth access during calibration:
      * `Arm B1` (`B1_debiased`, gamma = 1, 0 hyperparams, 100% single-context inductive)
      * `Arm B2` (`B2_shrunk`, 1 training-frozen scalar `gamma_iv_oof` via inner-recentered
        equal-unit-weight exact operator-trace OOF ridge instrument with `lambda = +inf` null gate,
        100% single-context inductive; plus pre-specified diagnostic `B2_demem`)
      * `Arm B3` (`B3_cohort_g1`, `B3_cohort_gIV`, segregated secondary multi-context unlabeled
        cohort post-processing, 0 test truth `T`).
  - Strictly enforces `scoring_basis` non-mixing (`single_fit_metric_mean`, `seed3_pred_ensemble`,
    `four_model_ensemble`) across every level and paired delta (`AGENTS.md §10`).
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
import hashlib
import json
import re
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
STUDY = Path(os.environ.get("SCSAILOR_STUDY_ROOT", "."))
DELIV = STUDY / "deliverables"
WORK = Path(os.environ.get("SCSAILOR_WORK_ROOT", "work"))
os.environ.setdefault("SCSAILOR_DATA", str(WORK / "data-roots/public-root-names2"))

REF_THREE_DIR = DELIV / "scsailor-jean-three-analyses-20261219"
T9M_DIR = DELIV / "scsailor-tahoe-nine-metrics-20261217"
MS_DIR = DELIV / "scsailor-mechanism-suite-20261217"
INFO_DIR = DELIV / "jean-information-sources-20261109"
INFO_WORK = WORK / "jean-information-sources-20261109"

R03_DIR = WORK / "scsailor-jean-three-analyses-20261219/runs/jean-three-analyses-20261219-r03/results"
R02_TASKS12_DIR = WORK / "scsailor-jean-three-analyses-20261219/runs/jean-followup-tasks12-20261219-r02/results"
T9M_R01 = WORK / "scsailor-tahoe-nine-metrics-20261217/runs/tahoe-nine-metrics-20261217-r01/results"
HRD_R03 = DELIV / "scsailor-hallmark-ranking-20261213/runs/hallmark-ranking-20261213-r03"
TR_REF = DELIV / "scsailor-tahoe-rescore-20261216/reference"
DRUG_META_PATH = WORK / "external-tahoe-drug-metadata-20261110/drug_metadata.parquet"
FIG1A_CSV = WORK / "scSAILOR_WSL_rescore_20261216/fig_preview/Fig_S_mechanism_and_fig1a_source_data_c.csv"
LINE_NAMES_CSV = INFO_DIR / "LINE_NAMES.csv"

EXPECTED_UO_SHA256 = "48ccfb8c76a0229171cbf17ec5e66ee9239e68070f4130a19a2e8547fe5f28b1"

for _p in (
    REF_THREE_DIR,
    T9M_DIR,
    MS_DIR,
    INFO_DIR,
    DELIV / "supp-weighted-r2-20261023",
    DELIV / "fig2-extra-metrics-20261009",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import Design as InfoDesign
import fast_metrics as FM
import rescore_tahoe_nine_metrics as T9M
from scsailor.resolution import unified_offset as UO

FOLDS_TAHOE = ("F1", "F2", "F3")
MODELS_TAHOE = ("Summary-statistics", "DeepSets", "Attention", "State (official)")
SEEDS_STR = ("31002", "31003", "31004")

BASE_DET_ARMS = ["Pooled_baseline", "Plate_baseline", "Pooled+const", "Pooled+unified", "Plate+unified"]
NEW_LADDER_ARMS = [
    "Organ_unshrunk+Plate+unified",
    "Organ+Plate+unified",
    "Organ_inferred+Plate+unified",
    "Organ_soft+Plate+unified",
    "LinearRidge_Mean_DC+Plate+unified",
    "LinearRidge_Mean_DC_perdrug+Plate+unified",
    "LinearRidge_Mean+Plate+unified",
    "LinearRidge_Var+Plate+unified",
    "LinearRidge_Cells+Plate+unified",
]
DET_ARMS_A = BASE_DET_ARMS + NEW_LADDER_ARMS
MOD_SUB_ARMS = ("raw", "const", "unified")

EXPB_SUB_ARMS = ("unified", "B1_debiased", "B2_shrunk", "B2_demem", "B3_cohort_g1", "B3_cohort_gIV")
EXPB_SCORING_BASES = ("single_fit_metric_mean", "seed3_pred_ensemble", "four_model_ensemble")
EXPB_REGIME_OF = {
    "unified": "single_context_inductive",
    "B1_debiased": "single_context_inductive",
    "B2_shrunk": "single_context_inductive",
    "B2_demem": "single_context_inductive",
    "B3_cohort_g1": "multi_context_unlabeled_cohort",
    "B3_cohort_gIV": "multi_context_unlabeled_cohort",
}

TAUS_ORGAN = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, np.inf)
PENS_ORGAN_SOFT = (0.1, 1.0, 10.0, 100.0)
ALPHAS_TAHOE = np.concatenate([np.logspace(-2, 6, 17), [np.inf]])
FIN_LAMS_B2 = np.array([1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0], dtype=np.float64)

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
TAIL_B = 2000
BOOT_MAG_B = 2000
BOOT_MAG_SEED = 20261219
TIE_TOL = 1e-12
PARITY_TOL = 1e-12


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


def verify_unified_offset_sha256() -> str:
    uo_path = Path(UO.__file__).resolve()
    sha = hashlib.sha256(uo_path.read_bytes()).hexdigest()
    assert sha == EXPECTED_UO_SHA256, f"unified_offset.py SHA-256 mismatch: {sha}"
    return sha


def project_rows_onto_simplex(Y: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection of each row of `Y` onto the probability simplex Delta^{K-1}
    (Duchi et al., ICML 2008)."""
    n, k = Y.shape
    u = np.sort(Y, axis=1)[:, ::-1]
    cssv = np.cumsum(u, axis=1) - 1.0
    ind = np.arange(1, k + 1, dtype=np.float64)[None, :]
    cond = (u - cssv / ind) > 0.0
    rho = np.sum(cond, axis=1)  # 1-indexed count >= 1
    theta = cssv[np.arange(n), rho - 1] / rho.astype(np.float64)
    w = np.maximum(Y - theta[:, None], 0.0)
    assert np.all(w >= -1e-15) and float(np.max(np.abs(w.sum(axis=1) - 1.0))) <= 1e-13
    return w


def ridge_onehot_simplex_probs(
    xc_tr: np.ndarray,
    labels_tr: np.ndarray,
    xc_te: np.ndarray,
    uniq_labels: np.ndarray,
    penalty: float,
) -> np.ndarray:
    """Intercept-centered one-hot dual ridge scores projected onto the probability simplex (Amendment 1)."""
    mu_x = xc_tr.mean(axis=0)
    z_tr = xc_tr - mu_x
    z_te = xc_te - mu_x
    gram = 0.5 * ((z_tr @ z_tr.T) + (z_tr @ z_tr.T).T)
    evals, evecs = np.linalg.eigh(gram)
    inv = 1.0 / np.maximum(np.maximum(evals, 0.0) + penalty, 1e-30)
    ku = (z_te @ z_tr.T) @ evecs
    one_hot = (labels_tr[:, None] == uniq_labels[None, :]).astype(np.float64)
    y_mean = one_hot.mean(axis=0, keepdims=True)
    scores = y_mean + ku @ ((evecs.T @ (one_hot - y_mean)) * inv[:, None])
    return project_rows_onto_simplex(scores)


def snap_ties_rows(X: np.ndarray, keep: np.ndarray, tol: float = TIE_TOL) -> np.ndarray:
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


def fast_spearman_vs_y_tol(
    X: np.ndarray,
    dy: np.ndarray,
    vy: np.ndarray,
    keep: np.ndarray,
    C: np.ndarray,
    w1: np.ndarray,
    tot: np.ndarray,
    vx_notie: np.ndarray,
    tol: float = TIE_TOL,
) -> np.ndarray:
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


@njit(cache=False)
def _nanquantile_cols(mat: np.ndarray, q: float) -> np.ndarray:
    n, b = mat.shape
    out = np.full(b, np.nan, dtype=np.float64)
    buf = np.empty(n, dtype=np.float64)
    for j in range(b):
        cnt = 0
        for i in range(n):
            v = mat[i, j]
            if np.isfinite(v):
                buf[cnt] = v
                cnt += 1
        if cnt == 0:
            continue
        s = np.sort(buf[:cnt])
        pos = q * (cnt - 1)
        lo = int(np.floor(pos))
        hi = int(np.ceil(pos))
        if lo == hi:
            out[j] = s[lo]
        else:
            out[j] = s[lo] + (pos - lo) * (s[hi] - s[lo])
    return out


def entry_moments_boot(
    X: np.ndarray,
    Y: np.ndarray,
    keep: np.ndarray,
    W_boot: np.ndarray,
) -> dict[str, np.ndarray]:
    W_ek = W_boot[None, :, :] * keep[:, None, :]
    sw = np.sum(W_ek, axis=2)
    sw2 = np.sum(W_ek * W_ek, axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        denom = sw - np.where(sw > 0, sw2 / sw, 0.0)
        valid = denom > 1e-9
        x0 = np.where(keep, X[:, :, 0], 0.0)
        x1 = np.where(keep, X[:, :, 1], 0.0)
        y0 = np.where(keep, Y[:, :, 0], 0.0)
        y1 = np.where(keep, Y[:, :, 1], 0.0)
        sw_safe = np.where(sw > 0, sw, 1.0)
        mx0 = np.einsum("ebl,el->eb", W_ek, x0) / sw_safe
        mx1 = np.einsum("ebl,el->eb", W_ek, x1) / sw_safe
        my0 = np.einsum("ebl,el->eb", W_ek, y0) / sw_safe
        my1 = np.einsum("ebl,el->eb", W_ek, y1) / sw_safe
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
    return {"c_rep": c_rep, "v_meas": v_meas, "c_pred": c_pred, "v_pred1p": v_pred1p, "mse_xp": mse_xp}


def split_extreme_gaps_boot(
    X: np.ndarray,
    Y: np.ndarray,
    keep: np.ndarray,
    W_boot: np.ndarray,
    k_ext: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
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
        Wk = W_boot[:, kp]

        def dir_gap(order_sel: np.ndarray, yr: np.ndarray, xr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            Wo = Wk[:, order_sel]
            yr_o = yr[order_sel]
            xr_o = xr[order_sel]
            tot = Wo.sum(axis=1)
            ok = tot >= 2 * k_ext
            csum = np.cumsum(Wo, axis=1)
            cprev = csum - Wo
            w_bot = np.clip(np.minimum(csum, float(k_ext)) - cprev, 0.0, None)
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


def ci95_from_boot(arr_b: np.ndarray, min_finite: int = 10) -> tuple[float, float]:
    fb = arr_b[np.isfinite(arr_b)]
    if len(fb) < min_finite:
        return np.nan, np.nan
    return float(np.quantile(fb, 0.025)), float(np.quantile(fb, 0.975))


def _ctx_mean_fast(mat: np.ndarray, ui_codes: np.ndarray, weights: np.ndarray, n_ctx: int) -> np.ndarray:
    w_sum = np.bincount(ui_codes, weights=weights, minlength=n_ctx)
    wc = np.zeros((n_ctx, mat.shape[1]), dtype=np.float64)
    np.add.at(wc, ui_codes, mat * weights[:, None])
    out = np.zeros_like(wc)
    ok = w_sum > 0.0
    out[ok] = wc[ok] / w_sum[ok, None]
    return out


def _plate_drug_means(
    change_u: np.ndarray,
    plate_idx_u: np.ndarray,
    pcode_u: np.ndarray,
    wt_u: np.ndarray,
    n_p: int,
) -> tuple[np.ndarray, np.ndarray]:
    """`tu['weight']`-weighted within-(plate, drug) mean matching `menu.plate_effects` (`rp28`) + counts `n_{p,q}`."""
    n_g = change_u.shape[1]
    w_pool = np.bincount(pcode_u, weights=wt_u, minlength=n_p)
    ok_pool = w_pool > 0.0
    s_pool = np.zeros((n_p, n_g), dtype=np.float64)
    np.add.at(s_pool, pcode_u, change_u * wt_u[:, None])
    r_pool = np.zeros((n_p, n_g), dtype=np.float64)
    r_pool[ok_pool] = s_pool[ok_pool] / w_pool[ok_pool, None]

    rp = np.broadcast_to(r_pool[None, :, :], (2, n_p, n_g)).copy()
    cnt = np.zeros((2, n_p), dtype=np.float64)
    for pi in (0, 1):
        mp = plate_idx_u == pi
        pcs = pcode_u[mp]
        cnt[pi] = np.bincount(pcs, minlength=n_p).astype(np.float64)
        w_p = np.bincount(pcs, weights=wt_u[mp], minlength=n_p)
        ok = w_p > 0.0
        s_p = np.zeros((n_p, n_g), dtype=np.float64)
        np.add.at(s_p, pcs, change_u[mp] * wt_u[mp, None])
        rp[pi, ok] = s_p[ok] / w_p[ok, None]
    return rp, cnt


def _organ_plate_drug_table(
    change_u: np.ndarray,
    org_idx_u: np.ndarray,
    plate_idx_u: np.ndarray,
    pcode_u: np.ndarray,
    wt_u: np.ndarray,
    rp_base: np.ndarray,
    n_org: int,
    n_p: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `wt_u`-weighted within-(organ, plate, drug) mean and line count `n_{o,p,q}` (`rp_base` where `n == 0`)."""
    n_g = change_u.shape[1]
    r_op = np.broadcast_to(rp_base[None, :, :, :], (n_org, 2, n_p, n_g)).copy()
    n_op = np.zeros((n_org, 2, n_p), dtype=np.float64)
    for oi in range(n_org):
        for pi in (0, 1):
            m = (org_idx_u == oi) & (plate_idx_u == pi)
            if not np.any(m):
                continue
            pcs = pcode_u[m]
            c_op = np.bincount(pcs, minlength=n_p).astype(np.float64)
            w_op = np.bincount(pcs, weights=wt_u[m], minlength=n_p)
            ok = w_op > 0.0
            n_op[oi, pi] = c_op
            s_op = np.zeros((n_p, n_g), dtype=np.float64)
            np.add.at(s_op, pcs, change_u[m] * wt_u[m, None])
            r_op[oi, pi, ok] = s_op[ok] / w_op[ok, None]
    return r_op, n_op


def fit_predict_tahoe_organ_arms(
    change_tr: np.ndarray,
    b_tr_u: np.ndarray,
    u_ci_tr: np.ndarray,
    tu_pcode: np.ndarray,
    tu_wt: np.ndarray,
    lines_tr_ctx: np.ndarray,
    plates_tr_ctx: np.ndarray,
    organs_tr_ctx: np.ndarray,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    plates_te_true: np.ndarray,
    plates_te_inf: np.ndarray,
    organs_te_true: np.ndarray,
    unit_ctx_te: np.ndarray,
    code_te: np.ndarray,
    b_te_u: np.ndarray,
    kappa_f: float,
    n_p: int,
) -> tuple[dict[str, np.ndarray], dict]:
    """28-line inner-LOLO Empirical-Bayes Organ matching (`LOCKED_PROTOCOL.md §2.2`, Amendment 1):
      - `Organ_unshrunk` (`tau = 0`, known organ & plate)
      - `Organ` (`tau*`, known organ & plate)
      - `Organ_inferred` (`tau*`, 100% zero-metadata hard ridge organ & inferred plate)
      - `Organ_soft` (`(pen*, tau*)`, 100% zero-metadata Euclidean simplex-projected soft organ mixture & inferred plate).
    Selects `tau*` and `(pen*, tau*)` strictly by inner-LOLO context-offset-removed contrast MSE.
    """
    n_ctx_tr, n_g = X_tr.shape
    uniq_org = np.unique(organs_tr_ctx)
    org_to_i = {o: i for i, o in enumerate(uniq_org)}
    n_org = len(uniq_org)

    pl_tr_idx = (plates_tr_ctx == "plate14").astype(np.int64)
    org_tr_idx = np.array([org_to_i[o] for o in organs_tr_ctx], dtype=np.int64)
    u_pl_tr = pl_tr_idx[u_ci_tr]
    u_org_tr = org_tr_idx[u_ci_tr]
    u_line_tr = lines_tr_ctx[u_ci_tr]
    uniq_lines_tr = np.unique(lines_tr_ctx)

    n_taus = len(TAUS_ORGAN)
    n_pens = len(PENS_ORGAN_SOFT)
    err_known = np.zeros(n_taus, dtype=np.float64)
    err_inf = np.zeros(n_taus, dtype=np.float64)
    err_soft = np.zeros((n_pens, n_taus), dtype=np.float64)

    lolo_org_correct = 0
    lolo_org_total = 0

    for l_out in uniq_lines_tr:
        c_out = lines_tr_ctx == l_out
        c_in = ~c_out
        u_out = u_line_tr == l_out
        u_in = ~u_out

        # 27-line within-(plate, drug) and within-(organ, plate, drug) tables
        rp_in, _ = _plate_drug_means(change_tr[u_in], u_pl_tr[u_in], tu_pcode[u_in], tu_wt[u_in], n_p)
        rop_in, nop_in = _organ_plate_drug_table(
            change_tr[u_in], u_org_tr[u_in], u_pl_tr[u_in], tu_pcode[u_in], tu_wt[u_in], rp_in, n_org, n_p
        )

        # Left-out validation target (context-centered true treated change T_va - C_va, or T_va - b_va?
        # Wait: in outer scoring, predictions are `Q_raw = b_va + kappa_f * r_EB` scored after removing context offset vs T_va!
        # Notice `T_va - Q_raw = (T_va - b_va) - kappa_f * r_EB`, and after context-offset removal on context `c`:
        # `err_contrast(c, q) = ((Q_raw - T_va) - ctx_mean(Q_raw - T_va; c))`! Because `b_va(c)` and `C_va(c)` are purely
        # context-level vectors on Tahoe (identical across all drugs `q` in context `c`!), `Q_raw - T_va` after context
        # centering is IDENTICAL to `kappa_f * r_EB - (change_va - ctx_mean(change_va; c))` to `1e-16`!)
        w_va = tu_wt[u_out]
        ci_va_all = u_ci_tr[u_out]
        pc_va = tu_pcode[u_out]
        y_va_cc = change_tr[u_out] - _ctx_mean_fast(change_tr[u_out], ci_va_all, w_va, n_ctx_tr)[ci_va_all]

        # Inferred plate & plate-centered untreated expression strictly on 27 lines
        pl_hat_va = UO.infer_stratum_ridge(X_tr[c_in], plates_tr_ctx[c_in], X_tr[c_out], penalty=1.0)
        pl_hat_va_idx = (pl_hat_va == "plate14").astype(np.int64)
        mu_pl_in = {p_s: X_tr[c_in & (plates_tr_ctx == p_s)].mean(axis=0) for p_s in ("plate6", "plate14")}
        Xin_pc = X_tr[c_in] - np.stack([mu_pl_in[p_s] for p_s in plates_tr_ctx[c_in]], axis=0)
        Xva_pc = X_tr[c_out] - np.stack([mu_pl_in[p_s] for p_s in pl_hat_va], axis=0)

        org_hat_va = UO.infer_stratum_ridge(Xin_pc, organs_tr_ctx[c_in], Xva_pc, penalty=10.0)
        lolo_org_correct += int(np.sum(org_hat_va == organs_tr_ctx[c_out]))
        lolo_org_total += int(c_out.sum())

        # Map validation units to local 0..len(c_out)-1 index
        out_c_indices = np.flatnonzero(c_out)
        loc_map = {int(ci_g): loc_i for loc_i, ci_g in enumerate(out_c_indices)}
        loc_u = np.array([loc_map[int(ci_g)] for ci_g in ci_va_all], dtype=np.int64)

        org_true_va_u = u_org_tr[u_out]
        pl_true_va_u = u_pl_tr[u_out]
        org_inf_va_u = np.array([org_to_i[str(o)] for o in org_hat_va], dtype=np.int64)[loc_u]
        pl_inf_va_u = pl_hat_va_idx[loc_u]

        # Precompute simplex weights across PENS_ORGAN_SOFT on the 27-line split's active organs
        uniq_org_in = np.unique(organs_tr_ctx[c_in])
        in_org_indices = np.array([org_to_i[str(o)] for o in uniq_org_in], dtype=np.int64)
        pi_soft_by_pen = []
        for pen in PENS_ORGAN_SOFT:
            probs_sub = ridge_onehot_simplex_probs(Xin_pc, organs_tr_ctx[c_in], Xva_pc, uniq_org_in, penalty=pen)
            probs_full = np.zeros((len(out_c_indices), n_org), dtype=np.float64)
            probs_full[:, in_org_indices] = probs_sub
            pi_soft_by_pen.append(probs_full[loc_u])  # (n_u_out, n_org)

        for ti, tau in enumerate(TAUS_ORGAN):
            if np.isinf(tau):
                r_eb = np.broadcast_to(rp_in[None, :, :, :], (n_org, 2, n_p, n_g))
            elif tau == 0.0:
                r_eb = rop_in
            else:
                shrink = (nop_in / (nop_in + tau))[:, :, :, None]
                r_eb = rp_in[None, :, :, :] + shrink * (rop_in - rp_in[None, :, :, :])

            # Known organ (if held-out organ unseen in 28-line training, n_op == 0 -> rp_in fallback!)
            pr_k = kappa_f * r_eb[org_true_va_u, pl_true_va_u, pc_va]
            pr_k_cc = pr_k - _ctx_mean_fast(pr_k, ci_va_all, w_va, n_ctx_tr)[ci_va_all]
            dk = pr_k_cc - y_va_cc
            err_known[ti] += float(np.sum(w_va * np.mean(dk * dk, axis=1)))

            # Hard ridge-inferred organ + inferred plate
            pr_i = kappa_f * r_eb[org_inf_va_u, pl_inf_va_u, pc_va]
            pr_i_cc = pr_i - _ctx_mean_fast(pr_i, ci_va_all, w_va, n_ctx_tr)[ci_va_all]
            di = pr_i_cc - y_va_cc
            err_inf[ti] += float(np.sum(w_va * np.mean(di * di, axis=1)))

            # Soft simplex-projected organ mixture: gather r_eb[:, pl_inf_va_u, pc_va, :] -> (n_org, n_u_out, n_g)
            r_eb_all_o = r_eb[:, pl_inf_va_u, pc_va, :]  # (n_org, n_u_out, n_g)
            for pi_p, pi_u in enumerate(pi_soft_by_pen):
                pr_s = kappa_f * np.sum(pi_u.T[:, :, None] * r_eb_all_o, axis=0)
                pr_s_cc = pr_s - _ctx_mean_fast(pr_s, ci_va_all, w_va, n_ctx_tr)[ci_va_all]
                ds = pr_s_cc - y_va_cc
                err_soft[pi_p, ti] += float(np.sum(w_va * np.mean(ds * ds, axis=1)))

    tau_known = float(TAUS_ORGAN[int(np.argmin(err_known))])
    tau_inf = float(TAUS_ORGAN[int(np.argmin(err_inf))])
    best_pi_s, best_ti_s = divmod(int(np.argmin(err_soft)), n_taus)
    pen_soft = float(PENS_ORGAN_SOFT[best_pi_s])
    tau_soft = float(TAUS_ORGAN[best_ti_s])

    # Full 28-line training fit -> predict held-out units
    rp_full, _ = _plate_drug_means(change_tr, u_pl_tr, tu_pcode, tu_wt, n_p)
    rop_full, nop_full = _organ_plate_drug_table(change_tr, u_org_tr, u_pl_tr, tu_pcode, tu_wt, rp_full, n_org, n_p)

    def _eval_eb_table(tau_v: float) -> np.ndarray:
        if np.isinf(tau_v):
            return np.broadcast_to(rp_full[None, :, :, :], (n_org, 2, n_p, n_g)).copy()
        if tau_v == 0.0:
            return rop_full.copy()
        sh = (nop_full / (nop_full + tau_v))[:, :, :, None]
        return rp_full[None, :, :, :] + sh * (rop_full - rp_full[None, :, :, :])

    mu_pl_f = {p_s: X_tr[plates_tr_ctx == p_s].mean(axis=0) for p_s in ("plate6", "plate14")}
    Xtr_pc_f = X_tr - np.stack([mu_pl_f[p_s] for p_s in plates_tr_ctx], axis=0)
    Xte_pc_inf = X_te - np.stack([mu_pl_f[p_s] for p_s in plates_te_inf], axis=0)

    org_hat_te = UO.infer_stratum_ridge(Xtr_pc_f, organs_tr_ctx, Xte_pc_inf, penalty=10.0)
    te_org_correct = int(np.sum(org_hat_te == organs_te_true))
    pi_soft_te = ridge_onehot_simplex_probs(Xtr_pc_f, organs_tr_ctx, Xte_pc_inf, uniq_org, penalty=pen_soft)

    pl_te_true_u = (plates_te_true[unit_ctx_te] == "plate14").astype(np.int64)
    pl_te_inf_u = (plates_te_inf[unit_ctx_te] == "plate14").astype(np.int64)

    # Known organ lookup (unseen organs on held-out lines have n == 0 -> exact rp_full fallback!)
    r_unsh = _eval_eb_table(0.0)
    r_kn = _eval_eb_table(tau_known)
    Q_unshrunk_raw = np.empty_like(b_te_u)
    Q_known_raw = np.empty_like(b_te_u)
    n_unseen_org_units = 0
    for u_idx in range(len(unit_ctx_te)):
        o_str = str(organs_te_true[unit_ctx_te[u_idx]])
        p_i = int(pl_te_true_u[u_idx])
        q_i = int(code_te[u_idx])
        if o_str in org_to_i:
            oi = org_to_i[o_str]
            Q_unshrunk_raw[u_idx] = b_te_u[u_idx] + kappa_f * r_unsh[oi, p_i, q_i]
            Q_known_raw[u_idx] = b_te_u[u_idx] + kappa_f * r_kn[oi, p_i, q_i]
        else:
            n_unseen_org_units += 1
            Q_unshrunk_raw[u_idx] = b_te_u[u_idx] + kappa_f * rp_full[p_i, q_i]
            Q_known_raw[u_idx] = b_te_u[u_idx] + kappa_f * rp_full[p_i, q_i]

    r_inf_tbl = _eval_eb_table(tau_inf)
    org_hat_te_u = np.array([org_to_i[str(o)] for o in org_hat_te], dtype=np.int64)[unit_ctx_te]
    Q_inf_raw = b_te_u + kappa_f * r_inf_tbl[org_hat_te_u, pl_te_inf_u, code_te]

    r_soft_tbl = _eval_eb_table(tau_soft)
    r_soft_all_o = r_soft_tbl[:, pl_te_inf_u, code_te, :]  # (n_org, n_u_te, n_g)
    Q_soft_raw = b_te_u + kappa_f * np.sum(pi_soft_te[unit_ctx_te].T[:, :, None] * r_soft_all_o, axis=0)

    raw_arms = {
        "Organ_unshrunk+Plate+unified": Q_unshrunk_raw,
        "Organ+Plate+unified": Q_known_raw,
        "Organ_inferred+Plate+unified": Q_inf_raw,
        "Organ_soft+Plate+unified": Q_soft_raw,
    }
    meta = {
        "n_train_organs": n_org,
        "lolo_organ_acc_num": lolo_org_correct,
        "lolo_organ_acc_den": lolo_org_total,
        "lolo_organ_acc": lolo_org_correct / lolo_org_total,
        "heldout_organ_acc_num": te_org_correct,
        "heldout_organ_acc_den": len(organs_te_true),
        "heldout_organ_acc": te_org_correct / len(organs_te_true),
        "n_unseen_organ_heldout_units": n_unseen_org_units,
        "tau_organ_known": tau_known,
        "tau_organ_inferred": tau_inf,
        "pen_organ_soft": pen_soft,
        "tau_organ_soft": tau_soft,
    }
    return raw_arms, meta


def fit_predict_tahoe_lolo_ridge_dc(
    change_tr: np.ndarray,
    tu_obj: dict,
    u_ci_tr: np.ndarray,
    lines_tr_ctx: np.ndarray,
    plates_tr_ctx: np.ndarray,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    plates_te_inf: np.ndarray,
    unit_ctx_te: np.ndarray,
    code_te: np.ndarray,
    n_p: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """100% zero-metadata 28-line inner-LOLO double-centered `unstd` linear kernel-ridge predictor
    (`LinearRidge_Mean_DC+Plate+unified` and per-drug `LinearRidge_Mean_DC_perdrug+Plate+unified`,
    `LOCKED_PROTOCOL.md §2.2`, Amendment 2)."""
    n_ctx_tr, n_g = X_tr.shape
    tu_pc = tu_obj["p_code"].astype(np.int64)
    tu_wt = tu_obj["weight"].astype(np.float64)
    tu_ctx = np.array([str(c) for c in tu_obj["context"]])
    u_pl_tr = (plates_tr_ctx == "plate14").astype(np.int64)[u_ci_tr]
    u_line_tr = lines_tr_ctx[u_ci_tr]
    uniq_lines_tr = np.unique(lines_tr_ctx)
    n_alphas = len(ALPHAS_TAHOE)

    err_global = np.zeros(n_alphas, dtype=np.float64)
    err_perdrug = np.zeros((n_p, n_alphas), dtype=np.float64)
    null_err = 0.0

    for l_out in uniq_lines_tr:
        c_out = lines_tr_ctx == l_out
        c_in = ~c_out
        u_out = u_line_tr == l_out
        u_in = ~u_out
        idx_in = np.flatnonzero(u_in)
        idx_out = np.flatnonzero(u_out)

        # 27-line within-plate WLS double-centered interaction targets I_in
        D_in = InfoDesign(
            {
                "truth": change_tr[u_in, :1],
                "weight": tu_wt[u_in],
                "context": tu_ctx[u_in],
                "p_code": tu_pc[u_in],
            }
        )
        I_in = D_in.interaction_of(change_tr[u_in])

        # 27-line rp_in and left-out line validation contrast target I_va
        rp_in, _ = _plate_drug_means(change_tr[u_in], u_pl_tr[u_in], tu_pc[u_in], tu_wt[u_in], n_p)
        w_va = tu_wt[u_out]
        ci_va = u_ci_tr[u_out]
        pc_va = tu_pc[u_out]
        pl_va = u_pl_tr[u_out]
        res_va_0 = change_tr[u_out] - rp_in[pl_va, pc_va]
        I_va = res_va_0 - _ctx_mean_fast(res_va_0, ci_va, w_va, n_ctx_tr)[ci_va]
        null_err += float(np.sum(w_va * np.mean(I_va * I_va, axis=1)))

        # Strictly 27-line plate-centered untreated features + inferred plate on left-out line
        pl_hat_va = UO.infer_stratum_ridge(X_tr[c_in], plates_tr_ctx[c_in], X_tr[c_out], penalty=1.0)
        mu_pl = {p_s: X_tr[c_in & (plates_tr_ctx == p_s)].mean(axis=0) for p_s in ("plate6", "plate14")}
        Xc = X_tr.copy()
        Xc[c_in] = X_tr[c_in] - np.stack([mu_pl[p_s] for p_s in plates_tr_ctx[c_in]], axis=0)
        Xc[c_out] = X_tr[c_out] - np.stack([mu_pl[p_s] for p_s in pl_hat_va], axis=0)
        sc_in = float(np.mean(np.sum(Xc[c_in] ** 2, axis=1)))
        K_all = (Xc @ Xc.T) / sc_in

        pred_va = np.zeros((n_alphas, len(idx_out), n_g), dtype=np.float64)
        pc_in = tu_pc[u_in]
        for q in np.unique(pc_va):
            m_iq = np.flatnonzero(pc_in == q)
            m_oq = np.flatnonzero(pc_va == q)
            if len(m_iq) < 2:
                continue
            ci_iq = u_ci_tr[idx_in[m_iq]]
            ci_oq = u_ci_tr[idx_out[m_oq]]
            Kin = 0.5 * (K_all[np.ix_(ci_iq, ci_iq)] + K_all[np.ix_(ci_iq, ci_iq)].T)
            ev, eU = np.linalg.eigh(Kin)
            ev = np.maximum(ev, 0.0)
            KU = K_all[np.ix_(ci_oq, ci_iq)] @ eU
            UY = eU.T @ I_in[m_iq]
            y_oq = I_va[m_oq]
            w_oq = w_va[m_oq]
            for ai, a_val in enumerate(ALPHAS_TAHOE):
                if np.isinf(a_val):
                    err_perdrug[int(q), ai] += float(np.sum(w_oq * np.mean(y_oq * y_oq, axis=1)))
                else:
                    pr = (KU / (ev + a_val)[None, :]) @ UY
                    pred_va[ai, m_oq] = pr
                    dq = pr - y_oq
                    err_perdrug[int(q), ai] += float(np.sum(w_oq * np.mean(dq * dq, axis=1)))

        for ai, a_val in enumerate(ALPHAS_TAHOE):
            if np.isinf(a_val):
                err_global[ai] += float(np.sum(w_va * np.mean(I_va * I_va, axis=1)))
            else:
                pv = pred_va[ai]
                pv_cc = pv - _ctx_mean_fast(pv, ci_va, w_va, n_ctx_tr)[ci_va]
                dg = pv_cc - I_va
                err_global[ai] += float(np.sum(w_va * np.mean(dg * dg, axis=1)))

    best_ai_gl = int(np.argmin(err_global))
    alpha_global = float(ALPHAS_TAHOE[best_ai_gl])
    lolo_r2_global = 1.0 - float(err_global[best_ai_gl]) / max(null_err, 1e-30)
    alphas_pd = {q: float(ALPHAS_TAHOE[int(np.argmin(err_perdrug[q]))]) for q in range(n_p)}

    # Full 28-line fit -> predict held-out units using inferred held-out plates
    D_full = InfoDesign({"truth": change_tr[:, :1], "weight": tu_wt, "context": tu_ctx, "p_code": tu_pc})
    I_full = D_full.interaction_of(change_tr)
    mu_pl_f = {p_s: X_tr[plates_tr_ctx == p_s].mean(axis=0) for p_s in ("plate6", "plate14")}
    Xtr_pc = X_tr - np.stack([mu_pl_f[p_s] for p_s in plates_tr_ctx], axis=0)
    Xte_pc = X_te - np.stack([mu_pl_f[p_s] for p_s in plates_te_inf], axis=0)
    sc_f = float(np.mean(np.sum(Xtr_pc * Xtr_pc, axis=1)))
    K_tr = (Xtr_pc @ Xtr_pc.T) / sc_f
    K_te = (Xte_pc @ Xtr_pc.T) / sc_f

    delta_gl = np.zeros((len(unit_ctx_te), n_g), dtype=np.float64)
    delta_pd = np.zeros((len(unit_ctx_te), n_g), dtype=np.float64)
    for q in np.unique(code_te):
        m_tr_q = np.flatnonzero(tu_pc == q)
        m_te_q = np.flatnonzero(code_te == q)
        if len(m_tr_q) < 2:
            continue
        ci_tr_q = u_ci_tr[m_tr_q]
        ci_te_q = unit_ctx_te[m_te_q]
        Kin = 0.5 * (K_tr[np.ix_(ci_tr_q, ci_tr_q)] + K_tr[np.ix_(ci_tr_q, ci_tr_q)].T)
        ev, eU = np.linalg.eigh(Kin)
        ev = np.maximum(ev, 0.0)
        KU = K_te[np.ix_(ci_te_q, ci_tr_q)] @ eU
        UY = eU.T @ I_full[m_tr_q]
        if np.isfinite(alpha_global):
            delta_gl[m_te_q] = (KU / (ev + alpha_global)[None, :]) @ UY
        aq = alphas_pd[int(q)]
        if np.isfinite(aq):
            delta_pd[m_te_q] = (KU / (ev + aq)[None, :]) @ UY

    fin_pd = [v for q, v in alphas_pd.items() if q in set(code_te.tolist()) and np.isfinite(v)]
    meta = {
        "alpha_ridge_dc": alpha_global,
        "lolo_r2_ridge_dc": lolo_r2_global,
        "n_finite_perdrug": len(fin_pd),
        "alpha_ridge_dc_perdrug_median": float(np.median(fin_pd)) if fin_pd else np.inf,
    }
    return delta_gl, delta_pd, meta


def fit_oof_ridge_instrument_fast(
    X_tr: np.ndarray,
    strata_tr: np.ndarray,
    groups_tr: np.ndarray,
    Y_raw: np.ndarray,
    u_ci: np.ndarray,
    u_pc: np.ndarray,
    ctx_pipe: np.ndarray,
    mc_seed: int,
) -> dict:
    """Fast `O(G_tr * N_p)` exact SVD-projector implementation of the inner-recentered equal-unit-weight
    OOF ridge instrument (`LOCKED_PROTOCOL.md §2.3`, Amendment 4). Algebraically `1e-15` identical to
    dense matrix projection while avoiding `(N_in, 2000)` memory allocations inside the 93-drug trace."""
    N, G = Y_raw.shape
    D_tr = InfoDesign({"truth": Y_raw[:, :1], "weight": np.ones(N, dtype=np.float64), "context": ctx_pipe, "p_code": u_pc})
    Zd = D_tr.models["within"][0].toarray()
    Gi = D_tr.models["within"][1]
    U_sv, S_sv, _ = np.linalg.svd(Zd, full_matrices=False)
    U_tr = U_sv[:, S_sv > 1e-10]
    I_tr = Y_raw - U_tr @ (U_tr.T @ Y_raw)
    assert float(np.max(np.abs(I_tr - D_tr.interaction_of(Y_raw)))) <= 1e-13
    tot_ss = float(np.sum(I_tr * I_tr))

    uniq_g = np.unique(groups_tr)
    uniq_p = np.unique(u_pc)
    p_to_pi = {int(pc): pi for pi, pc in enumerate(uniq_p)}
    n_up = len(uniq_p)
    n_lam = len(FIN_LAMS_B2)

    fold_ops = []
    oof_gl_raw = np.zeros((n_lam, N, G), dtype=np.float64)
    oof_gw_raw = np.zeros((n_lam, N, G), dtype=np.float64)

    for g in uniq_g:
        c_out = groups_tr == g
        c_in = ~c_out
        u_out = c_out[u_ci]
        u_in = ~u_out
        idx_in = np.flatnonzero(u_in)
        idx_out = np.flatnonzero(u_out)
        D_in = InfoDesign(
            {
                "truth": Y_raw[u_in, :1],
                "weight": np.ones(len(idx_in), dtype=np.float64),
                "context": ctx_pipe[u_in],
                "p_code": u_pc[u_in],
            }
        )
        Zd_in = D_in.models["within"][0].toarray()
        Ui, Si, _ = np.linalg.svd(Zd_in, full_matrices=False)
        U_g = Ui[:, Si > 1e-10]
        I_in = Y_raw[u_in] - U_g @ (U_g.T @ Y_raw[u_in])

        Xc = X_tr.copy()
        for st in np.unique(strata_tr[c_in]):
            Xc[strata_tr == st] -= X_tr[c_in & (strata_tr == st)].mean(axis=0)
        sc_in = float(np.mean(np.sum(Xc[c_in] ** 2, axis=1)))
        K_all = (Xc @ Xc.T) / sc_in
        sd_in = Xc[c_in].std(axis=0)
        ok_j = sd_in > 1e-12
        Z_std = np.where(ok_j[None, :], Xc / np.where(ok_j, sd_in, 1.0)[None, :], 0.0)

        p_ops = []
        in_pos_by_pc = {}
        pc_in = u_pc[u_in]
        pc_out = u_pc[u_out]
        for pc in np.unique(pc_out):
            m_in_p = np.flatnonzero(pc_in == pc)
            m_out_p = np.flatnonzero(pc_out == pc)
            if len(m_in_p) < 2:
                continue
            in_pos_by_pc[int(pc)] = m_in_p
            ci_in = u_ci[idx_in[m_in_p]]
            ci_out = u_ci[idx_out[m_out_p]]
            Kin = 0.5 * (K_all[np.ix_(ci_in, ci_in)] + K_all[np.ix_(ci_in, ci_in)].T)
            ev, eU = np.linalg.eigh(Kin)
            ev = np.maximum(ev, 0.0)
            KU = K_all[np.ix_(ci_out, ci_in)] @ eU
            UY = eU.T @ I_in[m_in_p]

            zin = Z_std[ci_in]
            zout = Z_std[ci_out]
            sxx = np.sum(zin * zin, axis=0)
            sxy = np.sum(zin * I_in[m_in_p], axis=0)
            A_gp = U_g[m_in_p].T @ zin  # (r_g, G)
            rows_out = idx_out[m_out_p]
            B_tr_gp = U_tr[rows_out].T @ zout  # (r_tr, G)
            for li, lam in enumerate(FIN_LAMS_B2):
                oof_gl_raw[li, rows_out] = (KU / (ev + lam)[None, :]) @ UY
                oof_gw_raw[li, rows_out] = zout * np.where(ok_j, sxy / (sxx + lam), 0.0)[None, :]
            p_ops.append((int(pc), m_in_p, rows_out, KU, ev, eU, zin, zout, sxx, ok_j, A_gp, B_tr_gp))
        fold_ops.append((u_in, idx_in, U_g, in_pos_by_pc, p_ops))

    def apply_gl_raw(M: np.ndarray, lam: float) -> np.ndarray:
        out = np.zeros_like(M)
        for u_in, _, U_g, _, p_ops in fold_ops:
            Min = M[u_in] - U_g @ (U_g.T @ M[u_in])
            for _, m_in_p, rows_out, KU, ev, eU, *_ in p_ops:
                out[rows_out] = (KU / (ev + lam)[None, :]) @ (eU.T @ Min[m_in_p])
        return out

    def apply_gw_raw(M: np.ndarray, lam: float) -> np.ndarray:
        out = np.zeros_like(M)
        for u_in, _, U_g, _, p_ops in fold_ops:
            Min = M[u_in] - U_g @ (U_g.T @ M[u_in])
            for _, m_in_p, rows_out, _, _, _, zin, zout, sxx, ok_j, _, _ in p_ops:
                sxy_m = np.sum(zin * Min[m_in_p], axis=0)
                out[rows_out] = zout * np.where(ok_j, sxy_m / (sxx + lam), 0.0)[None, :]
        return out

    oof_gl = np.stack([oof_gl_raw[li] - U_tr @ (U_tr.T @ oof_gl_raw[li]) for li in range(n_lam)])
    oof_gw = np.stack([oof_gw_raw[li] - U_tr @ (U_tr.T @ oof_gw_raw[li]) for li in range(n_lam)])
    r2_gl = [1.0 - float(np.sum((I_tr - oof_gl[li]) ** 2)) / tot_ss for li in range(n_lam)]
    r2_gw = [1.0 - float(np.sum((I_tr - oof_gw[li]) ** 2)) / tot_ss for li in range(n_lam)]
    b_gl = int(np.argmax(r2_gl))
    b_gw = int(np.argmax(r2_gw))
    lam_gl_star = float(FIN_LAMS_B2[b_gl]) if r2_gl[b_gl] > 0.0 else np.inf
    lam_gw_star = float(FIN_LAMS_B2[b_gw]) if r2_gw[b_gw] > 0.0 else np.inf

    # Memorized-noise trace orthogonality check (`|Tr(P_int @ H_raw)| <= 1e-12`)
    hz_gl = apply_gl_raw(Zd, FIN_LAMS_B2[b_gl])
    tr_gl_abs = abs(-float(np.trace(Gi @ ((Zd.T * D_tr.w[None, :]) @ hz_gl))))
    assert np.max(np.abs(hz_gl)) <= 1e-11 and tr_gl_abs <= 1e-12
    pad_z = np.zeros((N, G), dtype=np.float64)
    pad_z[:, : Zd.shape[1]] = Zd
    tr_gw_abs = float(np.max(np.abs(apply_gw_raw(pad_z, FIN_LAMS_B2[b_gw])[:, : Zd.shape[1]])))
    assert tr_gw_abs <= 1e-11
    mem_trace_abs = max(tr_gl_abs, tr_gw_abs)

    # Full-training generative covariance for exact operator-trace `kappa_gl` & `O(28 * 93)` exact `kappa_gw`
    Xc_f = X_tr.copy()
    for st in np.unique(strata_tr):
        Xc_f[strata_tr == st] -= X_tr[strata_tr == st].mean(axis=0)
    sc_f = float(np.mean(np.sum(Xc_f * Xc_f, axis=1)))
    Kf = 0.5 * ((Xc_f @ Xc_f.T) / sc_f + ((Xc_f @ Xc_f.T) / sc_f).T)
    evf, eUf = np.linalg.eigh(Kf)
    kv = evf > 1e-14
    Vf = eUf[:, kv] * np.sqrt(evf[kv])[None, :]
    r_rk = Vf.shape[1]
    B_all = np.zeros((N, n_up * r_rk), dtype=np.float64)
    for pi, pc in enumerate(uniq_p):
        mu = u_pc == pc
        B_all[mu, pi * r_rk : (pi + 1) * r_rk] = Vf[u_ci[mu]]
    IB_gl = B_all - U_tr @ (U_tr.T @ B_all)
    PB_gl_raw = apply_gl_raw(B_all, FIN_LAMS_B2[b_gl])
    kap_gl = float(np.sum(IB_gl * PB_gl_raw) / np.sum(IB_gl * IB_gl))

    # Fast O(28 * 93) exact 4-term factorization of `kap_gw` (`1e-15` identical to 93-drug loop!)
    sd_f = Xc_f.std(axis=0)
    ok_f = sd_f > 1e-12
    Zf = np.where(ok_f[None, :], Xc_f / np.where(ok_f, sd_f, 1.0)[None, :], 0.0)
    lam_gw = FIN_LAMS_B2[b_gw]
    r_tr_dim = U_tr.shape[1]
    C_tr_all = np.zeros((n_up, r_tr_dim, G), dtype=np.float64)
    den_gw = 0.0
    for pi, pc in enumerate(uniq_p):
        rows_p = np.flatnonzero(u_pc == pc)
        Vp = Zf[u_ci[rows_p]]
        UtVp = U_tr[rows_p].T @ Vp
        C_tr_all[pi] = UtVp
        den_gw += float(np.sum(Vp * Vp) - np.sum(UtVp * UtVp))
    C_tr_gpr = np.ascontiguousarray(C_tr_all.transpose(2, 0, 1))  # (G, n_up, r_tr)

    num_gw = 0.0
    G_CHUNK = 500
    for u_in, idx_in, U_g, in_pos_by_pc, p_ops in fold_ops:
        r_g_dim = U_g.shape[1]
        C_g_all = np.zeros((n_up, r_g_dim, G), dtype=np.float64)
        for pc_int, m_p in in_pos_by_pc.items():
            pi = p_to_pi[pc_int]
            C_g_all[pi] = U_g[m_p].T @ Zf[u_ci[idx_in[m_p]]]

        B_sc_list = []
        A_list = []
        for pc_op, m_in_p, rows_out, _, _, _, zin, zout, sxx, ok_j, A_gp, B_tr_gp in p_ops:
            pi_q = p_to_pi[pc_op]
            sc_q = np.where(ok_j, 1.0 / (sxx + lam_gw), 0.0)
            Vp_in_q = Zf[u_ci[idx_in[m_in_p]]]
            Vp_out_q = Zf[u_ci[rows_out]]
            d_in_q = np.sum(zin * Vp_in_q, axis=0)
            v_zout_q = np.sum(Vp_out_q * zout, axis=0)
            a_cg_q = np.sum(A_gp * C_g_all[pi_q], axis=0)
            b_ctr_q = np.sum(B_tr_gp * C_tr_all[pi_q], axis=0)
            # Terms 1, 2, 3 (`q == pc`)
            num_gw += float(
                np.sum(v_zout_q * sc_q * d_in_q)
                - np.sum(v_zout_q * sc_q * a_cg_q)
                - np.sum(b_ctr_q * sc_q * d_in_q)
            )
            B_sc_list.append(B_tr_gp * sc_q[None, :])
            A_list.append(A_gp)

        if B_sc_list:
            B_sc_grq = np.ascontiguousarray(np.stack(B_sc_list, axis=0).transpose(2, 1, 0))  # (G, r_tr, n_q)
            A_gkq = np.ascontiguousarray(np.stack(A_list, axis=0).transpose(2, 1, 0))        # (G, r_g, n_q)
            C_g_gpk = np.ascontiguousarray(C_g_all.transpose(2, 0, 1))                       # (G, n_up, r_g)
            # Term 4 (`+ sum_{q, pc}`) cyclic trace contraction via `(93 x 93)` batched BLAS matmul
            for j0 in range(0, G, G_CHUNK):
                j1 = min(j0 + G_CHUNK, G)
                P_chk = C_tr_gpr[j0:j1] @ B_sc_grq[j0:j1]
                Q_chk = C_g_gpk[j0:j1] @ A_gkq[j0:j1]
                num_gw += float(np.sum(P_chk * Q_chk))

    kap_gw = num_gw / den_gw
    assert 0.0 < kap_gl <= 1.0 + 1e-9 and 0.0 < kap_gw <= 1.0 + 1e-9

    # Runtime 30-trial Gaussian Monte-Carlo verification (`rel_err <= 1e-2`)
    max_r2 = max(r2_gl[b_gl], r2_gw[b_gw])
    if max_r2 <= 0.0:
        best_inst = "null_inf"
        best_lam = np.inf
        best_r2 = 0.0
        best_kap = 1.0
        P_star = np.zeros_like(I_tr)
        mc_rel_diff = 0.0
    elif r2_gw[b_gw] >= r2_gl[b_gl]:
        best_inst = "gw"
        best_lam = float(FIN_LAMS_B2[b_gw])
        best_r2 = float(r2_gw[b_gw])
        best_kap = kap_gw
        P_star = oof_gw[b_gw]
        rng_mc = np.random.default_rng(mc_seed)
        mc_num, mc_den = 0.0, 0.0
        for _ in range(30):
            S_mc = np.zeros((N, G), dtype=np.float64)
            for pc in uniq_p:
                mu = u_pc == pc
                S_mc[mu] = Zf[u_ci[mu]] * rng_mc.standard_normal(G)[None, :]
            IS_m = S_mc - U_tr @ (U_tr.T @ S_mc)
            PS_m_raw = apply_gw_raw(S_mc, best_lam)
            mc_num += float(np.sum(IS_m * PS_m_raw))
            mc_den += float(np.sum(IS_m * IS_m))
        kap_mc = mc_num / mc_den
        mc_rel_diff = abs(best_kap - kap_mc) / best_kap
        assert mc_rel_diff <= 1e-2, f"Tahoe MC kappa verification failed for gw: {best_kap} vs {kap_mc}"
    else:
        best_inst = "gl"
        best_lam = float(FIN_LAMS_B2[b_gl])
        best_r2 = float(r2_gl[b_gl])
        best_kap = kap_gl
        P_star = oof_gl[b_gl]
        rng_mc = np.random.default_rng(mc_seed)
        mc_num, mc_den = 0.0, 0.0
        for _ in range(30):
            S_mc = np.zeros((N, 400), dtype=np.float64)
            for pc in uniq_p:
                mu = u_pc == pc
                S_mc[mu] = Vf[u_ci[mu]] @ rng_mc.standard_normal((r_rk, 400))
            IS_m = S_mc - U_tr @ (U_tr.T @ S_mc)
            PS_m_raw = apply_gl_raw(S_mc, best_lam)
            mc_num += float(np.sum(IS_m * PS_m_raw))
            mc_den += float(np.sum(IS_m * IS_m))
        kap_mc = mc_num / mc_den
        mc_rel_diff = abs(best_kap - kap_mc) / best_kap
        assert mc_rel_diff <= 1e-2, f"Tahoe MC kappa verification failed for gl: {best_kap} vs {kap_mc}"

    E_unr = I_tr - P_star
    e_unr = float(np.mean(E_unr * E_unr))
    return {
        "U_tr": U_tr,
        "I_tr": I_tr,
        "P_star": P_star,
        "E_unr": E_unr,
        "e_unr": e_unr,
        "best_inst": best_inst,
        "best_lambda": best_lam,
        "best_oof_r2": best_r2,
        "best_kappa_oof": best_kap,
        "best_lambda_gw": lam_gw_star,
        "oof_r2_gw": float(r2_gw[b_gw]),
        "kappa_gw_oof": kap_gw,
        "best_lambda_gl": lam_gl_star,
        "oof_r2_gl": float(r2_gl[b_gl]),
        "kappa_gl_oof": kap_gl,
        "kappa_mc_rel_diff": mc_rel_diff,
        "memorized_noise_trace_abs": mem_trace_abs,
    }


def compute_fit_gammas(delta_tr: np.ndarray, inst_obj: dict) -> tuple[float, float, float, float, float]:
    v_tr = float(np.mean(delta_tr * delta_tr))
    if np.isinf(inst_obj["best_lambda"]) or inst_obj["best_oof_r2"] <= 0.0 or v_tr <= 1e-15:
        return 0.0, 0.0, v_tr, v_tr, 0.0
    c_out = float(np.mean(delta_tr * inst_obj["P_star"])) / float(inst_obj["best_kappa_oof"])
    c_unr = float(np.mean(delta_tr * inst_obj["E_unr"]))
    v_demem = v_tr - (c_unr * c_unr) / max(float(inst_obj["e_unr"]), 1e-12)
    if c_out <= 0.0:
        return 0.0, 0.0, v_tr, v_demem, c_out
    gamma_iv = float(np.clip(c_out / v_tr, 0.0, 1.0))
    gamma_demem = 1.0 if v_demem <= c_out else float(np.clip(c_out / v_demem, 0.0, 1.0))
    return gamma_iv, gamma_demem, v_tr, v_demem, c_out


def make_telescoping_4step_tahoe(
    domain: str,
    metric: str,
    direction: str,
    stratum: str,
    weighting: str,
    basis: str,
    organ_rung: str,
    ridge_rung: str,
    nn_arm: str,
    p_po: float,
    b_po: np.ndarray,
    p_pl: float,
    b_pl: np.ndarray,
    p_or: float,
    b_or: np.ndarray,
    p_lr: float,
    b_lr: np.ndarray,
    p_nn: float,
    b_nn: np.ndarray,
) -> dict:
    """Exact 4-step additive telescoping decomposition:
    Delta_total (NN - Pooled+unified) = Delta_plate + Delta_organ_given_plate + Delta_ridge_given_organ + Delta_NN_given_ridge."""
    d_tot, d_tot_b = float(p_nn - p_po), b_nn - b_po
    d_pl, d_pl_b = float(p_pl - p_po), b_pl - b_po
    d_or, d_or_b = float(p_or - p_pl), b_or - b_pl
    d_lr, d_lr_b = float(p_lr - p_or), b_lr - b_or
    d_nn, d_nn_b = float(p_nn - p_lr), b_nn - b_lr

    fin = np.isfinite(d_tot_b) & np.isfinite(d_pl_b) & np.isfinite(d_or_b) & np.isfinite(d_lr_b) & np.isfinite(d_nn_b)
    tele_err = max(
        abs((d_pl + d_or + d_lr + d_nn) - d_tot),
        float(np.max(np.abs((d_pl_b[fin] + d_or_b[fin] + d_lr_b[fin] + d_nn_b[fin]) - d_tot_b[fin]))) if np.any(fin) else 0.0,
    )
    assert tele_err <= 1e-12, f"Tahoe 4-step telescoping violation: {tele_err}"

    dt_lo, dt_hi = ci95_from_boot(d_tot_b)
    dp_lo, dp_hi = ci95_from_boot(d_pl_b)
    do_lo, do_hi = ci95_from_boot(d_or_b)
    dl_lo, dl_hi = ci95_from_boot(d_lr_b)
    dn_lo, dn_hi = ci95_from_boot(d_nn_b)
    dt_ex0 = bool(np.isfinite(dt_lo) and (dt_lo > 0.0 or dt_hi < 0.0))
    sign_cons = (
        100.0 * float(np.mean(np.sign(d_tot_b[fin]) == np.sign(d_tot)))
        if (np.any(fin) and abs(d_tot) > 1e-15)
        else 0.0
    )
    stable = bool(dt_ex0 and sign_cons >= 99.5)

    def _sh(dp_v: float, db_v: np.ndarray) -> tuple[float, float, float]:
        if abs(d_tot) <= 1e-15:
            return np.nan, np.nan, np.nan
        pt = 100.0 * dp_v / d_tot
        if not stable:
            return pt, np.nan, np.nan
        ok_r = fin & (np.abs(d_tot_b) > 1e-15)
        lo, hi = ci95_from_boot(100.0 * db_v[ok_r] / d_tot_b[ok_r])
        return pt, lo, hi

    sp, sp_lo, sp_hi = _sh(d_pl, d_pl_b)
    so, so_lo, so_hi = _sh(d_or, d_or_b)
    sl, sl_lo, sl_hi = _sh(d_lr, d_lr_b)
    sn, sn_lo, sn_hi = _sh(d_nn, d_nn_b)

    return {
        "domain": domain,
        "metric": metric,
        "direction": direction,
        "stratum": stratum,
        "weighting": weighting,
        "basis": basis,
        "organ_rung": organ_rung,
        "ridge_rung": ridge_rung,
        "nn_arm": nn_arm,
        "pooled_val": float(p_po),
        "plate_val": float(p_pl),
        "organ_val": float(p_or),
        "ridge_val": float(p_lr),
        "nn_val": float(p_nn),
        "Delta_total": d_tot,
        "Delta_total_ci95_lo": dt_lo,
        "Delta_total_ci95_hi": dt_hi,
        "Delta_total_ci95_excludes_0": dt_ex0,
        "Delta_plate": d_pl,
        "Delta_plate_ci95_lo": dp_lo,
        "Delta_plate_ci95_hi": dp_hi,
        "Delta_plate_ci95_excludes_0": bool(np.isfinite(dp_lo) and (dp_lo > 0.0 or dp_hi < 0.0)),
        "Delta_organ_given_plate": d_or,
        "Delta_organ_given_plate_ci95_lo": do_lo,
        "Delta_organ_given_plate_ci95_hi": do_hi,
        "Delta_organ_given_plate_ci95_excludes_0": bool(np.isfinite(do_lo) and (do_lo > 0.0 or do_hi < 0.0)),
        "Delta_ridge_given_organ": d_lr,
        "Delta_ridge_given_organ_ci95_lo": dl_lo,
        "Delta_ridge_given_organ_ci95_hi": dl_hi,
        "Delta_ridge_given_organ_ci95_excludes_0": bool(np.isfinite(dl_lo) and (dl_lo > 0.0 or dl_hi < 0.0)),
        "Delta_NN_given_ridge": d_nn,
        "Delta_NN_given_ridge_ci95_lo": dn_lo,
        "Delta_NN_given_ridge_ci95_hi": dn_hi,
        "Delta_NN_given_ridge_ci95_excludes_0": bool(np.isfinite(dn_lo) and (dn_lo > 0.0 or dn_hi < 0.0)),
        "telescoping_max_abs_err": float(tele_err),
        "plate_share_pct": sp,
        "plate_share_ci95_lo": sp_lo,
        "plate_share_ci95_hi": sp_hi,
        "organ_share_pct": so,
        "organ_share_ci95_lo": so_lo,
        "organ_share_ci95_hi": so_hi,
        "ridge_share_pct": sl,
        "ridge_share_ci95_lo": sl_lo,
        "ridge_share_ci95_hi": sl_hi,
        "nn_beyond_ridge_share_pct": sn,
        "nn_beyond_ridge_share_ci95_lo": sn_lo,
        "nn_beyond_ridge_share_ci95_hi": sn_hi,
        "ratio_ci_suppressed_denom_crosses_0": bool(not stable),
    }


def run_tahoe_step_further(res_dir: Path, checks: dict) -> None:
    t0 = time.monotonic()
    res_dir = Path(res_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== [Tahoe-100M Step-Further] Experiments A (Organ + LinearRidge) & B (Stratum Repair) ===", flush=True)

    uo_sha = verify_unified_offset_sha256()
    checks["unified_offset_sha256"] = uo_sha
    assert R02_TASKS12_DIR.exists(), f"Missing tasks12-r02 directory: {R02_TASKS12_DIR}"

    FA, S, grids, RM = T9M.load_canonical_modules()
    import mechanism_suite as MS
    from block_all import bag_means
    from head import offsets, pool_means
    from outcome_resolution.data import Fold
    from stage0_heads import target_file

    # Load LINE_NAMES.csv & archived a2_readers metadata
    line_names_df = pd.read_csv(LINE_NAMES_CSV)
    organ_of_line = dict(zip(line_names_df["Cell_ID_Cellosaur"].astype(str), line_names_df["Organ"].astype(str)))
    readers_csv = INFO_DIR / "READERS_F1_F2_F3.csv"
    readers_meta_df = pd.read_csv(readers_csv) if readers_csv.exists() else pd.DataFrame()

    ref_folds = pd.read_csv(T9M_R01 / "references_per_fold.csv", float_precision="round_trip").set_index(
        ["fold", "reference"]
    )
    ref_fig1a = pd.read_csv(FIG1A_CSV, float_precision="round_trip")

    # Build Set-B (2,087) and all strata masks identically to r03 / tasks12-r02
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
    keys_81 = set(
        zip(
            ldp[(ldp.selection == "strict") & ldp.in_D_original_growth.astype(bool)].fold,
            ldp[(ldp.selection == "strict") & ldp.in_D_original_growth.astype(bool)].p_code.astype(int),
            ldp[(ldp.selection == "strict") & ldp.in_D_original_growth.astype(bool)].program,
        )
    )
    setB["key"] = list(zip(setB["fold"], setB["p_code"].astype(int), setB["program"]))
    setB["in_2009"] = setB["key"].isin(keys_2009)
    setB["in_433"] = setB["key"].isin(keys_433)
    setB["in_81"] = setB["key"].isin(keys_81)
    setB["is_div"] = setB["program"].isin(CELL_DIVISION)
    setB["sign_s"] = np.where(setB["training_control_response"] >= 0.0, 1.0, -1.0)
    setB["sign_x"] = np.where(setB["training_control_response_cross_plate"] >= 0.0, 1.0, -1.0)
    setB["entry_id"] = np.arange(len(setB), dtype=np.int64)
    setB = setB.merge(d93[["p_code", "drug_base", "moa_fine"]], on="p_code", how="left")

    E_tot = len(setB)
    assert E_tot == 2087
    in2009 = setB["in_2009"].to_numpy(bool)
    is_div = setB["is_div"].to_numpy(bool)
    div204 = in2009 & is_div
    rs = setB["training_control_response"].to_numpy(np.float64)
    rx = setB["training_control_response_cross_plate"].to_numpy(np.float64)
    ann = setB["moa_fine"].to_numpy(str) != "unclear"
    db = setB["drug_base"].to_numpy(str)

    r1_strata = [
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
    n_r1_strata = len(r1_strata)

    mag_strata = [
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

    drug_arr = setB["drug"].to_numpy(str)
    w_entry_gl = np.zeros((n_r1_strata, E_tot), dtype=np.float64)
    w_drug_gl = np.zeros((n_r1_strata, E_tot), dtype=np.float64)
    for si, (_, mk) in enumerate(r1_strata):
        w_entry_gl[si, mk] = 1.0
        idx_m = np.flatnonzero(mk)
        vals, cnts = np.unique(drug_arr[idx_m], return_counts=True)
        dc = dict(zip(vals.tolist(), cnts.tolist()))
        for ei in idx_m:
            w_drug_gl[si, ei] = 1.0 / dc[drug_arr[ei]]

    # ------------------------------------------------------------------
    # Arm catalogs for Experiment A and Experiment B
    # ------------------------------------------------------------------
    mod_arm_labels_A = [f"{d}:{a}" for d in ("Orig", "IR") for a in MOD_SUB_ARMS]
    det_rank_labels_A = DET_ARMS_A + ["sIB_shared", "sIB_xplate", "Input_bag"]
    per_mod_uni_labels_A = [f"{d}:unified:{m}" for d in ("Orig", "IR") for m in MODELS_TAHOE]
    boot_rank_names_A = mod_arm_labels_A + det_rank_labels_A + per_mod_uni_labels_A
    n_rb_A = len(boot_rank_names_A)
    n_ma_A = len(mod_arm_labels_A)

    def expB_arm_catalog_tahoe(sb: str) -> list[str]:
        arms = ["Plate+unified", "LinearRidge_Mean_DC+Plate+unified"]
        if sb in ("single_fit_metric_mean", "four_model_ensemble"):
            arms += [f"{d}:{sub}" for d in ("Orig", "IR") for sub in EXPB_SUB_ARMS]
        if sb in ("single_fit_metric_mean", "seed3_pred_ensemble"):
            arms += [f"{d}:{sub}:{m}" for d in ("Orig", "IR") for sub in EXPB_SUB_ARMS for m in MODELS_TAHOE]
        return arms

    # Exp B R1 key strata (`8` key strata x `{entry, drug}`)
    EXPB_R1_STRATA_NAMES = ("all_2009", "all_2009_ann", "weak_mod_1183", "strong_both_826", "strict_433", "div_204", "nondiv_1805", "growth_81")
    EXPB_R1_STRATA_IDX = [i for i, (sn, _) in enumerate(r1_strata) if sn in EXPB_R1_STRATA_NAMES]

    # Exp A accumulators
    per_line_9m_A: dict[str, dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]] = {f: {} for f in FOLDS_TAHOE}
    per_line_9m_B: dict[tuple[str, str], dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]] = {
        (f, sb): {} for f in FOLDS_TAHOE for sb in EXPB_SCORING_BASES
    }

    acc_e_sum_A = np.zeros((n_r1_strata, n_rb_A, BOOT_R1_B), dtype=np.float64)
    acc_e_cnt_A = np.zeros((n_r1_strata, n_rb_A, BOOT_R1_B), dtype=np.float64)
    acc_d_sum_A = np.zeros((n_r1_strata, n_rb_A, BOOT_R1_B), dtype=np.float64)
    acc_d_cnt_A = np.zeros((n_r1_strata, n_rb_A, BOOT_R1_B), dtype=np.float64)

    pt_rho_mod_A = np.full((E_tot, n_ma_A, 4, 3), np.nan, dtype=np.float64)
    pt_t3_mod_A = np.full((E_tot, n_ma_A, 4, 3), np.nan, dtype=np.float64)
    pt_b3_mod_A = np.full((E_tot, n_ma_A, 4, 3), np.nan, dtype=np.float64)
    pt_cf_mod_A = np.full((E_tot, n_ma_A, 4, 3), np.nan, dtype=np.float64)
    pt_det_A = np.full((E_tot, len(det_rank_labels_A), 4), np.nan, dtype=np.float64)

    # Exp B R1 & tail-risk accumulators per scoring_basis
    acc_e_sum_B = {sb: np.zeros((len(EXPB_R1_STRATA_IDX), len(expB_arm_catalog_tahoe(sb)), BOOT_R1_B)) for sb in EXPB_SCORING_BASES}
    acc_e_cnt_B = {sb: np.zeros((len(EXPB_R1_STRATA_IDX), len(expB_arm_catalog_tahoe(sb)), BOOT_R1_B)) for sb in EXPB_SCORING_BASES}
    acc_d_sum_B = {sb: np.zeros((len(EXPB_R1_STRATA_IDX), len(expB_arm_catalog_tahoe(sb)), BOOT_R1_B)) for sb in EXPB_SCORING_BASES}
    acc_d_cnt_B = {sb: np.zeros((len(EXPB_R1_STRATA_IDX), len(expB_arm_catalog_tahoe(sb)), BOOT_R1_B)) for sb in EXPB_SCORING_BASES}
    pt_rho_B = {sb: np.full((E_tot, len(expB_arm_catalog_tahoe(sb))), np.nan) for sb in EXPB_SCORING_BASES}

    # Tail-risk buffers for Exp A (`all_2009`, first `TAIL_B = 2,000` draws)
    tail_arms_sf_A = ["Orig:raw", "IR:raw", "Orig:unified", "IR:unified"]
    tail_arms_det_A = [
        "Pooled+unified",
        "Plate+unified",
        "Organ+Plate+unified",
        "Organ_inferred+Plate+unified",
        "Organ_soft+Plate+unified",
        "LinearRidge_Mean_DC+Plate+unified",
        "LinearRidge_Mean+Plate+unified",
        "LinearRidge_Var+Plate+unified",
        "LinearRidge_Cells+Plate+unified",
        "sIB_shared",
        "sIB_xplate",
    ]
    idx_tail_sf_A = [mod_arm_labels_A.index(a) for a in tail_arms_sf_A]
    pos2009_map = np.full(E_tot, -1, dtype=np.int64)
    pos2009_map[in2009] = np.arange(int(in2009.sum()), dtype=np.int64)

    tail_lt0_sf_A = np.zeros((len(tail_arms_sf_A), TAIL_B), dtype=np.float64)
    tail_lt02_sf_A = np.zeros((len(tail_arms_sf_A), TAIL_B), dtype=np.float64)
    tail_cnt_sf_A = np.zeros((len(tail_arms_sf_A), TAIL_B), dtype=np.float64)
    tail_lt0_4m_A = np.zeros((len(tail_arms_sf_A), TAIL_B), dtype=np.float64)
    tail_lt02_4m_A = np.zeros((len(tail_arms_sf_A), TAIL_B), dtype=np.float64)
    tail_cnt_4m_A = np.zeros((len(tail_arms_sf_A), TAIL_B), dtype=np.float64)
    tail_lt0_det_A = np.zeros((len(tail_arms_det_A), TAIL_B), dtype=np.float64)
    tail_lt02_det_A = np.zeros((len(tail_arms_det_A), TAIL_B), dtype=np.float64)
    tail_cnt_det_A = np.zeros((len(tail_arms_det_A), TAIL_B), dtype=np.float64)

    tail_buf_sf_A = np.full((len(tail_arms_sf_A), 2009, 12, TAIL_B), np.nan, dtype=np.float64)
    tail_buf_4m_A = np.full((len(tail_arms_sf_A), 2009, TAIL_B), np.nan, dtype=np.float64)
    tail_buf_det_A = np.full((len(tail_arms_det_A), 2009, TAIL_B), np.nan, dtype=np.float64)
    pt_tail_sf_A = np.full((len(tail_arms_sf_A), 2009, 12), np.nan, dtype=np.float64)
    pt_tail_4m_A = np.full((len(tail_arms_sf_A), 2009), np.nan, dtype=np.float64)
    pt_tail_det_A = np.full((len(tail_arms_det_A), 2009), np.nan, dtype=np.float64)

    # Exp B tail-risk accumulators (`pct_lt_0`, `pct_lt_m02`) across `single_fit_metric_mean` & `four_model_ensemble`
    EXPB_TAIL_BASES = ("single_fit_metric_mean", "four_model_ensemble")
    EXPB_TAIL_ARMS = ["Plate+unified", "LinearRidge_Mean_DC+Plate+unified"] + [f"{d}:{sub}" for d in ("Orig", "IR") for sub in EXPB_SUB_ARMS]
    tail_lt0_B = {sb: np.zeros((len(EXPB_TAIL_ARMS), TAIL_B)) for sb in EXPB_TAIL_BASES}
    tail_lt02_B = {sb: np.zeros((len(EXPB_TAIL_ARMS), TAIL_B)) for sb in EXPB_TAIL_BASES}
    tail_cnt_B = {sb: np.zeros((len(EXPB_TAIL_ARMS), TAIL_B)) for sb in EXPB_TAIL_BASES}
    pt_tail_lt0_B = {sb: np.zeros(len(EXPB_TAIL_ARMS)) for sb in EXPB_TAIL_BASES}
    pt_tail_lt02_B = {sb: np.zeros(len(EXPB_TAIL_ARMS)) for sb in EXPB_TAIL_BASES}
    pt_tail_cnt_B = {sb: np.zeros(len(EXPB_TAIL_ARMS)) for sb in EXPB_TAIL_BASES}

    # Test A & SW480 storage (Exp A + Exp B)
    ta_arm_names_A = DET_ARMS_A + mod_arm_labels_A + per_mod_uni_labels_A
    ta_pt_by_fold_A: dict[str, dict[str, float]] = {f: {} for f in FOLDS_TAHOE}
    ta_boot_by_fold_A: dict[str, dict[str, np.ndarray]] = {f: {} for f in FOLDS_TAHOE}
    ta_pt_by_fold_B: dict[tuple[str, str], dict[str, float]] = {(f, sb): {} for f in FOLDS_TAHOE for sb in EXPB_SCORING_BASES}
    ta_boot_by_fold_B: dict[tuple[str, str], dict[str, np.ndarray]] = {(f, sb): {} for f in FOLDS_TAHOE for sb in EXPB_SCORING_BASES}
    ta_total_pairs = 0

    sw_diffs_A: dict[str, np.ndarray] = {}
    sw_diffs_B: dict[tuple[str, str], np.ndarray] = {}
    sw_pairs_meta: list[tuple] = []
    meas_sw_gap = np.nan

    # Level-B Magnitude Recovery accumulators (`B = 2,000 + row 0 point`)
    MAG_EVAL_SPECS_A = DET_ARMS_A + mod_arm_labels_A + per_mod_uni_labels_A
    Bp1 = BOOT_MAG_B + 1
    v_train_entry = np.full(E_tot, np.nan, dtype=np.float64)
    c_rep_all = np.full((E_tot, Bp1), np.nan, dtype=np.float64)
    v_meas_all = np.full((E_tot, Bp1), np.nan, dtype=np.float64)
    gm_split_all = np.full((E_tot, Bp1), np.nan, dtype=np.float64)

    c_pred_sf_A = {s: np.full((E_tot, Bp1), np.nan, dtype=np.float64) for s in MAG_EVAL_SPECS_A}
    v_pred_sf_A = {s: np.full((E_tot, Bp1), np.nan, dtype=np.float64) for s in MAG_EVAL_SPECS_A}
    mse_xp_sf_A = {s: np.full((E_tot, Bp1), np.nan, dtype=np.float64) for s in MAG_EVAL_SPECS_A}
    gp_split_A = {s: np.full((E_tot, Bp1), np.nan, dtype=np.float64) for s in MAG_EVAL_SPECS_A}
    v_pred_ens_A = {s: np.full((E_tot, Bp1), np.nan, dtype=np.float64) for s in (mod_arm_labels_A + per_mod_uni_labels_A)}

    c_pred_B = {(sb, an): np.full((E_tot, Bp1), np.nan) for sb in EXPB_SCORING_BASES for an in expB_arm_catalog_tahoe(sb)}
    v_pred_B = {(sb, an): np.full((E_tot, Bp1), np.nan) for sb in EXPB_SCORING_BASES for an in expB_arm_catalog_tahoe(sb)}
    mse_xp_B = {(sb, an): np.full((E_tot, Bp1), np.nan) for sb in EXPB_SCORING_BASES for an in expB_arm_catalog_tahoe(sb)}
    gp_split_B = {(sb, an): np.full((E_tot, Bp1), np.nan) for sb in EXPB_SCORING_BASES for an in expB_arm_catalog_tahoe(sb)}

    man_df = pd.read_csv(TR_REF / "fit_manifest.csv", dtype={"seed": str})
    man_df = man_df[man_df["design"].isin(["natural", "input-relative"])].copy()
    rc = RM.F["row_correlation"]

    expA_diag_rows: list[dict] = []
    expB_diag_rows: list[dict] = []
    all_active_tahoe_lines: set[str] = set()
    max_offset_align_A = 0.0
    max_offset_align_B = 0.0
    max_4part_sum_err = 0.0
    max_single_ctx_inv_diff = 0.0
    max_mem_noise_trace = 0.0
    max_B_train_panel_mean = 0.0

    # ==========================================================================
    # SINGLE PASS OVER TAHOE FOLDS F1, F2, F3
    # ==========================================================================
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
        organs_tr = np.array([organ_of_line[cl] for cl in lines_tr])

        s_fold = S.fold_setup(fold)
        d, D, A0 = s_fold["d"], s_fold["D"], s_fold["A0"].astype(np.float64)
        u = d["u"]
        T = u["truth"].astype(np.float64)
        b_u = d["b"].astype(np.float64)
        C_u = d["C"].astype(np.float64)
        kappa_f = float(d["kappa"])
        DA_raw = b_u + kappa_f * d["r_plate_unit"].astype(np.float64)

        held_keys = sorted(set(u["context"]))
        unit_ctx = pd.Series(np.arange(len(held_keys)), index=held_keys)[u["context"]].to_numpy()
        X_te = np.stack([bags[("heldout", k)] for k in held_keys], axis=0)
        lines_te = np.array([k.split("|")[0] for k in held_keys])
        plates_te = np.array([k.split("|")[1] for k in held_keys])
        organs_te = np.array([organ_of_line[cl] for cl in lines_te])
        all_active_tahoe_lines.update(lines_tr.tolist())
        all_active_tahoe_lines.update(lines_te.tolist())

        # Untreated ridge plate inference (84/84 = 100%)
        pred_pl_ridge = UO.infer_stratum_ridge(X_tr, plates_tr, X_te, penalty=1.0)
        assert np.array_equal(pred_pl_ridge, plates_te)

        refit_hook = UO.make_refit_offset_hook(tgt, par, pcd, pool, order, lines_tr, weights=wt)
        ufit = UO.fit_unified_offset(
            X_tr, Y_tr, lines_tr, plates_tr, refit_hook=refit_hook, feature_mode="unstd", min_groups_for_global=4
        )
        off_uni_ctx = ufit.predict(X_te, strata_te=plates_te)
        off_uni_ctx_inf = ufit.predict(X_te, infer_stratum="ridge")
        assert float(np.max(np.abs(off_uni_ctx_inf - off_uni_ctx))) == 0.0
        off_const_ctx = np.stack([ufit.y_means[s] for s in plates_te], axis=0)
        off_uni_u = off_uni_ctx[unit_ctx]
        off_uni_inf_u = off_uni_ctx_inf[unit_ctx]
        off_const_u = off_const_ctx[unit_ctx]

        # Program matrices & training cross-plate biological variance v_train_entry
        W0, orig_names, _ = MS.NC.TL.programs(fold)
        Wf, all_names, _ = MS.HR.programs_all(fold)
        name_to_j = {p: i for i, p in enumerate(all_names)}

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
        tr_resp_W = (tgt - C_tr_ctx[par_idx]) @ Wf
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
        del fo, tgt, par, pcd, wt, pool, bags, C_tr_ctx, tr_resp_W

        # Training-side arrays from d["train"] (aligned with train_keys!)
        tr_d = d["train"]
        tu = tr_d["u"]
        tr_ci_map = {k: i for i, k in enumerate(train_keys)}
        u_ci_tr = np.array([tr_ci_map[str(c)] for c in tu["context"]], dtype=np.int64)
        tu_pcode = tu["p_code"].astype(np.int64)
        tu_wt = tu["weight"].astype(np.float64)
        b_tr_u = tr_d["b"].astype(np.float64)
        C_tr_u = tr_d["C"].astype(np.float64)
        change_tr = tu["truth"].astype(np.float64) - C_tr_u
        n_p = d["r"].shape[0]

        # Verify _plate_drug_means matches d["r_plate"] to <= 1e-6!
        rp_chk, _ = _plate_drug_means(change_tr, (plates_tr[u_ci_tr] == "plate14").astype(np.int64), tu_pcode, tu_wt, n_p)
        rp_ref_arr = np.stack([d["r_plate"]["plate6"], d["r_plate"]["plate14"]], axis=0).astype(np.float64)
        assert float(np.max(np.abs(rp_chk - rp_ref_arr))) <= 1e-6

        def align_tahoe_offset(Q_raw: np.ndarray, off_u: np.ndarray) -> tuple[np.ndarray, float]:
            Q_rem = Q_raw - D.project_ctx(Q_raw - A0)
            Q_uni = Q_rem + off_u
            res = float(np.max(np.abs(D.project_ctx(Q_uni - A0) - off_u)))
            assert res <= 1e-13, f"[{fold}] Tahoe offset alignment residual {res:.3e}"
            return Q_uni, res

        # ------------------------------------------------------------------
        # Experiment A: Organ matching (Rung A1) & LOLO LinearRidge (Rung A2)
        # ------------------------------------------------------------------
        line_u, plate_u, code_u = d["line"], d["plate"], d["code"].astype(np.int64)
        organ_raw_map, organ_meta = fit_predict_tahoe_organ_arms(
            change_tr, b_tr_u, u_ci_tr, tu_pcode, tu_wt, lines_tr, plates_tr, organs_tr,
            X_tr, X_te, plates_te, pred_pl_ridge, organs_te, unit_ctx, code_u, b_u, kappa_f, n_p,
        )

        delta_lr_dc, delta_lr_pd, lr_dc_meta = fit_predict_tahoe_lolo_ridge_dc(
            change_tr, tu, u_ci_tr, lines_tr, plates_tr, X_tr, X_te, pred_pl_ridge, unit_ctx, code_u, n_p
        )
        inf_pl_u_idx = (pred_pl_ridge[unit_ctx] == "plate14").astype(np.int64)
        DA_inf_raw = b_u + kappa_f * rp_ref_arr[inf_pl_u_idx, code_u]
        assert float(np.max(np.abs(DA_inf_raw - DA_raw))) == 0.0

        # Archived a2_readers.py arrays (`Mean`, `+Var`, `Cells`)
        reader_raw_Mean = np.load(INFO_WORK / f"reader_prediction_{fold}_Mean.npy").astype(np.float64)
        reader_raw_Var = np.load(INFO_WORK / f"reader_prediction_{fold}_+Var.npy").astype(np.float64)
        reader_raw_Cells = np.load(INFO_WORK / f"reader_prediction_{fold}_Cells.npy").astype(np.float64)
        assert reader_raw_Mean.shape == T.shape

        DA_rem = DA_raw - D.project_ctx(DA_raw - A0)
        Q_det_A = {
            "Pooled_baseline": A0,
            "Plate_baseline": DA_raw,
            "Pooled+const": A0 + off_const_u,
            "Pooled+unified": A0 + off_uni_u,
            "Plate+unified": DA_rem + off_uni_u,
        }
        fold_align_max_A = float(np.max(np.abs(D.project_ctx(Q_det_A["Plate+unified"] - A0) - off_uni_u)))

        for org_arm, Q_o_raw in organ_raw_map.items():
            off_use = off_uni_inf_u if ("inferred" in org_arm or "soft" in org_arm) else off_uni_u
            Qo_uni, ro = align_tahoe_offset(Q_o_raw, off_use)
            Q_det_A[org_arm] = Qo_uni
            fold_align_max_A = max(fold_align_max_A, ro)

        for lr_arm, Q_lr_raw, off_use in (
            ("LinearRidge_Mean_DC+Plate+unified", DA_inf_raw + delta_lr_dc, off_uni_inf_u),
            ("LinearRidge_Mean_DC_perdrug+Plate+unified", DA_inf_raw + delta_lr_pd, off_uni_inf_u),
            ("LinearRidge_Mean+Plate+unified", reader_raw_Mean, off_uni_u),
            ("LinearRidge_Var+Plate+unified", reader_raw_Var, off_uni_u),
            ("LinearRidge_Cells+Plate+unified", reader_raw_Cells, off_uni_u),
        ):
            Ql_uni, rl = align_tahoe_offset(Q_lr_raw, off_use)
            Q_det_A[lr_arm] = Ql_uni
            fold_align_max_A = max(fold_align_max_A, rl)
        max_offset_align_A = max(max_offset_align_A, fold_align_max_A)

        def _reader_alpha(lvl: str) -> float:
            if len(readers_meta_df) == 0:
                return np.nan
            sub_r = readers_meta_df[(readers_meta_df["fold"] == fold) & (readers_meta_df["level"] == lvl) & (readers_meta_df["control"] == "none")]
            return float(sub_r["alpha"].iloc[0]) if len(sub_r) else np.nan

        expA_diag_rows.append(
            {
                "fold": fold,
                "n_train_lines": int(len(np.unique(lines_tr))),
                "n_heldout_lines": int(len(np.unique(lines_te))),
                "kappa_fold": kappa_f,
                **organ_meta,
                **lr_dc_meta,
                "a2_reader_alpha_Mean": _reader_alpha("Mean"),
                "a2_reader_alpha_Var": _reader_alpha("+Var"),
                "a2_reader_alpha_Cells": _reader_alpha("Cells"),
                "offset_align_max_resid": fold_align_max_A,
            }
        )

        # ------------------------------------------------------------------
        # Experiment B: Fast exact O(28 * 93) OOF ridge instrument on training split
        # ------------------------------------------------------------------
        ctx_pipe_tr = np.array([str(c) for c in tu["context"]])
        inst_obj = fit_oof_ridge_instrument_fast(
            X_tr, plates_tr, lines_tr, change_tr, u_ci_tr, tu_pcode, ctx_pipe_tr, mc_seed=20261219 + fi
        )
        max_mem_noise_trace = max(max_mem_noise_trace, float(inst_obj["memorized_noise_trace_abs"]))

        D_tr_w = InfoDesign(tu)
        A0_tr = b_tr_u + d["r"][tu_pcode].astype(np.float64)
        u_pl_tr_idx = (plates_tr[u_ci_tr] == "plate14").astype(np.int64)
        DA_tr_raw = b_tr_u + kappa_f * rp_ref_arr[u_pl_tr_idx, tu_pcode]
        DA_tr_rem = DA_tr_raw - D_tr_w.project_ctx(DA_tr_raw - A0_tr)
        DA_inf_rem = DA_inf_raw - D.project_ctx(DA_inf_raw - A0)
        Q_plate_uni_inf = DA_inf_rem + off_uni_inf_u

        # 9-metric & domain scoring setup
        r_bar = RM.training_mean_response(fold)
        ref = T9M.build_references(RM, u, C_u, r_bar)
        tcache = FM.prepare_truth_cache(T, ref, u=u)

        lines_all = np.array(sorted(set(line_u)))
        lp = np.searchsorted(lines_all, line_u) * 2 + (plate_u == "plate14")
        rows_of = {int(q): np.flatnonzero(code_u == q) for q in np.unique(code_u)}

        g_cls = S.CLASSES[(S.CLASSES.fold == fold) & (S.CLASSES["class"] == "gating") & S.CLASSES.proliferation]
        covered = MS.NC.calibration_drugs(fold)
        pairs = [(int(q), orig_names.index(p)) for q, p in zip(g_cls.p_code, g_cls.program) if p in orig_names and int(q) in covered]
        ta_total_pairs += len(pairs)
        p_rr = np.concatenate([rows_of[q] for q, _ in pairs])
        p_cc = np.concatenate([np.full(len(rows_of[q]), j) for q, j in pairs])
        p_idx = lp[p_rr]
        p_cnt = np.bincount(p_idx, minlength=2 * len(lines_all)).reshape(-1, 2)
        M_pool = np.bincount(p_idx, weights=((T - C_u) @ W0)[p_rr, p_cc], minlength=2 * len(lines_all)).reshape(-1, 2) / p_cnt

        def test_a_line_means(R_W0: np.ndarray) -> np.ndarray:
            return np.bincount(p_idx, weights=R_W0[p_rr, p_cc], minlength=2 * len(lines_all)).reshape(-1, 2) / p_cnt

        def test_a_rho_from_pm(pm: np.ndarray) -> float:
            return float(0.5 * (MS.HR.rho(pm[:, 0], M_pool[:, 1]) + MS.HR.rho(pm[:, 1], M_pool[:, 0])))

        uniq_q = sorted(set(e_q.tolist()))
        q_info = {}
        for q in uniq_q:
            rr = rows_of[q]
            idx = lp[rr]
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

        C_mag = MS.make_boot_counts(14, BOOT_MAG_B, [BOOT_MAG_SEED, fi])
        W_boot = np.vstack([np.ones((1, 14), dtype=np.float64), C_mag])

        base_m = entry_moments_boot(np.zeros_like(M_f), M_f, keep_f, W_boot)
        c_rep_all[eids] = base_m["c_rep"]
        v_meas_all[eids] = base_m["v_meas"]
        gm_sp_f, _ = split_extreme_gaps_boot(np.zeros_like(M_f), M_f, keep_f, W_boot)
        gm_split_all[eids] = gm_sp_f

        if fold == "F1":
            idx_sw = int(np.flatnonzero(lines_all == "CVCL_0546")[0])
            idx_hg = int(np.flatnonzero(lines_all == "CVCL_1098")[0])
            for rr_f in ref_fig1a.itertuples(index=False):
                sw_pairs_meta.append(
                    (
                        int(rr_f.row),
                        str(rr_f.program),
                        int(rr_f.p_code),
                        str(rr_f.drug_label),
                        orig_names.index(str(rr_f.program)),
                        0.5 * (float(rr_f.difference_plate6) + float(rr_f.difference_plate14)),
                    )
                )
            meas_diffs = np.array([sp[5] for sp in sw_pairs_meta], dtype=np.float64)
            sw_diffs_A["Measured"] = meas_diffs
            meas_sw_gap = float(np.mean(meas_diffs))

        def eval_sw_diffs(rw0: np.ndarray) -> np.ndarray:
            diffs = np.empty(len(sw_pairs_meta), dtype=np.float64)
            for si_p, (_, _, q_pc, _, j_w0, _) in enumerate(sw_pairs_meta):
                rr = rows_of[q_pc]
                idx = lp[rr]
                with np.errstate(invalid="ignore", divide="ignore"):
                    val = (np.bincount(idx, weights=rw0[rr, j_w0], minlength=28) / np.bincount(idx, minlength=28)).reshape(14, 2)
                diffs[si_p] = 0.5 * (float(val[idx_sw, 0] + val[idx_sw, 1]) - float(val[idx_hg, 0] + val[idx_hg, 1]))
            return diffs

        w_unit = u["weight"].astype(np.float64)
        idx_l = ref["index"]
        n_l = ref["n"]
        den_u = np.bincount(idx_l, weights=w_unit, minlength=n_l)
        den_d = np.bincount(D.line_codes, weights=D.w, minlength=len(D.line_names))

        def record_mse_parts_per_line(Xc: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
            nonlocal max_4part_sum_err
            err = Xc - T
            c_err = D.project_ctx(err)
            s_err = err - c_err
            out_p: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for tag, arr in (("mse_common", c_err), ("mse_contrast", s_err)):
                u_ms = np.mean(arr * arr, axis=1)
                num = np.bincount(idx_l, weights=w_unit * u_ms, minlength=n_l)
                out_p[tag] = (num, den_u)
            dp_line = D.parts(err, per_line=True)
            part_sum_line = dp_line["common"] + dp_line["drug"] + dp_line["drug_plate"] + dp_line["interaction"]
            sum_err = float(np.max(np.abs(part_sum_line - dp_line["total"])))
            max_4part_sum_err = max(max_4part_sum_err, sum_err)
            assert max_4part_sum_err <= 1e-12
            out_p["mse_part_common"] = (dp_line["common"].astype(np.float64), den_d)
            out_p["mse_part_drug"] = (dp_line["drug"].astype(np.float64), den_d)
            out_p["mse_part_drug_plate"] = (dp_line["drug_plate"].astype(np.float64), den_d)
            out_p["mse_part_interaction"] = (dp_line["interaction"].astype(np.float64), den_d)
            return out_p

        def snap_scatter_r1(sc_in_mat: np.ndarray) -> np.ndarray:
            sc_r1 = sc_in_mat.copy()
            for p_side in (0, 1):
                for ei in range(Ef):
                    kp = keep_f[ei]
                    v_s = sc_r1[ei, kp, p_side]
                    if len(v_s) > 0 and np.ptp(v_s) <= TIE_TOL * max(1.0, float(np.max(np.abs(v_s)))):
                        sc_r1[ei, kp, p_side] = v_s[0]
            return sc_r1

        # ------------------------------------------------------------------
        # 1) Score all 14 deterministic non-neural arms (Exp A) + register Exp B refs
        # ------------------------------------------------------------------
        det_sc_r1_A = np.full((Ef, len(DET_ARMS_A), 14, 2), np.nan, dtype=np.float64)
        ta_pm_det_A = np.empty((len(DET_ARMS_A), 14, 2), dtype=np.float64)

        for di_a, aname in enumerate(DET_ARMS_A):
            Q = Q_det_A[aname]
            uv = FM.fast_unit_values(Q, u, ref, tcache, rc, RM.A, RM.pds_rows)
            pl = RM.per_line(uv, u, ref)
            Xc = np.maximum(Q, 0.0)
            pl.update(record_mse_parts_per_line(Xc))
            per_line_9m_A[fold][aname] = pl

            delta_cf = np.maximum(Q - b_u, -b_u)
            rw0 = delta_cf @ W0
            pm_ta = test_a_line_means(rw0)
            ta_pm_det_A[di_a] = pm_ta
            ta_pt_by_fold_A[fold][aname] = test_a_rho_from_pm(pm_ta)
            if fold == "F1":
                sw_diffs_A[aname] = eval_sw_diffs(rw0)

            sc_raw = scatter(delta_cf @ Wf)
            mom = entry_moments_boot(sc_raw, M_f, keep_f, W_boot)
            c_pred_sf_A[aname][eids] = mom["c_pred"]
            v_pred_sf_A[aname][eids] = mom["v_pred1p"]
            mse_xp_sf_A[aname][eids] = mom["mse_xp"]
            _, gp_sp = split_extreme_gaps_boot(sc_raw, M_f, keep_f, W_boot)
            gp_split_A[aname][eids] = gp_sp

            sc_r1 = snap_scatter_r1(sc_raw)
            det_sc_r1_A[:, di_a] = sc_r1
            r_v, t3_v, b3_v, cf_v = FM.r1_point_metrics_batch(sc_r1, M_f, keep_f, 3)
            pt_det_A[eids, di_a, 0] = r_v
            pt_det_A[eids, di_a, 1] = t3_v
            pt_det_A[eids, di_a, 2] = b3_v
            pt_det_A[eids, di_a, 3] = cf_v

            if aname in ("Plate+unified", "LinearRidge_Mean_DC+Plate+unified"):
                for sb in EXPB_SCORING_BASES:
                    per_line_9m_B[(fold, sb)][aname] = pl
                    c_pred_B[(sb, aname)][eids] = mom["c_pred"]
                    v_pred_B[(sb, aname)][eids] = mom["v_pred1p"]
                    mse_xp_B[(sb, aname)][eids] = mom["mse_xp"]
                    gp_split_B[(sb, aname)][eids] = gp_sp
                    ta_pt_by_fold_B[(fold, sb)][aname] = ta_pt_by_fold_A[fold][aname]
                    if fold == "F1":
                        sw_diffs_B[(sb, aname)] = sw_diffs_A[aname]

        # sIB_shared, sIB_xplate, Input_bag point metrics
        for ei in range(Ef):
            kp = keep_f[ei]
            eg = int(eids[ei])
            m6, m14 = M_f[ei, kp, 0], M_f[ei, kp, 1]
            m_avg = 0.5 * (m6 + m14)
            ib6, ib14 = P_inp_f[ei, kp, 0], P_inp_f[ei, kp, 1]
            for extra_i, (p6, p14) in enumerate(
                [(sgn_s_f[ei] * ib6, sgn_s_f[ei] * ib14), (sgn_x_f[ei] * ib6, sgn_x_f[ei] * ib14), (ib6, ib14)]
            ):
                pos_d = len(DET_ARMS_A) + extra_i
                pt_det_A[eg, pos_d, 0] = 0.5 * (MS.spearman_1d_safe(p6, m14) + MS.spearman_1d_safe(p14, m6))
                pt_det_A[eg, pos_d, 1] = 0.5 * (
                    MS.topk_precision_tie_safe(p6, m_avg, 3, False)[0] + MS.topk_precision_tie_safe(p14, m_avg, 3, False)[0]
                )
                pt_det_A[eg, pos_d, 2] = 0.5 * (
                    MS.topk_precision_tie_safe(p6, m_avg, 3, True)[0] + MS.topk_precision_tie_safe(p14, m_avg, 3, True)[0]
                )
                pt_det_A[eg, pos_d, 3] = MS.concordant_fraction_pair(m6, m14, p6, p14)["concordant_frac"]

        # ------------------------------------------------------------------
        # 2) Load & score all 24 neural fits (`train` & `outer`) for Exp A + Exp B
        # ------------------------------------------------------------------
        P_mod_f_A = np.full((Ef, n_ma_A, 4, 3, 14, 2), np.nan, dtype=np.float64)
        ta_pm_mod_A = np.empty((n_ma_A, 4, 3, 14, 2), dtype=np.float64)
        ta_pt_mod_A = np.empty((n_ma_A, 4, 3), dtype=np.float64)

        grp_cp_A = {g: np.zeros((Ef, Bp1)) for g in mod_arm_labels_A}
        grp_vp_A = {g: np.zeros((Ef, Bp1)) for g in mod_arm_labels_A}
        grp_ms_A = {g: np.zeros((Ef, Bp1)) for g in mod_arm_labels_A}
        grp_sc_sum_A = {g: np.zeros((Ef, 14, 2)) for g in mod_arm_labels_A}
        pm_cp_A = {p: np.zeros((Ef, Bp1)) for p in per_mod_uni_labels_A}
        pm_vp_A = {p: np.zeros((Ef, Bp1)) for p in per_mod_uni_labels_A}
        pm_ms_A = {p: np.zeros((Ef, Bp1)) for p in per_mod_uni_labels_A}
        pm_sc_sum_A = {p: np.zeros((Ef, 14, 2)) for p in per_mod_uni_labels_A}
        sw_mod_store_A: dict[tuple[str, str, str], list[np.ndarray]] = {}

        # Exp B fit bank: Q_B_fits[d_short][sub_b][mi][si] -> (n_units, 2000)
        Q_B_fits: dict[str, dict[str, list[list[np.ndarray]]]] = {
            d_s: {sub_b: [[None, None, None] for _ in range(4)] for sub_b in EXPB_SUB_ARMS}
            for d_s in ("Orig", "IR")
        }

        f_man = man_df[man_df["fold"] == fold].sort_values(["design", "model", "seed"])
        for r in f_man.itertuples(index=False):
            design, model, seed = str(r.design), str(r.model), str(r.seed)
            d_short = "Orig" if design == "natural" else "IR"
            mi = MODELS_TAHOE.index(model)
            si = SEEDS_STR.index(seed)
            npz_path = str(WORK / str(r.file_under_scsailor_work))
            P_te = grids.load(npz_path, "outer", u).astype(np.float64)
            P_tr = grids.load(npz_path, "train", tu).astype(np.float64)
            base_rem_te = P_te - D.project_ctx(P_te - A0)

            # Exp A scoring (exact parity with tasks12-r02)
            for sub_a in MOD_SUB_ARMS:
                Q_a = P_te if sub_a == "raw" else (base_rem_te + off_const_u if sub_a == "const" else base_rem_te + off_uni_u)
                uv = FM.fast_unit_values(Q_a, u, ref, tcache, rc, RM.A, RM.pds_rows)
                pl = RM.per_line(uv, u, ref)
                Xc = np.maximum(Q_a, 0.0)
                pl.update(record_mse_parts_per_line(Xc))
                per_line_9m_A[fold][f"{d_short}:{sub_a}:{model}:{seed}"] = pl

                delta_b = Xc - b_u
                rw0 = delta_b @ W0
                g_key = f"{d_short}:{sub_a}"
                ma_idx = mod_arm_labels_A.index(g_key)

                pm_ta = test_a_line_means(rw0)
                ta_pm_mod_A[ma_idx, mi, si] = pm_ta
                ta_pt_mod_A[ma_idx, mi, si] = test_a_rho_from_pm(pm_ta)
                if fold == "F1":
                    sw_mod_store_A.setdefault((d_short, model, sub_a), []).append(eval_sw_diffs(rw0))

                sc_mat = scatter(delta_b @ Wf)
                P_mod_f_A[:, ma_idx, mi, si] = sc_mat
                r_v, t3_v, b3_v, cf_v = FM.r1_point_metrics_batch(sc_mat, M_f, keep_f, 3)
                pt_rho_mod_A[eids, ma_idx, mi, si] = r_v
                pt_t3_mod_A[eids, ma_idx, mi, si] = t3_v
                pt_b3_mod_A[eids, ma_idx, mi, si] = b3_v
                pt_cf_mod_A[eids, ma_idx, mi, si] = cf_v

                mom = entry_moments_boot(sc_mat, M_f, keep_f, W_boot)
                grp_cp_A[g_key] += mom["c_pred"] / 12.0
                grp_vp_A[g_key] += mom["v_pred1p"] / 12.0
                grp_ms_A[g_key] += mom["mse_xp"] / 12.0
                grp_sc_sum_A[g_key] += sc_mat / 12.0
                if sub_a == "unified":
                    p_key = f"{d_short}:unified:{model}"
                    pm_cp_A[p_key] += mom["c_pred"] / 3.0
                    pm_vp_A[p_key] += mom["v_pred1p"] / 3.0
                    pm_ms_A[p_key] += mom["mse_xp"] / 3.0
                    pm_sc_sum_A[p_key] += sc_mat / 3.0

            # Exp B calibration strictly on training split (`0` held-out access!)
            P_tr_rem = P_tr - D_tr_w.project_ctx(P_tr - A0_tr)
            Delta_tr = P_tr_rem - DA_tr_rem
            parts_tr_before = D_tr_w.parts(Delta_tr, per_line=False)

            B_train = np.zeros((2, n_p, P_tr.shape[1]), dtype=np.float64)
            for pl_i in (0, 1):
                m_pl = u_pl_tr_idx == pl_i
                pcs_pl = tu_pcode[m_pl]
                w_pl = np.bincount(pcs_pl, weights=tu_wt[m_pl], minlength=n_p)
                ok_pl = w_pl > 0.0
                wc_pl = np.zeros((n_p, P_tr.shape[1]), dtype=np.float64)
                np.add.at(wc_pl, pcs_pl, Delta_tr[m_pl] * tu_wt[m_pl, None])
                B_train[pl_i, ok_pl] = wc_pl[ok_pl] / w_pl[ok_pl, None]

            b_panel_mean = float(max(np.max(np.abs(B_train[pl_i, np.unique(tu_pcode[u_pl_tr_idx == pl_i])].mean(axis=0))) for pl_i in (0, 1)))
            max_B_train_panel_mean = max(max_B_train_panel_mean, b_panel_mean)

            B_tr_on_tr = B_train[u_pl_tr_idx, tu_pcode]
            Delta_tr_after = Delta_tr - (B_tr_on_tr - D_tr_w.project_ctx(B_tr_on_tr))
            parts_tr_after = D_tr_w.parts(Delta_tr_after, per_line=False)

            Ut_P = inst_obj["U_tr"].T @ (P_tr - b_tr_u)
            delta_tr_eq = (P_tr - b_tr_u) - inst_obj["U_tr"] @ Ut_P
            gamma_iv, gamma_demem, v_tr, v_demem, c_out = compute_fit_gammas(delta_tr_eq, inst_obj)

            # Held-out inductive Arms B1, B2, B2_demem
            Delta_te = base_rem_te - DA_inf_rem
            B_tr_te_u = B_train[inf_pl_u_idx, code_u]
            B_tilde_tr = B_tr_te_u - D.project_ctx(B_tr_te_u)
            delta_ind = Delta_te - B_tilde_tr

            Q_uni_b = base_rem_te + off_uni_inf_u
            Q_b1 = Q_plate_uni_inf + delta_ind
            Q_b2 = Q_plate_uni_inf + gamma_iv * delta_ind
            Q_b2_dem = Q_plate_uni_inf + gamma_demem * delta_ind

            # Single-context inductive invariance check (`max |Q_single(c) - Q_batch(c)| == 0.0`)
            sc_inv_diff = 0.0
            for ci_s in range(len(held_keys)):
                rows_c = np.flatnonzero(unit_ctx == ci_s)
                pl_s = 1 if str(UO.infer_stratum_ridge(X_tr, plates_tr, X_te[ci_s : ci_s + 1], penalty=1.0)[0]) == "plate14" else 0
                off_s = ufit.predict(X_te[ci_s : ci_s + 1], infer_stratum="ridge")[0]
                wc_s = w_unit[rows_c]
                P_c = P_te[rows_c]
                A_c = A0[rows_c]
                p_rem_c = P_c - np.average(P_c - A_c, axis=0, weights=wc_s)[None, :]
                da_raw_c = X_te[ci_s][None, :] + kappa_f * rp_ref_arr[pl_s, code_u[rows_c]]
                da_rem_c = da_raw_c - np.average(da_raw_c - A_c, axis=0, weights=wc_s)[None, :]
                bu_c = B_train[pl_s, code_u[rows_c]]
                bt_c = bu_c - np.average(bu_c, axis=0, weights=wc_s)[None, :]
                d_ind_c = (p_rem_c - da_rem_c) - bt_c
                qb1_c = da_rem_c + off_s[None, :] + d_ind_c
                qb2_c = da_rem_c + off_s[None, :] + gamma_iv * d_ind_c
                sc_inv_diff = max(sc_inv_diff, float(np.max(np.abs(qb1_c - Q_b1[rows_c]))), float(np.max(np.abs(qb2_c - Q_b2[rows_c]))))
            assert sc_inv_diff <= 1e-13, f"Tahoe single-context invariance violated: {sc_inv_diff}"
            max_single_ctx_inv_diff = max(max_single_ctx_inv_diff, sc_inv_diff)

            # Segregated secondary Arm B3: multi-context unlabeled cohort anchoring (`0` test truth T)
            B_cohort = B_train.copy()
            for pl_i in (0, 1):
                m_h = inf_pl_u_idx == pl_i
                pcs_h = code_u[m_h]
                w_h = np.bincount(pcs_h, weights=w_unit[m_h], minlength=n_p)
                ok_h = w_h > 0.0
                wc_h = np.zeros((n_p, P_te.shape[1]), dtype=np.float64)
                np.add.at(wc_h, pcs_h, Delta_te[m_h] * w_unit[m_h, None])
                B_cohort[pl_i, ok_h] = wc_h[ok_h] / w_h[ok_h, None]
            B_coh_u = B_cohort[inf_pl_u_idx, code_u]
            B_tilde_coh = B_coh_u - D.project_ctx(B_coh_u)
            delta_coh = Delta_te - B_tilde_coh
            Q_b3_g1 = Q_plate_uni_inf + delta_coh
            Q_b3_giv = Q_plate_uni_inf + gamma_iv * delta_coh

            fit_map_b = {
                "unified": Q_uni_b,
                "B1_debiased": Q_b1,
                "B2_shrunk": Q_b2,
                "B2_demem": Q_b2_dem,
                "B3_cohort_g1": Q_b3_g1,
                "B3_cohort_gIV": Q_b3_giv,
            }
            fit_align_b = 0.0
            for sub_b, Q_sub in fit_map_b.items():
                rb_res = float(np.max(np.abs(D.project_ctx(Q_sub - A0) - off_uni_inf_u)))
                assert rb_res <= 1e-13
                fit_align_b = max(fit_align_b, rb_res)
                Q_B_fits[d_short][sub_b][mi][si] = Q_sub
            max_offset_align_B = max(max_offset_align_B, fit_align_b)

            expB_diag_rows.append(
                {
                    "fold": fold,
                    "design": d_short,
                    "model": model,
                    "seed": seed,
                    "best_oof_instrument": inst_obj["best_inst"],
                    "best_lambda": inst_obj["best_lambda"],
                    "best_oof_r2": inst_obj["best_oof_r2"],
                    "best_kappa_oof": inst_obj["best_kappa_oof"],
                    "best_lambda_gw": inst_obj["best_lambda_gw"],
                    "oof_r2_gw": inst_obj["oof_r2_gw"],
                    "kappa_gw_oof": inst_obj["kappa_gw_oof"],
                    "best_lambda_gl": inst_obj["best_lambda_gl"],
                    "oof_r2_gl": inst_obj["oof_r2_gl"],
                    "kappa_gl_oof": inst_obj["kappa_gl_oof"],
                    "kappa_mc_rel_diff": inst_obj["kappa_mc_rel_diff"],
                    "memorized_noise_trace_abs": inst_obj["memorized_noise_trace_abs"],
                    "v_tr": v_tr,
                    "v_demem_tr": v_demem,
                    "c_out": c_out,
                    "gamma_iv_oof": gamma_iv,
                    "gamma_iv_demem": gamma_demem,
                    "max_B_train_panel_mean": b_panel_mean,
                    "train_drug_energy_before": float(parts_tr_before["drug"]),
                    "train_drug_energy_after_B1": float(parts_tr_after["drug"]),
                    "train_drug_plate_energy_before": float(parts_tr_before["drug_plate"]),
                    "train_drug_plate_energy_after_B1": float(parts_tr_after["drug_plate"]),
                    "single_context_invariance_max_diff": sc_inv_diff,
                    "offset_align_max_resid": fit_align_b,
                }
            )
            del P_te, P_tr, base_rem_te

        # Finalize Exp A Level-B & SW480
        for g_key in mod_arm_labels_A:
            c_pred_sf_A[g_key][eids] = grp_cp_A[g_key]
            v_pred_sf_A[g_key][eids] = grp_vp_A[g_key]
            mse_xp_sf_A[g_key][eids] = grp_ms_A[g_key]
            sc_ens = grp_sc_sum_A[g_key]
            v_pred_ens_A[g_key][eids] = entry_moments_boot(sc_ens, M_f, keep_f, W_boot)["v_pred1p"]
            _, gp_sp = split_extreme_gaps_boot(sc_ens, M_f, keep_f, W_boot)
            gp_split_A[g_key][eids] = gp_sp

        for p_key in per_mod_uni_labels_A:
            c_pred_sf_A[p_key][eids] = pm_cp_A[p_key]
            v_pred_sf_A[p_key][eids] = pm_vp_A[p_key]
            mse_xp_sf_A[p_key][eids] = pm_ms_A[p_key]
            sc_pm_ens = pm_sc_sum_A[p_key]
            v_pred_ens_A[p_key][eids] = entry_moments_boot(sc_pm_ens, M_f, keep_f, W_boot)["v_pred1p"]
            _, gp_sp = split_extreme_gaps_boot(sc_pm_ens, M_f, keep_f, W_boot)
            gp_split_A[p_key][eids] = gp_sp

        if fold == "F1":
            for d_s in ("Orig", "IR"):
                for sub_a in MOD_SUB_ARMS:
                    per_m = []
                    for m in MODELS_TAHOE:
                        md = np.mean(sw_mod_store_A[(d_s, m, sub_a)], axis=0)
                        per_m.append(md)
                        if sub_a == "unified":
                            sw_diffs_A[f"{d_s}:unified:{m}"] = md
                    sw_diffs_A[f"{d_s}:{sub_a}"] = np.mean(per_m, axis=0)

        # ------------------------------------------------------------------
        # Score Exp B across all 3 explicit `scoring_basis` regimes
        # ------------------------------------------------------------------
        expB_sc_r1_mats: list[np.ndarray] = [
            det_sc_r1_A[:, DET_ARMS_A.index("Plate+unified")],
            det_sc_r1_A[:, DET_ARMS_A.index("LinearRidge_Mean_DC+Plate+unified")],
        ]
        expB_ta_mats: list[np.ndarray] = [
            ta_pm_det_A[DET_ARMS_A.index("Plate+unified")],
            ta_pm_det_A[DET_ARMS_A.index("LinearRidge_Mean_DC+Plate+unified")],
        ]
        expB_slices: dict[tuple[str, str], list[int]] = {
            (sb, "Plate+unified"): [0] for sb in EXPB_SCORING_BASES
        }
        expB_slices.update({(sb, "LinearRidge_Mean_DC+Plate+unified"): [1] for sb in EXPB_SCORING_BASES})

        for d_s in ("Orig", "IR"):
            for sub_b in EXPB_SUB_ARMS:
                q12 = []
                idx12 = []
                cp12, vp12, ms12, gp12 = 0.0, 0.0, 0.0, 0.0
                ta_pts12 = []
                sw12 = []
                for mi, m in enumerate(MODELS_TAHOE):
                    q3 = Q_B_fits[d_s][sub_b][mi]
                    idx3 = []
                    cp3, vp3, ms3, gp3 = 0.0, 0.0, 0.0, 0.0
                    ta_pts3 = []
                    sw3 = []
                    for si, seed in enumerate(SEEDS_STR):
                        qf = q3[si]
                        q12.append(qf)
                        uv_f = FM.fast_unit_values(qf, u, ref, tcache, rc, RM.A, RM.pds_rows)
                        pl_f = RM.per_line(uv_f, u, ref)
                        pl_f.update(record_mse_parts_per_line(np.maximum(qf, 0.0)))
                        per_line_9m_B[(fold, "single_fit_metric_mean")][f"{d_s}:{sub_b}:{m}:{seed}"] = pl_f

                        dcf = np.maximum(qf - b_u, -b_u)
                        rw0_f = dcf @ W0
                        pm_f = test_a_line_means(rw0_f)
                        ta_r_f = test_a_rho_from_pm(pm_f)
                        ta_pts3.append(ta_r_f)
                        ta_pts12.append(ta_r_f)
                        if fold == "F1":
                            swf = eval_sw_diffs(rw0_f)
                            sw3.append(swf)
                            sw12.append(swf)

                        sc_f_raw = scatter(dcf @ Wf)
                        mom_f = entry_moments_boot(sc_f_raw, M_f, keep_f, W_boot)
                        _, gp_f = split_extreme_gaps_boot(sc_f_raw, M_f, keep_f, W_boot)
                        cp3 += mom_f["c_pred"] / 3.0
                        vp3 += mom_f["v_pred1p"] / 3.0
                        ms3 += mom_f["mse_xp"] / 3.0
                        gp3 += gp_f / 3.0
                        cp12 += mom_f["c_pred"] / 12.0
                        vp12 += mom_f["v_pred1p"] / 12.0
                        ms12 += mom_f["mse_xp"] / 12.0
                        gp12 += gp_f / 12.0

                        cur_i = len(expB_sc_r1_mats)
                        expB_sc_r1_mats.append(snap_scatter_r1(sc_f_raw))
                        expB_ta_mats.append(pm_f)
                        idx3.append(cur_i)
                        idx12.append(cur_i)

                    pm_arm = f"{d_s}:{sub_b}:{m}"
                    expB_slices[("single_fit_metric_mean", pm_arm)] = idx3
                    c_pred_B[("single_fit_metric_mean", pm_arm)][eids] = cp3
                    v_pred_B[("single_fit_metric_mean", pm_arm)][eids] = vp3
                    mse_xp_B[("single_fit_metric_mean", pm_arm)][eids] = ms3
                    gp_split_B[("single_fit_metric_mean", pm_arm)][eids] = gp3
                    ta_pt_by_fold_B[(fold, "single_fit_metric_mean")][pm_arm] = float(np.mean(ta_pts3))
                    if fold == "F1":
                        sw_diffs_B[("single_fit_metric_mean", pm_arm)] = np.mean(sw3, axis=0)

                    # seed3_pred_ensemble (average Q across 3 seeds BEFORE clipping & scoring!)
                    q_ens3 = np.mean(q3, axis=0)
                    uv_e3 = FM.fast_unit_values(q_ens3, u, ref, tcache, rc, RM.A, RM.pds_rows)
                    pl_e3 = RM.per_line(uv_e3, u, ref)
                    pl_e3.update(record_mse_parts_per_line(np.maximum(q_ens3, 0.0)))
                    per_line_9m_B[(fold, "seed3_pred_ensemble")][pm_arm] = pl_e3

                    dcf_e3 = np.maximum(q_ens3 - b_u, -b_u)
                    rw0_e3 = dcf_e3 @ W0
                    pm_e3 = test_a_line_means(rw0_e3)
                    ta_pt_by_fold_B[(fold, "seed3_pred_ensemble")][pm_arm] = test_a_rho_from_pm(pm_e3)
                    if fold == "F1":
                        sw_diffs_B[("seed3_pred_ensemble", pm_arm)] = eval_sw_diffs(rw0_e3)
                    sc_e3 = scatter(dcf_e3 @ Wf)
                    mom_e3 = entry_moments_boot(sc_e3, M_f, keep_f, W_boot)
                    _, gp_e3 = split_extreme_gaps_boot(sc_e3, M_f, keep_f, W_boot)
                    c_pred_B[("seed3_pred_ensemble", pm_arm)][eids] = mom_e3["c_pred"]
                    v_pred_B[("seed3_pred_ensemble", pm_arm)][eids] = mom_e3["v_pred1p"]
                    mse_xp_B[("seed3_pred_ensemble", pm_arm)][eids] = mom_e3["mse_xp"]
                    gp_split_B[("seed3_pred_ensemble", pm_arm)][eids] = gp_e3
                    i_e3 = len(expB_sc_r1_mats)
                    expB_sc_r1_mats.append(snap_scatter_r1(sc_e3))
                    expB_ta_mats.append(pm_e3)
                    expB_slices[("seed3_pred_ensemble", pm_arm)] = [i_e3]

                grp_arm = f"{d_s}:{sub_b}"
                expB_slices[("single_fit_metric_mean", grp_arm)] = idx12
                c_pred_B[("single_fit_metric_mean", grp_arm)][eids] = cp12
                v_pred_B[("single_fit_metric_mean", grp_arm)][eids] = vp12
                mse_xp_B[("single_fit_metric_mean", grp_arm)][eids] = ms12
                gp_split_B[("single_fit_metric_mean", grp_arm)][eids] = gp12
                ta_pt_by_fold_B[(fold, "single_fit_metric_mean")][grp_arm] = float(np.mean(ta_pts12))
                if fold == "F1":
                    sw_diffs_B[("single_fit_metric_mean", grp_arm)] = np.mean(sw12, axis=0)

                # four_model_ensemble (average Q across all 12 fits BEFORE clipping & scoring!)
                q_ens12 = np.mean(q12, axis=0)
                uv_e12 = FM.fast_unit_values(q_ens12, u, ref, tcache, rc, RM.A, RM.pds_rows)
                pl_e12 = RM.per_line(uv_e12, u, ref)
                pl_e12.update(record_mse_parts_per_line(np.maximum(q_ens12, 0.0)))
                per_line_9m_B[(fold, "four_model_ensemble")][grp_arm] = pl_e12

                dcf_e12 = np.maximum(q_ens12 - b_u, -b_u)
                rw0_e12 = dcf_e12 @ W0
                pm_e12 = test_a_line_means(rw0_e12)
                ta_pt_by_fold_B[(fold, "four_model_ensemble")][grp_arm] = test_a_rho_from_pm(pm_e12)
                if fold == "F1":
                    sw_diffs_B[("four_model_ensemble", grp_arm)] = eval_sw_diffs(rw0_e12)
                sc_e12 = scatter(dcf_e12 @ Wf)
                mom_e12 = entry_moments_boot(sc_e12, M_f, keep_f, W_boot)
                _, gp_e12 = split_extreme_gaps_boot(sc_e12, M_f, keep_f, W_boot)
                c_pred_B[("four_model_ensemble", grp_arm)][eids] = mom_e12["c_pred"]
                v_pred_B[("four_model_ensemble", grp_arm)][eids] = mom_e12["v_pred1p"]
                mse_xp_B[("four_model_ensemble", grp_arm)][eids] = mom_e12["mse_xp"]
                gp_split_B[("four_model_ensemble", grp_arm)][eids] = gp_e12
                i_e12 = len(expB_sc_r1_mats)
                expB_sc_r1_mats.append(snap_scatter_r1(sc_e12))
                expB_ta_mats.append(pm_e12)
                expB_slices[("four_model_ensemble", grp_arm)] = [i_e12]

        expB_sc_stack = np.stack(expB_sc_r1_mats, axis=1)  # (Ef, N_B_mats, 14, 2)
        expB_ta_stack = np.stack(expB_ta_mats, axis=0)     # (N_B_mats, 14, 2)
        n_B_mats = expB_sc_stack.shape[1]

        # Point R1 rho & point tail-risk for Exp B
        pt_rho_B_mats = np.empty((Ef, n_B_mats), dtype=np.float64)
        for bi_m in range(n_B_mats):
            pt_rho_B_mats[:, bi_m], _, _, _ = FM.r1_point_metrics_batch(expB_sc_stack[:, bi_m], M_f, keep_f, 3)
        for sb in EXPB_SCORING_BASES:
            for ai_b, an_b in enumerate(expB_arm_catalog_tahoe(sb)):
                sl_m = pt_rho_B_mats[:, expB_slices[(sb, an_b)]]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    pt_rho_B[sb][eids, ai_b] = np.nanmean(sl_m, axis=1)
        for sb_t in EXPB_TAIL_BASES:
            for ti_b, an_t in enumerate(EXPB_TAIL_ARMS):
                sl_t = pt_rho_B_mats[in2009[eids]][:, expB_slices[(sb_t, an_t)]]
                fin_t = np.isfinite(sl_t)
                pt_tail_lt0_B[sb_t][ti_b] += float(np.sum(fin_t & (sl_t < 0.0)))
                pt_tail_lt02_B[sb_t][ti_b] += float(np.sum(fin_t & (sl_t < -0.2)))
                pt_tail_cnt_B[sb_t][ti_b] += float(np.sum(fin_t))

        # Point tail-risk for Exp A
        for ei_loc in np.flatnonzero(in2009[eids]):
            eg = int(eids[ei_loc])
            p2k = int(pos2009_map[eg])
            for ti_sf, ma_i in enumerate(idx_tail_sf_A):
                vals12 = pt_rho_mod_A[eg, ma_i].ravel()
                pt_tail_sf_A[ti_sf, p2k] = vals12
                pt_tail_4m_A[ti_sf, p2k] = float(np.nanmean(vals12))
            for ti_d, an_d in enumerate(tail_arms_det_A):
                pt_tail_det_A[ti_d, p2k] = pt_det_A[eg, det_rank_labels_A.index(an_d), 0]

        # ------------------------------------------------------------------
        # 3) R1 Rankings + Tail-Risk + Test A Paired 14-Line Bootstrap (`B = 5,000`)
        # ------------------------------------------------------------------
        Cf = MS.make_boot_counts(14, BOOT_R1_B, [BOOT_R1_SEED, fi])

        # 3a) Test A paired 14-line bootstrap (Exp A + Exp B simultaneously)
        keep_ta = np.ones(14, dtype=bool)
        w1_ta = Cf
        tot_ta = w1_ta.sum(axis=1)
        vx_nt_ta = (tot_ta ** 3 - np.sum(w1_ta ** 3, axis=1)) / 3.0
        Sm6_ta = np.sign(M_pool[None, :, 0] - M_pool[:, None, 0])
        Sm14_ta = np.sign(M_pool[None, :, 1] - M_pool[:, None, 1])
        dy6_ta = Cf @ Sm6_ta
        dy14_ta = Cf @ Sm14_ta
        vy6_ta = np.sum(w1_ta * dy6_ta * dy6_ta, axis=1)
        vy14_ta = np.sum(w1_ta * dy14_ta * dy14_ta, axis=1)

        n_mod_rows = n_ma_A * 12
        X6_ta = np.vstack([ta_pm_mod_A[:, :, :, :, 0].reshape(n_mod_rows, 14), ta_pm_det_A[:, :, 0], expB_ta_stack[:, :, 0]])
        X14_ta = np.vstack([ta_pm_mod_A[:, :, :, :, 1].reshape(n_mod_rows, 14), ta_pm_det_A[:, :, 1], expB_ta_stack[:, :, 1]])
        rxp_ta = 0.5 * (
            fast_spearman_vs_y_tol(X6_ta, dy14_ta, vy14_ta, keep_ta, Cf, w1_ta, tot_ta, vx_nt_ta)
            + fast_spearman_vs_y_tol(X14_ta, dy6_ta, vy6_ta, keep_ta, Cf, w1_ta, tot_ta, vx_nt_ta)
        )

        mod_ta_b = rxp_ta[:, :n_mod_rows].reshape(BOOT_R1_B, n_ma_A, 4, 3)
        for ma_i, g_key in enumerate(mod_arm_labels_A):
            ta_pt_by_fold_A[fold][g_key] = float(np.mean(ta_pt_mod_A[ma_i]))
            m12_ta = mod_ta_b[:, ma_i].reshape(BOOT_R1_B, 12)
            fm = np.isfinite(m12_ta)
            cnt = fm.sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                ta_boot_by_fold_A[fold][g_key] = np.where(cnt > 0, np.where(fm, m12_ta, 0.0).sum(axis=1) / cnt, np.nan)
        for d_s in ("Orig", "IR"):
            ma_i = mod_arm_labels_A.index(f"{d_s}:unified")
            for mi, m in enumerate(MODELS_TAHOE):
                p_key = f"{d_s}:unified:{m}"
                ta_pt_by_fold_A[fold][p_key] = float(np.mean(ta_pt_mod_A[ma_i, mi]))
                m3_ta = mod_ta_b[:, ma_i, mi, :]
                fm = np.isfinite(m3_ta)
                cnt = fm.sum(axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    ta_boot_by_fold_A[fold][p_key] = np.where(cnt > 0, np.where(fm, m3_ta, 0.0).sum(axis=1) / cnt, np.nan)
        for di_a, aname in enumerate(DET_ARMS_A):
            ta_boot_by_fold_A[fold][aname] = rxp_ta[:, n_mod_rows + di_a]

        off_B_ta = n_mod_rows + len(DET_ARMS_A)
        rxp_ta_B = rxp_ta[:, off_B_ta:]
        for sb in EXPB_SCORING_BASES:
            for an_b in expB_arm_catalog_tahoe(sb):
                sl_ta = rxp_ta_B[:, expB_slices[(sb, an_b)]]
                fm = np.isfinite(sl_ta)
                cnt = fm.sum(axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    ta_boot_by_fold_B[(fold, sb)][an_b] = np.where(cnt > 0, np.where(fm, sl_ta, 0.0).sum(axis=1) / cnt, np.nan)

        # 3b) R1 Hallmark rankings + Tail-risk paired 14-line bootstrap (Exp A + Exp B simultaneously)
        We_f = w_entry_gl[:, eids]
        Wd_f = w_drug_gl[:, eids]
        We_f_B = We_f[EXPB_R1_STRATA_IDX]
        Wd_f_B = Wd_f[EXPB_R1_STRATA_IDX]
        in2009_f = in2009[eids]
        idx_ou = mod_arm_labels_A.index("Orig:unified")
        idx_iu = mod_arm_labels_A.index("IR:unified")
        det_tail_indices = [DET_ARMS_A.index(a) for a in tail_arms_det_A if a in DET_ARMS_A]

        CHUNK = 64
        for c0 in range(0, Ef, CHUNK):
            c1 = min(c0 + CHUNK, Ef)
            cm = c1 - c0
            bv_A = np.empty((cm, n_rb_A, BOOT_R1_B), dtype=np.float64)
            bf_A = np.empty((cm, n_rb_A, BOOT_R1_B), dtype=np.float64)
            bv_B = {sb: np.empty((cm, len(expB_arm_catalog_tahoe(sb)), BOOT_R1_B)) for sb in EXPB_SCORING_BASES}
            bf_B = {sb: np.empty((cm, len(expB_arm_catalog_tahoe(sb)), BOOT_R1_B)) for sb in EXPB_SCORING_BASES}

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
                dy6 = Cf @ Sm6
                dy14 = Cf @ Sm14
                vy6 = np.sum(w1 * dy6 * dy6, axis=1)
                vy14 = np.sum(w1 * dy14 * dy14, axis=1)

                X6 = np.vstack(
                    [
                        P_mod_f_A[ei, :, :, :, :, 0].reshape(n_mod_rows, 14),
                        det_sc_r1_A[ei, :, :, 0],
                        P_inp_f[ei, :, 0][None, :],
                        -P_inp_f[ei, :, 0][None, :],
                        expB_sc_stack[ei, :, :, 0],
                    ]
                )
                X14 = np.vstack(
                    [
                        P_mod_f_A[ei, :, :, :, :, 1].reshape(n_mod_rows, 14),
                        det_sc_r1_A[ei, :, :, 1],
                        P_inp_f[ei, :, 1][None, :],
                        -P_inp_f[ei, :, 1][None, :],
                        expB_sc_stack[ei, :, :, 1],
                    ]
                )
                rxp = 0.5 * (
                    fast_spearman_vs_y_tol(X6, dy14, vy14, kp, Cf, w1, tot, vx_nt)
                    + fast_spearman_vs_y_tol(X14, dy6, vy6, kp, Cf, w1, tot, vx_nt)
                )

                mod_all = rxp[:, :n_mod_rows].reshape(BOOT_R1_B, n_ma_A, 4, 3)
                mod_12 = mod_all.reshape(BOOT_R1_B, n_ma_A, 12)
                fm12 = np.isfinite(mod_12)
                c12 = fm12.sum(axis=2)
                with np.errstate(invalid="ignore", divide="ignore"):
                    mm12 = np.where(c12 > 0, np.where(fm12, mod_12, 0.0).sum(axis=2) / c12, np.nan)

                pm_sub = np.concatenate([mod_all[:, idx_ou], mod_all[:, idx_iu]], axis=1)
                fm3 = np.isfinite(pm_sub)
                c3 = fm3.sum(axis=2)
                with np.errstate(invalid="ignore", divide="ignore"):
                    mm_pm = np.where(c3 > 0, np.where(fm3, pm_sub, 0.0).sum(axis=2) / c3, np.nan)

                det_part = rxp[:, n_mod_rows : n_mod_rows + len(DET_ARMS_A)]
                pos_ib = n_mod_rows + len(DET_ARMS_A)
                neg_ib = pos_ib + 1
                col_s = pos_ib if sgn_s_f[ei] > 0 else neg_ib
                col_x = pos_ib if sgn_x_f[ei] > 0 else neg_ib
                all_m_A = np.column_stack([mm12, det_part, rxp[:, col_s], rxp[:, col_x], rxp[:, pos_ib], mm_pm]).T
                ok_A = np.isfinite(all_m_A)
                bv_A[loc] = np.where(ok_A, all_m_A, 0.0)
                bf_A[loc] = ok_A.astype(np.float64)

                rxp_B = rxp[:, neg_ib + 1 :]  # (BOOT_R1_B, n_B_mats)
                for sb in EXPB_SCORING_BASES:
                    cols_b = []
                    for an_b in expB_arm_catalog_tahoe(sb):
                        sl_b = rxp_B[:, expB_slices[(sb, an_b)]]
                        fb_s = np.isfinite(sl_b)
                        cb_s = fb_s.sum(axis=1)
                        with np.errstate(invalid="ignore", divide="ignore"):
                            cols_b.append(np.where(cb_s > 0, np.where(fb_s, sl_b, 0.0).sum(axis=1) / cb_s, np.nan))
                    mat_sb = np.stack(cols_b, axis=0)
                    ok_b = np.isfinite(mat_sb)
                    bv_B[sb][loc] = np.where(ok_b, mat_sb, 0.0)
                    bf_B[sb][loc] = ok_b.astype(np.float64)

                if in2009_f[ei]:
                    p2k = int(pos2009_map[eids[ei]])
                    sf_sub = mod_12[:TAIL_B, idx_tail_sf_A, :]
                    f_sf = np.isfinite(sf_sub)
                    tail_lt0_sf_A += np.sum(f_sf & (sf_sub < 0.0), axis=2).T
                    tail_lt02_sf_A += np.sum(f_sf & (sf_sub < -0.2), axis=2).T
                    tail_cnt_sf_A += np.sum(f_sf, axis=2).T
                    tail_buf_sf_A[:, p2k, :, :] = sf_sub.transpose(1, 2, 0)

                    m4_sub = mm12[:TAIL_B, idx_tail_sf_A]
                    f_m4 = np.isfinite(m4_sub)
                    tail_lt0_4m_A += (f_m4 & (m4_sub < 0.0)).T.astype(np.float64)
                    tail_lt02_4m_A += (f_m4 & (m4_sub < -0.2)).T.astype(np.float64)
                    tail_cnt_4m_A += f_m4.T.astype(np.float64)
                    tail_buf_4m_A[:, p2k, :] = m4_sub.T

                    det_t = np.column_stack(
                        [det_part[:TAIL_B, idx_dt] for idx_dt in det_tail_indices]
                        + [rxp[:TAIL_B, col_s], rxp[:TAIL_B, col_x]]
                    )
                    f_dt = np.isfinite(det_t)
                    tail_lt0_det_A += (f_dt & (det_t < 0.0)).T.astype(np.float64)
                    tail_lt02_det_A += (f_dt & (det_t < -0.2)).T.astype(np.float64)
                    tail_cnt_det_A += f_dt.T.astype(np.float64)
                    tail_buf_det_A[:, p2k, :] = det_t.T

                    for sb_t in EXPB_TAIL_BASES:
                        for ti_b, an_t in enumerate(EXPB_TAIL_ARMS):
                            sl_tb = rxp_B[:TAIL_B, expB_slices[(sb_t, an_t)]]
                            f_tb = np.isfinite(sl_tb)
                            tail_lt0_B[sb_t][ti_b] += np.sum(f_tb & (sl_tb < 0.0), axis=1)
                            tail_lt02_B[sb_t][ti_b] += np.sum(f_tb & (sl_tb < -0.2), axis=1)
                            tail_cnt_B[sb_t][ti_b] += np.sum(f_tb, axis=1)

            acc_e_sum_A += np.einsum("se,eab->sab", We_f[:, c0:c1], bv_A)
            acc_e_cnt_A += np.einsum("se,eab->sab", We_f[:, c0:c1], bf_A)
            acc_d_sum_A += np.einsum("se,eab->sab", Wd_f[:, c0:c1], bv_A)
            acc_d_cnt_A += np.einsum("se,eab->sab", Wd_f[:, c0:c1], bf_A)
            for sb in EXPB_SCORING_BASES:
                acc_e_sum_B[sb] += np.einsum("se,eab->sab", We_f_B[:, c0:c1], bv_B[sb])
                acc_e_cnt_B[sb] += np.einsum("se,eab->sab", We_f_B[:, c0:c1], bf_B[sb])
                acc_d_sum_B[sb] += np.einsum("se,eab->sab", Wd_f_B[:, c0:c1], bv_B[sb])
                acc_d_cnt_B[sb] += np.einsum("se,eab->sab", Wd_f_B[:, c0:c1], bf_B[sb])

        print(f"  [Tahoe Step-Further {fold}] done in {time.monotonic()-tf:.1f}s (RSS {rss_mb():.0f} MB)", flush=True)
        del P_mod_f_A, det_sc_r1_A, Q_B_fits, expB_sc_stack, expB_sc_r1_mats
        trim_mem()

    # Verify 0 CML / leukemia / hematopoietic lines across all 42 active Tahoe cell lines!
    assert len(all_active_tahoe_lines) == 42
    sub_ln_42 = line_names_df[line_names_df["Cell_ID_Cellosaur"].isin(all_active_tahoe_lines)]
    assert len(sub_ln_42) == 42
    forbidden_tokens = ("K562", "KU812", "KCL22", "LAMA84", "CML", "LEUKEMIA", "LYMPHOMA", "MYELOMA", "HEMATOPOIETIC")
    for col_c in ("Cell_ID_Cellosaur", "cell_name", "Organ"):
        hits = [v for v in sub_ln_42[col_c].astype(str) if any(tok in v.upper() for tok in forbidden_tokens)]
        assert len(hits) == 0, f"Forbidden CML/hematopoietic token in Tahoe LINE_NAMES ({col_c}): {hits}"
    checks["zero_cml_lines_in_tahoe_42"] = True

    # ==========================================================================
    # SAVE DIAGNOSTICS CSVs (#1 & #10)
    # ==========================================================================
    df_diag_A = pd.DataFrame(expA_diag_rows)
    sum_A = {
        "fold": "3fold_summary",
        "n_train_lines": int(df_diag_A["n_train_lines"].mean()),
        "n_heldout_lines": int(df_diag_A["n_heldout_lines"].sum()),
        "kappa_fold": float(df_diag_A["kappa_fold"].mean()),
        "n_train_organs": int(df_diag_A["n_train_organs"].max()),
        "lolo_organ_acc_num": int(df_diag_A["lolo_organ_acc_num"].sum()),
        "lolo_organ_acc_den": int(df_diag_A["lolo_organ_acc_den"].sum()),
        "lolo_organ_acc": float(df_diag_A["lolo_organ_acc_num"].sum() / df_diag_A["lolo_organ_acc_den"].sum()),
        "heldout_organ_acc_num": int(df_diag_A["heldout_organ_acc_num"].sum()),
        "heldout_organ_acc_den": int(df_diag_A["heldout_organ_acc_den"].sum()),
        "heldout_organ_acc": float(df_diag_A["heldout_organ_acc_num"].sum() / df_diag_A["heldout_organ_acc_den"].sum()),
        "n_unseen_organ_heldout_units": int(df_diag_A["n_unseen_organ_heldout_units"].sum()),
        "tau_organ_known": np.nan,
        "tau_organ_inferred": np.nan,
        "pen_organ_soft": np.nan,
        "tau_organ_soft": np.nan,
        "alpha_ridge_dc": np.nan,
        "lolo_r2_ridge_dc": float(df_diag_A["lolo_r2_ridge_dc"].mean()),
        "n_finite_perdrug": int(df_diag_A["n_finite_perdrug"].mean()),
        "alpha_ridge_dc_perdrug_median": np.nan,
        "a2_reader_alpha_Mean": float(df_diag_A["a2_reader_alpha_Mean"].mean()),
        "a2_reader_alpha_Var": float(df_diag_A["a2_reader_alpha_Var"].mean()),
        "a2_reader_alpha_Cells": float(df_diag_A["a2_reader_alpha_Cells"].mean()),
        "offset_align_max_resid": float(df_diag_A["offset_align_max_resid"].max()),
    }
    pd.concat([df_diag_A, pd.DataFrame([sum_A])], ignore_index=True).to_csv(
        res_dir / "expA_tahoe_organ_and_ridge_diagnostics.csv", index=False
    )
    pd.DataFrame(expB_diag_rows).to_csv(res_dir / "expB_tahoe_calibration_diagnostics.csv", index=False)

    # ==========================================================================
    # DOMAIN 1: 9-METRICS + COMMON/CONTRAST + 4-PART MSE (`B = 10,000`)
    # ==========================================================================
    K_f = {
        fold: np.stack(
            [
                np.bincount(p, minlength=14)
                for p in np.random.default_rng(np.random.SeedSequence([BOOT_9M_SEED, fi])).integers(0, 14, size=(BOOT_9M_B, 14))
            ]
        ).astype(np.float64)
        for fi, fold in enumerate(FOLDS_TAHOE)
    }
    FOUR_PART_COLS = ["mse_part_common", "mse_part_drug", "mse_part_drug_plate", "mse_part_interaction"]
    ALL_M9_COLS = list(T9M.METRICS) + ["mse_common", "mse_contrast"] + FOUR_PART_COLS
    MSE_METRIC_SET = {"mse", "mse_common", "mse_contrast"} | set(FOUR_PART_COLS)

    mse_da_3f = float(np.mean([float(ref_folds.loc[(f, "design_aware_baseline"), "mse"]) for f in FOLDS_TAHOE]))
    mse_pl_3f = float(np.mean([float(ref_folds.loc[(f, "plain_baseline"), "mse"]) for f in FOLDS_TAHOE]))

    def boot_curve_9m_A(fold: str, arm_spec: str, metric: str) -> tuple[float, np.ndarray]:
        Kf = K_f[fold]
        if arm_spec in DET_ARMS_A:
            num, den = per_line_9m_A[fold][arm_spec][metric]
            return float(num.sum() / den.sum()), (Kf @ num) / (Kf @ den)
        parts = arm_spec.split(":")
        d_s, sub_a = parts[0], parts[1]
        mods = [parts[2]] if len(parts) == 3 else list(MODELS_TAHOE)
        pts_l, b_l = [], []
        for m in mods:
            for s in SEEDS_STR:
                num, den = per_line_9m_A[fold][f"{d_s}:{sub_a}:{m}:{s}"][metric]
                pts_l.append(float(num.sum() / den.sum()))
                b_l.append((Kf @ num) / (Kf @ den))
        return float(np.mean(pts_l)), np.mean(b_l, axis=0)

    eval_specs_9m_A = DET_ARMS_A + mod_arm_labels_A + per_mod_uni_labels_A
    level_9m_rows_A = []
    curves_9m_A: dict[tuple[str, str], tuple[float, np.ndarray]] = {}
    for spec in eval_specs_9m_A:
        row = {"arm_spec": spec}
        for m in ALL_M9_COLS:
            f_pts, f_bs = zip(*(boot_curve_9m_A(f, spec, m) for f in FOLDS_TAHOE))
            pt_3f = float(np.mean(f_pts))
            b_3f = np.mean(f_bs, axis=0)
            curves_9m_A[(spec, m)] = (pt_3f, b_3f)
            row[m] = pt_3f
            row[f"{m}_ci95_lo"] = float(np.quantile(b_3f, 0.025))
            row[f"{m}_ci95_hi"] = float(np.quantile(b_3f, 0.975))
        s4 = sum(row[c] for c in FOUR_PART_COLS)
        assert abs(s4 - row["mse"]) <= 1e-12
        row["mse_pct_da"] = 100.0 * row["mse"] / mse_da_3f
        row["mse_pct_plain"] = 100.0 * row["mse"] / mse_pl_3f
        row["common_pct_da"] = 100.0 * row["mse_common"] / mse_da_3f
        row["contrast_pct_da"] = 100.0 * row["mse_contrast"] / mse_da_3f
        row["part_drug_pct_da"] = 100.0 * row["mse_part_drug"] / mse_da_3f
        row["part_drug_plate_pct_da"] = 100.0 * row["mse_part_drug_plate"] / mse_da_3f
        row["part_interaction_pct_da"] = 100.0 * row["mse_part_interaction"] / mse_da_3f
        level_9m_rows_A.append(row)
    df_9m_lvl_A = pd.DataFrame(level_9m_rows_A)
    df_9m_lvl_A.to_csv(res_dir / "expA_tahoe_9metric_levels.csv", index=False)

    contrast_pairs_9m_A = (
        [
            ("Plate+unified", "Pooled+unified"),
            ("Organ_unshrunk+Plate+unified", "Plate+unified"),
            ("Organ+Plate+unified", "Plate+unified"),
            ("Organ_inferred+Plate+unified", "Plate+unified"),
            ("Organ_soft+Plate+unified", "Plate+unified"),
            ("Organ_soft+Plate+unified", "Organ_inferred+Plate+unified"),
            ("LinearRidge_Mean_DC+Plate+unified", "Plate+unified"),
            ("LinearRidge_Mean_DC+Plate+unified", "Organ+Plate+unified"),
            ("LinearRidge_Mean_DC+Plate+unified", "Organ_soft+Plate+unified"),
            ("LinearRidge_Mean_DC_perdrug+Plate+unified", "LinearRidge_Mean_DC+Plate+unified"),
            ("LinearRidge_Mean+Plate+unified", "Plate+unified"),
            ("LinearRidge_Var+Plate+unified", "LinearRidge_Mean+Plate+unified"),
            ("LinearRidge_Cells+Plate+unified", "LinearRidge_Mean+Plate+unified"),
            ("LinearRidge_Cells+Plate+unified", "Plate+unified"),
            ("IR:unified", "Pooled+unified"),
            ("Orig:unified", "Pooled+unified"),
            ("IR:unified", "Plate+unified"),
            ("Orig:unified", "Plate+unified"),
            ("IR:unified", "Organ+Plate+unified"),
            ("Orig:unified", "Organ+Plate+unified"),
            ("IR:unified", "Organ_soft+Plate+unified"),
            ("IR:unified", "LinearRidge_Mean_DC+Plate+unified"),
            ("Orig:unified", "LinearRidge_Mean_DC+Plate+unified"),
            ("IR:unified", "LinearRidge_Cells+Plate+unified"),
            ("Orig:unified", "LinearRidge_Cells+Plate+unified"),
        ]
        + [
            (f"{d}:unified:{m}", base_r)
            for d in ("Orig", "IR")
            for m in MODELS_TAHOE
            for base_r in ("Plate+unified", "Organ+Plate+unified", "LinearRidge_Mean_DC+Plate+unified")
        ]
    )
    delta_9m_rows_A = []
    for a1, a2 in contrast_pairs_9m_A:
        for m in ALL_M9_COLS:
            p1, b1 = curves_9m_A[(a1, m)]
            p2, b2 = curves_9m_A[(a2, m)]
            d_pt, d_b = p1 - p2, b1 - b2
            lo, hi = float(np.quantile(d_b, 0.025)), float(np.quantile(d_b, 0.975))
            rec = {
                "contrast": f"{a1} - {a2}",
                "arm_1": a1,
                "arm_2": a2,
                "metric": m,
                "arm_1_val": p1,
                "arm_2_val": p2,
                "delta": d_pt,
                "ci95_lo": lo,
                "ci95_hi": hi,
                "delta_pp_of_plate_base": 100.0 * d_pt / mse_da_3f if m in MSE_METRIC_SET else np.nan,
                "ci95_lo_pp_of_plate_base": float(np.quantile(100.0 * d_b / mse_da_3f, 0.025)) if m in MSE_METRIC_SET else np.nan,
                "ci95_hi_pp_of_plate_base": float(np.quantile(100.0 * d_b / mse_da_3f, 0.975)) if m in MSE_METRIC_SET else np.nan,
                "delta_pp_of_plain": 100.0 * d_pt / mse_pl_3f if m in MSE_METRIC_SET else np.nan,
                "ci95_excludes_0": bool(lo > 0.0 or hi < 0.0),
            }
            delta_9m_rows_A.append(rec)
    pd.DataFrame(delta_9m_rows_A).to_csv(res_dir / "expA_tahoe_9metric_paired_deltas.csv", index=False)

    # Exp B 9-metric + 4-part levels & strictly matched-basis paired deltas (#11, #12)
    def regime_of_expB_tahoe(arm_s: str) -> str:
        if arm_s in ("Plate+unified", "LinearRidge_Mean_DC+Plate+unified"):
            return "single_context_inductive"
        return EXPB_REGIME_OF[arm_s.split(":")[1]]

    def boot_curve_9m_B(fold: str, sb: str, arm_spec: str, metric: str) -> tuple[float, np.ndarray]:
        Kf = K_f[fold]
        if arm_spec in ("Plate+unified", "LinearRidge_Mean_DC+Plate+unified") or sb in ("seed3_pred_ensemble", "four_model_ensemble"):
            num, den = per_line_9m_B[(fold, sb)][arm_spec][metric]
            return float(num.sum() / den.sum()), (Kf @ num) / (Kf @ den)
        parts = arm_spec.split(":")
        d_s, sub_b = parts[0], parts[1]
        mods = [parts[2]] if len(parts) == 3 else list(MODELS_TAHOE)
        pts_l, b_l = [], []
        for m in mods:
            for s in SEEDS_STR:
                num, den = per_line_9m_B[(fold, "single_fit_metric_mean")][f"{d_s}:{sub_b}:{m}:{s}"][metric]
                pts_l.append(float(num.sum() / den.sum()))
                b_l.append((Kf @ num) / (Kf @ den))
        return float(np.mean(pts_l)), np.mean(b_l, axis=0)

    lvl_9m_B_rows = []
    del_9m_B_rows = []
    curves_9m_B: dict[tuple[str, str, str], tuple[float, np.ndarray]] = {}
    for sb in EXPB_SCORING_BASES:
        arms_b = expB_arm_catalog_tahoe(sb)
        for spec in arms_b:
            row_b = {"inference_regime": regime_of_expB_tahoe(spec), "scoring_basis": sb, "arm_spec": spec}
            for m in ALL_M9_COLS:
                f_pts, f_bs = zip(*(boot_curve_9m_B(f, sb, spec, m) for f in FOLDS_TAHOE))
                pt_3f = float(np.mean(f_pts))
                b_3f = np.mean(f_bs, axis=0)
                curves_9m_B[(sb, spec, m)] = (pt_3f, b_3f)
                row_b[m] = pt_3f
                row_b[f"{m}_ci95_lo"] = float(np.quantile(b_3f, 0.025))
                row_b[f"{m}_ci95_hi"] = float(np.quantile(b_3f, 0.975))
            s4_b = sum(row_b[c] for c in FOUR_PART_COLS)
            assert abs(s4_b - row_b["mse"]) <= 1e-12
            row_b["mse_pct_da"] = 100.0 * row_b["mse"] / mse_da_3f
            row_b["contrast_pct_da"] = 100.0 * row_b["mse_contrast"] / mse_da_3f
            lvl_9m_B_rows.append(row_b)

        pairs_b = []
        if sb in ("single_fit_metric_mean", "four_model_ensemble"):
            for d_s in ("Orig", "IR"):
                for sub_b in EXPB_SUB_ARMS:
                    pairs_b.append((f"{d_s}:{sub_b}", "Plate+unified"))
                    pairs_b.append((f"{d_s}:{sub_b}", "LinearRidge_Mean_DC+Plate+unified"))
                    if sub_b != "unified":
                        pairs_b.append((f"{d_s}:{sub_b}", f"{d_s}:unified"))
                pairs_b.append((f"{d_s}:B2_shrunk", f"{d_s}:B1_debiased"))
                pairs_b.append((f"{d_s}:B2_demem", f"{d_s}:B2_shrunk"))
        if sb in ("single_fit_metric_mean", "seed3_pred_ensemble"):
            for d_s in ("Orig", "IR"):
                for m in MODELS_TAHOE:
                    for sub_b in EXPB_SUB_ARMS:
                        pairs_b.append((f"{d_s}:{sub_b}:{m}", "Plate+unified"))
                        pairs_b.append((f"{d_s}:{sub_b}:{m}", "LinearRidge_Mean_DC+Plate+unified"))
                        if sub_b != "unified":
                            pairs_b.append((f"{d_s}:{sub_b}:{m}", f"{d_s}:unified:{m}"))

        for a1, a2 in pairs_b:
            c_reg = (
                "multi_context_unlabeled_cohort"
                if "multi_context_unlabeled_cohort" in (regime_of_expB_tahoe(a1), regime_of_expB_tahoe(a2))
                else "single_context_inductive"
            )
            for m in ALL_M9_COLS:
                p1, b1 = curves_9m_B[(sb, a1, m)]
                p2, b2 = curves_9m_B[(sb, a2, m)]
                d_pt, d_b = p1 - p2, b1 - b2
                lo, hi = float(np.quantile(d_b, 0.025)), float(np.quantile(d_b, 0.975))
                del_9m_B_rows.append(
                    {
                        "inference_regime": c_reg,
                        "scoring_basis": sb,
                        "contrast": f"{a1} - {a2}",
                        "arm_1": a1,
                        "arm_2": a2,
                        "metric": m,
                        "arm_1_val": p1,
                        "arm_2_val": p2,
                        "delta": d_pt,
                        "delta_pp_of_plate_base": 100.0 * d_pt / mse_da_3f if m in MSE_METRIC_SET else np.nan,
                        "ci95_lo": lo,
                        "ci95_hi": hi,
                        "ci95_excludes_0": bool(lo > 0.0 or hi < 0.0),
                    }
                )
    pd.DataFrame(lvl_9m_B_rows).to_csv(res_dir / "expB_tahoe_9metric_4part_levels.csv", index=False)
    pd.DataFrame(del_9m_B_rows).to_csv(res_dir / "expB_tahoe_9metric_4part_paired_deltas.csv", index=False)

    # ==========================================================================
    # DOMAIN 2: R1 HALLMARK RANKINGS (`25` STRATA x `{ENTRY, DRUG}`, `B = 5,000`)
    # ==========================================================================
    with np.errstate(invalid="ignore", divide="ignore"):
        boot_e_A = np.where(acc_e_cnt_A > 0, acc_e_sum_A / acc_e_cnt_A, np.nan)
        boot_d_A = np.where(acc_d_cnt_A > 0, acc_d_sum_A / acc_d_cnt_A, np.nan)

    pt_rho_all_A = np.full((E_tot, n_rb_A), np.nan, dtype=np.float64)
    pt_t3_all_A = np.full((E_tot, n_rb_A), np.nan, dtype=np.float64)
    pt_b3_all_A = np.full((E_tot, n_rb_A), np.nan, dtype=np.float64)
    pt_cf_all_A = np.full((E_tot, n_rb_A), np.nan, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pt_rho_all_A[:, :n_ma_A] = np.nanmean(pt_rho_mod_A.reshape(E_tot, n_ma_A, 12), axis=2)
        pt_t3_all_A[:, :n_ma_A] = np.nanmean(pt_t3_mod_A.reshape(E_tot, n_ma_A, 12), axis=2)
        pt_b3_all_A[:, :n_ma_A] = np.nanmean(pt_b3_mod_A.reshape(E_tot, n_ma_A, 12), axis=2)
        pt_cf_all_A[:, :n_ma_A] = np.nanmean(pt_cf_mod_A.reshape(E_tot, n_ma_A, 12), axis=2)
        off_d = n_ma_A
        nd = len(det_rank_labels_A)
        pt_rho_all_A[:, off_d : off_d + nd] = pt_det_A[:, :, 0]
        pt_t3_all_A[:, off_d : off_d + nd] = pt_det_A[:, :, 1]
        pt_b3_all_A[:, off_d : off_d + nd] = pt_det_A[:, :, 2]
        pt_cf_all_A[:, off_d : off_d + nd] = pt_det_A[:, :, 3]
        off_pm = off_d + nd
        for di_u, d_s in enumerate(("Orig", "IR")):
            ma_i = mod_arm_labels_A.index(f"{d_s}:unified")
            for mi in range(4):
                col = off_pm + di_u * 4 + mi
                pt_rho_all_A[:, col] = np.nanmean(pt_rho_mod_A[:, ma_i, mi, :], axis=1)
                pt_t3_all_A[:, col] = np.nanmean(pt_t3_mod_A[:, ma_i, mi, :], axis=1)
                pt_b3_all_A[:, col] = np.nanmean(pt_b3_mod_A[:, ma_i, mi, :], axis=1)
                pt_cf_all_A[:, col] = np.nanmean(pt_cf_mod_A[:, ma_i, mi, :], axis=1)

    r1_pairs_A = [
        ("Plate+unified", "Pooled+unified"),
        ("Organ_unshrunk+Plate+unified", "Plate+unified"),
        ("Organ+Plate+unified", "Plate+unified"),
        ("Organ_inferred+Plate+unified", "Plate+unified"),
        ("Organ_soft+Plate+unified", "Plate+unified"),
        ("Organ_soft+Plate+unified", "Organ_inferred+Plate+unified"),
        ("LinearRidge_Mean_DC+Plate+unified", "Plate+unified"),
        ("LinearRidge_Mean_DC+Plate+unified", "Organ+Plate+unified"),
        ("LinearRidge_Mean_DC+Plate+unified", "Organ_soft+Plate+unified"),
        ("LinearRidge_Mean+Plate+unified", "Plate+unified"),
        ("LinearRidge_Var+Plate+unified", "LinearRidge_Mean+Plate+unified"),
        ("LinearRidge_Cells+Plate+unified", "LinearRidge_Mean+Plate+unified"),
        ("LinearRidge_Cells+Plate+unified", "Plate+unified"),
        ("IR:unified", "Pooled+unified"),
        ("Orig:unified", "Pooled+unified"),
        ("IR:unified", "Plate+unified"),
        ("Orig:unified", "Plate+unified"),
        ("IR:unified", "Organ+Plate+unified"),
        ("Orig:unified", "Organ+Plate+unified"),
        ("IR:unified", "Organ_soft+Plate+unified"),
        ("IR:unified", "LinearRidge_Mean_DC+Plate+unified"),
        ("Orig:unified", "LinearRidge_Mean_DC+Plate+unified"),
        ("IR:unified", "LinearRidge_Cells+Plate+unified"),
        ("Orig:unified", "LinearRidge_Cells+Plate+unified"),
    ] + [
        (f"{d}:unified:{m}", base_r)
        for d in ("Orig", "IR")
        for m in MODELS_TAHOE
        for base_r in ("Plate+unified", "Organ+Plate+unified", "LinearRidge_Mean_DC+Plate+unified")
    ]

    r1_level_rows_A, r1_delta_rows_A = [], []
    r1_curves_A: dict[tuple[str, str, str], tuple[float, np.ndarray]] = {}
    for si, (sname, mk) in enumerate(r1_strata):
        n_ent = int(mk.sum())
        for wt_name, w_vec, boot_arr in (("entry", w_entry_gl[si], boot_e_A[si]), ("drug", w_drug_gl[si], boot_d_A[si])):
            for ai, aname in enumerate(boot_rank_names_A):
                ok = mk & np.isfinite(pt_rho_all_A[:, ai])
                ws = float(w_vec[ok].sum())
                rho_pt = float((w_vec[ok] @ pt_rho_all_A[ok, ai]) / ws) if ws > 0 else np.nan
                ok_t = mk & np.isfinite(pt_t3_all_A[:, ai])
                t3_pt = float((w_vec[ok_t] @ pt_t3_all_A[ok_t, ai]) / w_vec[ok_t].sum()) if ok_t.any() else np.nan
                b3_pt = float((w_vec[ok_t] @ pt_b3_all_A[ok_t, ai]) / w_vec[ok_t].sum()) if ok_t.any() else np.nan
                ok_c = mk & np.isfinite(pt_cf_all_A[:, ai])
                cf_pt = float((w_vec[ok_c] @ pt_cf_all_A[ok_c, ai]) / w_vec[ok_c].sum()) if ok_c.any() else np.nan
                bv_a = boot_arr[ai]
                lo, hi = ci95_from_boot(bv_a, min_finite=1)
                r1_curves_A[(sname, wt_name, aname)] = (rho_pt, bv_a)
                r1_level_rows_A.append(
                    {
                        "stratum": sname,
                        "n_entries": n_ent,
                        "weighting": wt_name,
                        "arm": aname,
                        "n_finite": int(ok.sum()),
                        "rho": rho_pt,
                        "rho_ci95_lo": lo,
                        "rho_ci95_hi": hi,
                        "top3": t3_pt,
                        "bot3": b3_pt,
                        "concordant": cf_pt,
                    }
                )
            for a1, a2 in r1_pairs_A:
                i1, i2 = boot_rank_names_A.index(a1), boot_rank_names_A.index(a2)
                pok = mk & np.isfinite(pt_rho_all_A[:, i1]) & np.isfinite(pt_rho_all_A[:, i2])
                ws = float(w_vec[pok].sum())
                p1_j = float((w_vec[pok] @ pt_rho_all_A[pok, i1]) / ws) if ws > 0 else np.nan
                p2_j = float((w_vec[pok] @ pt_rho_all_A[pok, i2]) / ws) if ws > 0 else np.nan
                d_pt = float((w_vec[pok] @ (pt_rho_all_A[pok, i1] - pt_rho_all_A[pok, i2])) / ws) if ws > 0 else np.nan
                lo, hi = ci95_from_boot(boot_arr[i1] - boot_arr[i2], min_finite=1)
                r1_delta_rows_A.append(
                    {
                        "stratum": sname,
                        "n_entries": n_ent,
                        "weighting": wt_name,
                        "contrast": f"{a1} - {a2}",
                        "arm_1": a1,
                        "arm_2": a2,
                        "arm_1_rho": p1_j,
                        "arm_2_rho": p2_j,
                        "delta_rho": d_pt,
                        "ci95_lo": lo,
                        "ci95_hi": hi,
                        "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                    }
                )
    df_r1_lvl_A = pd.DataFrame(r1_level_rows_A)
    df_r1_del_A = pd.DataFrame(r1_delta_rows_A)
    df_r1_lvl_A.to_csv(res_dir / "expA_tahoe_rankings_levels.csv", index=False)
    df_r1_del_A.to_csv(res_dir / "expA_tahoe_rankings_paired_deltas.csv", index=False)

    # ==========================================================================
    # DOMAIN 3: TAIL RISK, TEST A & SW480 (Exp A #6 + Exp B #13)
    # ==========================================================================
    tail_ta_sw_rows_A = []
    tail_curves_A: dict[tuple[str, str, str], tuple[float, np.ndarray]] = {}

    for ti_sf, an_sf in enumerate(tail_arms_sf_A):
        v_sf = pt_tail_sf_A[ti_sf].ravel()
        f_sf = v_sf[np.isfinite(v_sf)]
        p_lt0 = 100.0 * float(np.mean(f_sf < 0.0))
        p_lt02 = 100.0 * float(np.mean(f_sf < -0.2))
        p_p05 = float(np.quantile(f_sf, 0.05))
        b_lt0 = 100.0 * tail_lt0_sf_A[ti_sf] / np.maximum(tail_cnt_sf_A[ti_sf], 1.0)
        b_lt02 = 100.0 * tail_lt02_sf_A[ti_sf] / np.maximum(tail_cnt_sf_A[ti_sf], 1.0)
        b_p05 = _nanquantile_cols(tail_buf_sf_A[ti_sf].reshape(-1, TAIL_B), 0.05)
        for met, pv, bv in (("pct_lt_0", p_lt0, b_lt0), ("pct_lt_m02", p_lt02, b_lt02), ("p05", p_p05, b_p05)):
            tail_curves_A[("single_fit_12", an_sf, met)] = (pv, bv)
            lo, hi = ci95_from_boot(bv)
            tail_ta_sw_rows_A.append(
                {
                    "section": "tail_risk", "record_type": "level", "level": "single_fit_12",
                    "arm_or_contrast": an_sf, "arm_1": an_sf, "arm_2": "", "metric": met, "n_obs": 2009,
                    "value": pv, "ci95_lo": lo, "ci95_hi": hi,
                    "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                }
            )

        v_4m = pt_tail_4m_A[ti_sf]
        f_4m = v_4m[np.isfinite(v_4m)]
        p4_lt0 = 100.0 * float(np.mean(f_4m < 0.0))
        p4_lt02 = 100.0 * float(np.mean(f_4m < -0.2))
        p4_p05 = float(np.quantile(f_4m, 0.05))
        b4_lt0 = 100.0 * tail_lt0_4m_A[ti_sf] / np.maximum(tail_cnt_4m_A[ti_sf], 1.0)
        b4_lt02 = 100.0 * tail_lt02_4m_A[ti_sf] / np.maximum(tail_cnt_4m_A[ti_sf], 1.0)
        b4_p05 = _nanquantile_cols(tail_buf_4m_A[ti_sf], 0.05)
        for met, pv, bv in (("pct_lt_0", p4_lt0, b4_lt0), ("pct_lt_m02", p4_lt02, b4_lt02), ("p05", p4_p05, b4_p05)):
            tail_curves_A[("four_model_mean", an_sf, met)] = (pv, bv)
            lo, hi = ci95_from_boot(bv)
            tail_ta_sw_rows_A.append(
                {
                    "section": "tail_risk", "record_type": "level", "level": "four_model_mean",
                    "arm_or_contrast": an_sf, "arm_1": an_sf, "arm_2": "", "metric": met, "n_obs": 2009,
                    "value": pv, "ci95_lo": lo, "ci95_hi": hi,
                    "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                }
            )

    for ti_d, an_d in enumerate(tail_arms_det_A):
        v_dt = pt_tail_det_A[ti_d]
        f_dt = v_dt[np.isfinite(v_dt)]
        pd_lt0 = 100.0 * float(np.mean(f_dt < 0.0))
        pd_lt02 = 100.0 * float(np.mean(f_dt < -0.2))
        pd_p05 = float(np.quantile(f_dt, 0.05))
        bd_lt0 = 100.0 * tail_lt0_det_A[ti_d] / np.maximum(tail_cnt_det_A[ti_d], 1.0)
        bd_lt02 = 100.0 * tail_lt02_det_A[ti_d] / np.maximum(tail_cnt_det_A[ti_d], 1.0)
        bd_p05 = _nanquantile_cols(tail_buf_det_A[ti_d], 0.05)
        for met, pv, bv in (("pct_lt_0", pd_lt0, bd_lt0), ("pct_lt_m02", pd_lt02, bd_lt02), ("p05", pd_p05, bd_p05)):
            tail_curves_A[("deterministic_1", an_d, met)] = (pv, bv)
            lo, hi = ci95_from_boot(bv)
            tail_ta_sw_rows_A.append(
                {
                    "section": "tail_risk", "record_type": "level", "level": "deterministic_1",
                    "arm_or_contrast": an_d, "arm_1": an_d, "arm_2": "", "metric": met, "n_obs": 2009,
                    "value": pv, "ci95_lo": lo, "ci95_hi": hi,
                    "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                }
            )

    for a1_det, a2_det in [
        ("Organ+Plate+unified", "Plate+unified"),
        ("Organ_soft+Plate+unified", "Plate+unified"),
        ("LinearRidge_Mean_DC+Plate+unified", "Plate+unified"),
        ("LinearRidge_Cells+Plate+unified", "Plate+unified"),
    ]:
        for met in ("pct_lt_0", "pct_lt_m02", "p05"):
            p1, b1 = tail_curves_A[("deterministic_1", a1_det, met)]
            p2, b2 = tail_curves_A[("deterministic_1", a2_det, met)]
            lo, hi = ci95_from_boot(b1 - b2)
            tail_ta_sw_rows_A.append(
                {
                    "section": "tail_risk", "record_type": "paired_delta", "level": "deterministic_1",
                    "arm_or_contrast": f"{a1_det} - {a2_det}", "arm_1": a1_det, "arm_2": a2_det, "metric": met, "n_obs": 2009,
                    "value": p1 - p2, "ci95_lo": lo, "ci95_hi": hi,
                    "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                }
            )
    for lvl_nn in ("single_fit_12", "four_model_mean"):
        for nn_a in ("IR:unified", "Orig:unified"):
            for base_d in ("Plate+unified", "Organ+Plate+unified", "LinearRidge_Mean_DC+Plate+unified"):
                for met in ("pct_lt_0", "pct_lt_m02", "p05"):
                    p1, b1 = tail_curves_A[(lvl_nn, nn_a, met)]
                    p2, b2 = tail_curves_A[("deterministic_1", base_d, met)]
                    lo, hi = ci95_from_boot(b1 - b2)
                    tail_ta_sw_rows_A.append(
                        {
                            "section": "tail_risk", "record_type": "paired_delta", "level": lvl_nn,
                            "arm_or_contrast": f"{nn_a} - {base_d}", "arm_1": nn_a, "arm_2": base_d, "metric": met, "n_obs": 2009,
                            "value": p1 - p2, "ci95_lo": lo, "ci95_hi": hi,
                            "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                        }
                    )

    # Test A (81 pairs) & SW480 (20 Fold-1 contrasts, NaN CIs!) for Exp A
    ta_curves_3f_A: dict[str, tuple[float, np.ndarray]] = {}
    for aname in ta_arm_names_A:
        pt_3f = float(np.mean([ta_pt_by_fold_A[f][aname] for f in FOLDS_TAHOE]))
        b_3f = np.mean([ta_boot_by_fold_A[f][aname] for f in FOLDS_TAHOE], axis=0)
        ta_curves_3f_A[aname] = (pt_3f, b_3f)
        lo, hi = ci95_from_boot(b_3f)
        tail_ta_sw_rows_A.append(
            {
                "section": "testA", "record_type": "level", "level": "3fold_mean_81pairs",
                "arm_or_contrast": aname, "arm_1": aname, "arm_2": "", "metric": "spearman_rho", "n_obs": 81,
                "value": pt_3f, "ci95_lo": lo, "ci95_hi": hi,
                "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
            }
        )
    for a1, a2 in [
        ("Plate+unified", "Pooled+unified"),
        ("Organ+Plate+unified", "Plate+unified"),
        ("Organ_soft+Plate+unified", "Plate+unified"),
        ("LinearRidge_Mean_DC+Plate+unified", "Plate+unified"),
        ("LinearRidge_Mean_DC+Plate+unified", "Organ+Plate+unified"),
        ("LinearRidge_Cells+Plate+unified", "Plate+unified"),
        ("IR:unified", "Plate+unified"),
        ("IR:unified", "Organ+Plate+unified"),
        ("IR:unified", "LinearRidge_Mean_DC+Plate+unified"),
        ("Orig:unified", "LinearRidge_Mean_DC+Plate+unified"),
    ]:
        p1, b1 = ta_curves_3f_A[a1]
        p2, b2 = ta_curves_3f_A[a2]
        lo, hi = ci95_from_boot(b1 - b2)
        tail_ta_sw_rows_A.append(
            {
                "section": "testA", "record_type": "paired_delta", "level": "3fold_mean_81pairs",
                "arm_or_contrast": f"{a1} - {a2}", "arm_1": a1, "arm_2": a2, "metric": "spearman_rho", "n_obs": 81,
                "value": p1 - p2, "ci95_lo": lo, "ci95_hi": hi,
                "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
            }
        )

    for aname in ["Measured"] + DET_ARMS_A + mod_arm_labels_A + per_mod_uni_labels_A:
        dv = sw_diffs_A[aname]
        tol_conc = TIE_TOL if aname in DET_ARMS_A else 0.0
        conc = int(np.sum(dv > tol_conc))
        for met, val in (
            ("concordant_of_20", float(conc)),
            ("mean_gap", float(np.mean(dv))),
            ("pct_of_measured_mean_gap", 100.0 * float(np.mean(dv)) / meas_sw_gap),
        ):
            tail_ta_sw_rows_A.append(
                {
                    "section": "sw480_hepg2", "record_type": "level", "level": "F1_20contrasts",
                    "arm_or_contrast": aname, "arm_1": aname, "arm_2": "", "metric": met, "n_obs": 20,
                    "value": val, "ci95_lo": np.nan, "ci95_hi": np.nan, "ci95_excludes_0": False,
                }
            )
    pd.DataFrame(tail_ta_sw_rows_A).to_csv(res_dir / "expA_tahoe_tail_risk_and_testA.csv", index=False)

    # Exp B Rankings, Tail Risk, Test A & SW480 (#13 — strictly within identical scoring_basis!)
    rk_tail_B_rows = []
    r1_curves_B: dict[tuple[str, str, str, str], tuple[float, np.ndarray]] = {}
    for sb in EXPB_SCORING_BASES:
        arms_b = expB_arm_catalog_tahoe(sb)
        with np.errstate(invalid="ignore", divide="ignore"):
            be_b = np.where(acc_e_cnt_B[sb] > 0, acc_e_sum_B[sb] / acc_e_cnt_B[sb], np.nan)
            bd_b = np.where(acc_d_cnt_B[sb] > 0, acc_d_sum_B[sb] / acc_d_cnt_B[sb], np.nan)

        pairs_r1_b = []
        if sb in ("single_fit_metric_mean", "four_model_ensemble"):
            for d_s in ("Orig", "IR"):
                for sub_b in EXPB_SUB_ARMS:
                    pairs_r1_b.append((f"{d_s}:{sub_b}", "Plate+unified"))
                    pairs_r1_b.append((f"{d_s}:{sub_b}", "LinearRidge_Mean_DC+Plate+unified"))
                    if sub_b != "unified":
                        pairs_r1_b.append((f"{d_s}:{sub_b}", f"{d_s}:unified"))
        if sb in ("single_fit_metric_mean", "seed3_pred_ensemble"):
            for d_s in ("Orig", "IR"):
                for m in MODELS_TAHOE:
                    for sub_b in ("unified", "B1_debiased", "B2_shrunk", "B3_cohort_gIV"):
                        pairs_r1_b.append((f"{d_s}:{sub_b}:{m}", "Plate+unified"))
                        if sub_b != "unified":
                            pairs_r1_b.append((f"{d_s}:{sub_b}:{m}", f"{d_s}:unified:{m}"))

        for loc_s, si_gl in enumerate(EXPB_R1_STRATA_IDX):
            sname, mk = r1_strata[si_gl]
            n_ent = int(mk.sum())
            for wt_name, w_vec, b_arr in (("entry", w_entry_gl[si_gl], be_b[loc_s]), ("drug", w_drug_gl[si_gl], bd_b[loc_s])):
                if wt_name == "drug" and sname not in ("all_2009", "strict_433"):
                    continue
                for ai_b, an_b in enumerate(arms_b):
                    ok = mk & np.isfinite(pt_rho_B[sb][:, ai_b])
                    ws = float(w_vec[ok].sum())
                    rpt = float((w_vec[ok] @ pt_rho_B[sb][ok, ai_b]) / ws) if ws > 0 else np.nan
                    lo, hi = ci95_from_boot(b_arr[ai_b], min_finite=1)
                    r1_curves_B[(sb, sname, wt_name, an_b)] = (rpt, b_arr[ai_b])
                    rk_tail_B_rows.append(
                        {
                            "section": "r1_rankings", "record_type": "level",
                            "inference_regime": regime_of_expB_tahoe(an_b), "scoring_basis": sb,
                            "stratum_or_level": sname, "weighting": wt_name,
                            "arm_or_contrast": an_b, "arm_1": an_b, "arm_2": "",
                            "metric": "spearman_rho", "n_obs": n_ent,
                            "value": rpt, "ci95_lo": lo, "ci95_hi": hi,
                            "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                        }
                    )
                for a1, a2 in pairs_r1_b:
                    i1, i2 = arms_b.index(a1), arms_b.index(a2)
                    pok = mk & np.isfinite(pt_rho_B[sb][:, i1]) & np.isfinite(pt_rho_B[sb][:, i2])
                    ws = float(w_vec[pok].sum())
                    dpt = float((w_vec[pok] @ (pt_rho_B[sb][pok, i1] - pt_rho_B[sb][pok, i2])) / ws) if ws > 0 else np.nan
                    lo, hi = ci95_from_boot(b_arr[i1] - b_arr[i2], min_finite=1)
                    c_reg = (
                        "multi_context_unlabeled_cohort"
                        if "multi_context_unlabeled_cohort" in (regime_of_expB_tahoe(a1), regime_of_expB_tahoe(a2))
                        else "single_context_inductive"
                    )
                    rk_tail_B_rows.append(
                        {
                            "section": "r1_rankings", "record_type": "paired_delta",
                            "inference_regime": c_reg, "scoring_basis": sb,
                            "stratum_or_level": sname, "weighting": wt_name,
                            "arm_or_contrast": f"{a1} - {a2}", "arm_1": a1, "arm_2": a2,
                            "metric": "spearman_rho", "n_obs": n_ent,
                            "value": dpt, "ci95_lo": lo, "ci95_hi": hi,
                            "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                        }
                    )

        # Test A & SW480 for Exp B
        ta_c_B = {}
        for an_b in arms_b:
            pt_3f = float(np.mean([ta_pt_by_fold_B[(f, sb)][an_b] for f in FOLDS_TAHOE]))
            b_3f = np.mean([ta_boot_by_fold_B[(f, sb)][an_b] for f in FOLDS_TAHOE], axis=0)
            ta_c_B[an_b] = (pt_3f, b_3f)
            lo, hi = ci95_from_boot(b_3f)
            rk_tail_B_rows.append(
                {
                    "section": "testA", "record_type": "level",
                    "inference_regime": regime_of_expB_tahoe(an_b), "scoring_basis": sb,
                    "stratum_or_level": "3fold_mean_81pairs", "weighting": "equal",
                    "arm_or_contrast": an_b, "arm_1": an_b, "arm_2": "",
                    "metric": "spearman_rho", "n_obs": 81,
                    "value": pt_3f, "ci95_lo": lo, "ci95_hi": hi,
                    "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                }
            )
            dv_b = sw_diffs_B[(sb, an_b)]
            tol_c = TIE_TOL if an_b in ("Plate+unified", "LinearRidge_Mean_DC+Plate+unified") else 0.0
            for met_sw, v_sw in (
                ("concordant_of_20", float(np.sum(dv_b > tol_c))),
                ("mean_gap", float(np.mean(dv_b))),
                ("pct_of_measured_mean_gap", 100.0 * float(np.mean(dv_b)) / meas_sw_gap),
            ):
                rk_tail_B_rows.append(
                    {
                        "section": "sw480_hepg2", "record_type": "level",
                        "inference_regime": regime_of_expB_tahoe(an_b), "scoring_basis": sb,
                        "stratum_or_level": "F1_20contrasts", "weighting": "equal",
                        "arm_or_contrast": an_b, "arm_1": an_b, "arm_2": "",
                        "metric": met_sw, "n_obs": 20,
                        "value": v_sw, "ci95_lo": np.nan, "ci95_hi": np.nan, "ci95_excludes_0": False,
                    }
                )
        for a1, a2 in pairs_r1_b:
            p1, b1 = ta_c_B[a1]
            p2, b2 = ta_c_B[a2]
            lo, hi = ci95_from_boot(b1 - b2)
            c_reg = (
                "multi_context_unlabeled_cohort"
                if "multi_context_unlabeled_cohort" in (regime_of_expB_tahoe(a1), regime_of_expB_tahoe(a2))
                else "single_context_inductive"
            )
            rk_tail_B_rows.append(
                {
                    "section": "testA", "record_type": "paired_delta",
                    "inference_regime": c_reg, "scoring_basis": sb,
                    "stratum_or_level": "3fold_mean_81pairs", "weighting": "equal",
                    "arm_or_contrast": f"{a1} - {a2}", "arm_1": a1, "arm_2": a2,
                    "metric": "spearman_rho", "n_obs": 81,
                    "value": p1 - p2, "ci95_lo": lo, "ci95_hi": hi,
                    "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                }
            )

    for sb_t in EXPB_TAIL_BASES:
        t_cur = {}
        for ti_b, an_t in enumerate(EXPB_TAIL_ARMS):
            p_lt0 = 100.0 * pt_tail_lt0_B[sb_t][ti_b] / max(pt_tail_cnt_B[sb_t][ti_b], 1.0)
            p_lt02 = 100.0 * pt_tail_lt02_B[sb_t][ti_b] / max(pt_tail_cnt_B[sb_t][ti_b], 1.0)
            b_lt0 = 100.0 * tail_lt0_B[sb_t][ti_b] / np.maximum(tail_cnt_B[sb_t][ti_b], 1.0)
            b_lt02 = 100.0 * tail_lt02_B[sb_t][ti_b] / np.maximum(tail_cnt_B[sb_t][ti_b], 1.0)
            for met, pv, bv in (("pct_lt_0", p_lt0, b_lt0), ("pct_lt_m02", p_lt02, b_lt02)):
                t_cur[(an_t, met)] = (pv, bv)
                lo, hi = ci95_from_boot(bv)
                rk_tail_B_rows.append(
                    {
                        "section": "tail_risk", "record_type": "level",
                        "inference_regime": regime_of_expB_tahoe(an_t), "scoring_basis": sb_t,
                        "stratum_or_level": "all_2009", "weighting": "entry",
                        "arm_or_contrast": an_t, "arm_1": an_t, "arm_2": "",
                        "metric": met, "n_obs": 2009,
                        "value": pv, "ci95_lo": lo, "ci95_hi": hi,
                        "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                    }
                )
        for d_s in ("Orig", "IR"):
            for sub_b in EXPB_SUB_ARMS:
                for ref_t in ("Plate+unified", "LinearRidge_Mean_DC+Plate+unified") + ((f"{d_s}:unified",) if sub_b != "unified" else ()):
                    a1, a2 = f"{d_s}:{sub_b}", ref_t
                    c_reg = (
                        "multi_context_unlabeled_cohort"
                        if "multi_context_unlabeled_cohort" in (regime_of_expB_tahoe(a1), regime_of_expB_tahoe(a2))
                        else "single_context_inductive"
                    )
                    for met in ("pct_lt_0", "pct_lt_m02"):
                        p1, b1 = t_cur[(a1, met)]
                        p2, b2 = t_cur[(a2, met)]
                        lo, hi = ci95_from_boot(b1 - b2)
                        rk_tail_B_rows.append(
                            {
                                "section": "tail_risk", "record_type": "paired_delta",
                                "inference_regime": c_reg, "scoring_basis": sb_t,
                                "stratum_or_level": "all_2009", "weighting": "entry",
                                "arm_or_contrast": f"{a1} - {a2}", "arm_1": a1, "arm_2": a2,
                                "metric": met, "n_obs": 2009,
                                "value": p1 - p2, "ci95_lo": lo, "ci95_hi": hi,
                                "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                            }
                        )
    pd.DataFrame(rk_tail_B_rows).to_csv(res_dir / "expB_tahoe_rankings_and_tail.csv", index=False)

    # ==========================================================================
    # DOMAIN 4: LEVEL-B MAGNITUDE RECOVERY (`14` STRATA x `{std, nat}`, `B = 2,000`)
    # ==========================================================================
    pos_vt = v_train_entry[np.isfinite(v_train_entry) & (v_train_entry > 0)]
    vt_floor = float(np.quantile(pos_vt, 0.10))
    w_std_gl = 1.0 / np.maximum(np.where(np.isfinite(v_train_entry), v_train_entry, vt_floor), vt_floor)
    w_std_gl /= np.mean(w_std_gl[in2009])
    w_nat_gl = np.ones(E_tot, dtype=np.float64)

    def summarize_moments_generic(
        mk: np.ndarray,
        w_e: np.ndarray,
        w_tag: str,
        spec: str,
        basis_name: str,
        cp_mat: np.ndarray,
        vp_mat: np.ndarray,
        ms_mat: np.ndarray,
        gp_mat: np.ndarray,
    ) -> dict:
        idx = np.flatnonzero(mk)
        wv = w_e[idx]
        cr = c_rep_all[idx]
        vm = v_meas_all[idx]
        cp = cp_mat[idx]
        vp = vp_mat[idx]
        ms = ms_mat[idx]
        gm = gm_split_all[idx]
        gp = gp_mat[idx]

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
        cnt_g = np.maximum(np.sum(np.where(ok_g, 1.0, 0.0), axis=0), 1.0)
        gm_b = np.sum(np.where(ok_g, gm, 0.0), axis=0) / cnt_g
        gp_b = np.sum(np.where(ok_g, gp, 0.0), axis=0) / cnt_g
        with np.errstate(invalid="ignore", divide="ignore"):
            gr_b = np.where(gm_b > 1e-9, 100.0 * gp_b / gm_b, np.nan)
        pos_gp_frac = float(np.mean(gp[ok_g[:, 0], 0] > 1e-12)) if np.any(ok_g[:, 0]) else np.nan

        def ci(arr_b: np.ndarray) -> tuple[float, float, float]:
            return float(arr_b[0]), *ci95_from_boot(arr_b[1:])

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
            "basis": basis_name,
            "arm": spec,
            "beta_rep": brep_pt,
            "beta_raw": br_pt,
            "beta_raw_ci95_lo": br_lo,
            "beta_raw_ci95_hi": br_hi,
            "kappa_emp": k_pt,
            "kappa_ci95_lo": k_lo,
            "kappa_ci95_hi": k_hi,
            "b_emp": b_pt,
            "b_ci95_lo": b_lo,
            "b_ci95_hi": b_hi,
            "q_bio": q_pt,
            "q_bio_ci95_lo": q_lo,
            "q_bio_ci95_hi": q_hi,
            "mse_xp": ms_pt,
            "mse_xp_ci95_lo": ms_lo,
            "mse_xp_ci95_hi": ms_hi,
            "split_gap_meas": gm_pt,
            "split_gap_pred": gp_pt,
            "split_gap_pred_ci95_lo": gp_lo,
            "split_gap_pred_ci95_hi": gp_hi,
            "split_gap_recovery_pct": gr_pt,
            "split_gap_recovery_pct_ci95_lo": gr_lo,
            "split_gap_recovery_pct_ci95_hi": gr_hi,
            "split_gap_pos_frac": pos_gp_frac,
            "_k_boot": kappa_b,
            "_b_boot": b_emp_b,
            "_q_boot": q_bio_b,
            "_gr_boot": gr_b,
            "_ms_boot": S_ms,
        }

    MAG_METRIC_KEYS = (
        ("kappa_emp", "_k_boot"),
        ("b_emp", "_b_boot"),
        ("q_bio", "_q_boot"),
        ("split_gap_recovery_pct", "_gr_boot"),
        ("mse_xp", "_ms_boot"),
    )

    mag_lvl_rows_A, mag_del_rows_A = [], []
    mag_cache_A: dict[tuple[str, str, str, str], dict] = {}
    for sname, mk in mag_strata:
        for w_tag, w_vec in (("std", w_std_gl), ("nat", w_nat_gl)):
            for spec in MAG_EVAL_SPECS_A:
                rec = summarize_moments_generic(
                    mk, w_vec, w_tag, spec, "single_fit_mean",
                    c_pred_sf_A[spec], v_pred_sf_A[spec], mse_xp_sf_A[spec], gp_split_A[spec],
                )
                mag_cache_A[(sname, w_tag, "single_fit_mean", spec)] = rec
                mag_lvl_rows_A.append({"stratum": sname, **{k: v for k, v in rec.items() if not k.startswith("_")}})

            for gspec in mod_arm_labels_A:
                ms_e = v_meas_all + v_pred_ens_A[gspec] - 2.0 * c_pred_sf_A[gspec]
                rec_e = summarize_moments_generic(
                    mk, w_vec, w_tag, gspec, "four_model_ensemble",
                    c_pred_sf_A[gspec], v_pred_ens_A[gspec], ms_e, gp_split_A[gspec],
                )
                mag_cache_A[(sname, w_tag, "four_model_ensemble", gspec)] = rec_e
                mag_lvl_rows_A.append({"stratum": sname, **{k: v for k, v in rec_e.items() if not k.startswith("_")}})

            for pspec in per_mod_uni_labels_A:
                ms_pe = v_meas_all + v_pred_ens_A[pspec] - 2.0 * c_pred_sf_A[pspec]
                rec_pe = summarize_moments_generic(
                    mk, w_vec, w_tag, pspec, "three_seed_ensemble",
                    c_pred_sf_A[pspec], v_pred_ens_A[pspec], ms_pe, gp_split_A[pspec],
                )
                mag_cache_A[(sname, w_tag, "three_seed_ensemble", pspec)] = rec_pe
                mag_lvl_rows_A.append({"stratum": sname, **{k: v for k, v in rec_pe.items() if not k.startswith("_")}})

            def _add_md_A(a1: str, b1_t: str, a2: str, b2_t: str, out_b: str) -> None:
                r1 = mag_cache_A[(sname, w_tag, b1_t, a1)]
                r2 = mag_cache_A[(sname, w_tag, b2_t, a2)]
                for mkey, bkey in MAG_METRIC_KEYS:
                    db_v = r1[bkey] - r2[bkey]
                    lo, hi = ci95_from_boot(db_v[1:])
                    mag_del_rows_A.append(
                        {
                            "stratum": sname, "weighting": w_tag, "basis": out_b,
                            "contrast": f"{a1} - {a2}", "arm_1": a1, "arm_2": a2, "metric": mkey,
                            "arm_1_val": float(r1[bkey][0]), "arm_2_val": float(r2[bkey][0]),
                            "delta": float(db_v[0]), "ci95_lo": lo, "ci95_hi": hi,
                            "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                        }
                    )

            for a1_d, a2_d in [
                ("Plate+unified", "Pooled+unified"),
                ("Organ_unshrunk+Plate+unified", "Plate+unified"),
                ("Organ+Plate+unified", "Plate+unified"),
                ("Organ_inferred+Plate+unified", "Plate+unified"),
                ("Organ_soft+Plate+unified", "Plate+unified"),
                ("Organ_soft+Plate+unified", "Organ_inferred+Plate+unified"),
                ("LinearRidge_Mean_DC+Plate+unified", "Plate+unified"),
                ("LinearRidge_Mean_DC+Plate+unified", "Organ+Plate+unified"),
                ("LinearRidge_Mean_DC+Plate+unified", "Organ_soft+Plate+unified"),
                ("LinearRidge_Mean+Plate+unified", "Plate+unified"),
                ("LinearRidge_Var+Plate+unified", "LinearRidge_Mean+Plate+unified"),
                ("LinearRidge_Cells+Plate+unified", "LinearRidge_Mean+Plate+unified"),
                ("LinearRidge_Cells+Plate+unified", "Plate+unified"),
            ]:
                _add_md_A(a1_d, "single_fit_mean", a2_d, "single_fit_mean", "single_fit_mean")

            for b_mod in ("single_fit_mean", "four_model_ensemble"):
                for nn_a in ("IR:unified", "Orig:unified"):
                    for ref_d in ("Pooled+unified", "Plate+unified", "Organ+Plate+unified", "Organ_soft+Plate+unified", "LinearRidge_Mean_DC+Plate+unified", "LinearRidge_Cells+Plate+unified"):
                        _add_md_A(nn_a, b_mod, ref_d, "single_fit_mean", b_mod)

            for pspec in per_mod_uni_labels_A:
                for b_pm in ("single_fit_mean", "three_seed_ensemble"):
                    for ref_d in ("Plate+unified", "Organ+Plate+unified", "LinearRidge_Mean_DC+Plate+unified"):
                        _add_md_A(pspec, b_pm, ref_d, "single_fit_mean", b_pm)

    df_mag_lvl_A = pd.DataFrame(mag_lvl_rows_A)
    df_mag_del_A = pd.DataFrame(mag_del_rows_A)
    df_mag_lvl_A.to_csv(res_dir / "expA_tahoe_magnitude_levels.csv", index=False)
    df_mag_del_A.to_csv(res_dir / "expA_tahoe_magnitude_paired_deltas.csv", index=False)

    # Exact 4-step additive telescoping attribution for Tahoe (#9)
    attr_rows_A = []
    for org_rung in ("Organ+Plate+unified", "Organ_inferred+Plate+unified", "Organ_soft+Plate+unified"):
        for lr_rung in ("LinearRidge_Mean_DC+Plate+unified", "LinearRidge_Cells+Plate+unified"):
            for nn_a in ("IR:unified", "Orig:unified"):
                for m_n, m_dir in (
                    ("mse", "lower_is_better"),
                    ("mse_contrast", "lower_is_better"),
                    ("mse_part_interaction", "lower_is_better"),
                    ("weighted_r2", "higher_is_better"),
                    ("weighted_r2_contrast", "higher_is_better"),
                ):
                    attr_rows_A.append(
                        make_telescoping_4step_tahoe(
                            "gene_9metrics", m_n, m_dir, "all_units_3fold", "unit_weighted", "single_fit_mean",
                            org_rung, lr_rung, nn_a,
                            *curves_9m_A[("Pooled+unified", m_n)],
                            *curves_9m_A[("Plate+unified", m_n)],
                            *curves_9m_A[(org_rung, m_n)],
                            *curves_9m_A[(lr_rung, m_n)],
                            *curves_9m_A[(nn_a, m_n)],
                        )
                    )
                for sn_r1 in ("all_2009", "strict_433", "strong_both_826", "div_204", "nondiv_1805"):
                    attr_rows_A.append(
                        make_telescoping_4step_tahoe(
                            "r1_hallmark_rankings", "r1_rho", "higher_is_better", sn_r1, "entry", "single_fit_mean",
                            org_rung, lr_rung, nn_a,
                            *r1_curves_A[(sn_r1, "entry", "Pooled+unified")],
                            *r1_curves_A[(sn_r1, "entry", "Plate+unified")],
                            *r1_curves_A[(sn_r1, "entry", org_rung)],
                            *r1_curves_A[(sn_r1, "entry", lr_rung)],
                            *r1_curves_A[(sn_r1, "entry", nn_a)],
                        )
                    )
                for sn_m in ("all_2009", "strict_433", "strong_both_826"):
                    for w_tag in ("std", "nat"):
                        r_po = mag_cache_A[(sn_m, w_tag, "single_fit_mean", "Pooled+unified")]
                        r_pl = mag_cache_A[(sn_m, w_tag, "single_fit_mean", "Plate+unified")]
                        r_or = mag_cache_A[(sn_m, w_tag, "single_fit_mean", org_rung)]
                        r_lr = mag_cache_A[(sn_m, w_tag, "single_fit_mean", lr_rung)]
                        for b_lbl in ("single_fit_mean", "four_model_ensemble"):
                            r_nn = mag_cache_A[(sn_m, w_tag, b_lbl, nn_a)]
                            for mk, bk, mdir in (
                                ("kappa_emp", "_k_boot", "higher_is_better"),
                                ("q_bio", "_q_boot", "higher_is_better"),
                                ("split_gap_recovery_pct", "_gr_boot", "higher_is_better"),
                                ("mse_xp", "_ms_boot", "lower_is_better"),
                            ):
                                if b_lbl == "four_model_ensemble" and mk == "kappa_emp":
                                    continue
                                if mk == "split_gap_recovery_pct" and w_tag == "std":
                                    continue
                                attr_rows_A.append(
                                    make_telescoping_4step_tahoe(
                                        "levelB_magnitude", mk, mdir, sn_m, w_tag, b_lbl,
                                        org_rung, lr_rung, nn_a,
                                        float(r_po[bk][0]), r_po[bk][1:],
                                        float(r_pl[bk][0]), r_pl[bk][1:],
                                        float(r_or[bk][0]), r_or[bk][1:],
                                        float(r_lr[bk][0]), r_lr[bk][1:],
                                        float(r_nn[bk][0]), r_nn[bk][1:],
                                    )
                                )
    pd.DataFrame(attr_rows_A).to_csv(res_dir / "expA_tahoe_ladder_attribution.csv", index=False)

    # Exp B Level-B Magnitude Recovery (#14) & Executive Master Comparison (#15)
    EXPB_MAG_STRATA = [s for s in mag_strata if s[0] in ("all_2009", "strict_433", "strong_both_826", "weak_mod_1183", "div_204", "nondiv_1805")]
    mag_B_rows = []
    mag_cache_B: dict[tuple[str, str, str, str], dict] = {}
    for sb in EXPB_SCORING_BASES:
        arms_b = expB_arm_catalog_tahoe(sb)
        mpairs_b = []
        if sb in ("single_fit_metric_mean", "four_model_ensemble"):
            for d_s in ("Orig", "IR"):
                for sub_b in EXPB_SUB_ARMS:
                    mpairs_b.append((f"{d_s}:{sub_b}", "Plate+unified"))
                    mpairs_b.append((f"{d_s}:{sub_b}", "LinearRidge_Mean_DC+Plate+unified"))
                    if sub_b != "unified":
                        mpairs_b.append((f"{d_s}:{sub_b}", f"{d_s}:unified"))
                mpairs_b.append((f"{d_s}:B2_shrunk", f"{d_s}:B1_debiased"))
                mpairs_b.append((f"{d_s}:B2_demem", f"{d_s}:B2_shrunk"))
        if sb in ("single_fit_metric_mean", "seed3_pred_ensemble"):
            for d_s in ("Orig", "IR"):
                for m in MODELS_TAHOE:
                    for sub_b in ("unified", "B1_debiased", "B2_shrunk", "B2_demem", "B3_cohort_gIV"):
                        mpairs_b.append((f"{d_s}:{sub_b}:{m}", "Plate+unified"))
                        if sub_b != "unified":
                            mpairs_b.append((f"{d_s}:{sub_b}:{m}", f"{d_s}:unified:{m}"))

        for sname, mk in EXPB_MAG_STRATA:
            for w_tag, w_vec in (("std", w_std_gl), ("nat", w_nat_gl)):
                for an_b in arms_b:
                    rec_b = summarize_moments_generic(
                        mk, w_vec, w_tag, an_b, sb,
                        c_pred_B[(sb, an_b)], v_pred_B[(sb, an_b)], mse_xp_B[(sb, an_b)], gp_split_B[(sb, an_b)],
                    )
                    mag_cache_B[(sb, sname, w_tag, an_b)] = rec_b
                    for mkey, bkey in MAG_METRIC_KEYS:
                        lo, hi = ci95_from_boot(rec_b[bkey][1:])
                        mag_B_rows.append(
                            {
                                "record_type": "level",
                                "inference_regime": regime_of_expB_tahoe(an_b),
                                "scoring_basis": sb,
                                "stratum": sname,
                                "weighting": w_tag,
                                "arm_or_contrast": an_b,
                                "arm_1": an_b,
                                "arm_2": "",
                                "metric": mkey,
                                "value": float(rec_b[bkey][0]),
                                "ci95_lo": lo,
                                "ci95_hi": hi,
                                "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                            }
                        )
                for a1, a2 in mpairs_b:
                    r1 = mag_cache_B[(sb, sname, w_tag, a1)]
                    r2 = mag_cache_B[(sb, sname, w_tag, a2)]
                    c_reg = (
                        "multi_context_unlabeled_cohort"
                        if "multi_context_unlabeled_cohort" in (regime_of_expB_tahoe(a1), regime_of_expB_tahoe(a2))
                        else "single_context_inductive"
                    )
                    for mkey, bkey in MAG_METRIC_KEYS:
                        db_v = r1[bkey] - r2[bkey]
                        lo, hi = ci95_from_boot(db_v[1:])
                        mag_B_rows.append(
                            {
                                "record_type": "paired_delta",
                                "inference_regime": c_reg,
                                "scoring_basis": sb,
                                "stratum": sname,
                                "weighting": w_tag,
                                "arm_or_contrast": f"{a1} - {a2}",
                                "arm_1": a1,
                                "arm_2": a2,
                                "metric": mkey,
                                "value": float(db_v[0]),
                                "ci95_lo": lo,
                                "ci95_hi": hi,
                                "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                            }
                        )
    pd.DataFrame(mag_B_rows).to_csv(res_dir / "expB_tahoe_magnitude_recovery.csv", index=False)

    # Exp B Executive Master Comparison (#15 — strictly segregating inductive vs cohort & scoring bases!)
    master_B_rows = []
    for sb in ("single_fit_metric_mean", "four_model_ensemble"):
        for d_s in ("IR", "Orig"):
            def _emit_master_tahoe(domain: str, strat_s: str, met_s: str, getter):
                p_pl, b_pl = getter("Plate+unified")
                p_lr, b_lr = getter("LinearRidge_Mean_DC+Plate+unified")
                p_uni, b_uni = getter(f"{d_s}:unified")
                p_b1, b_b1 = getter(f"{d_s}:B1_debiased")
                p_b2, b_b2 = getter(f"{d_s}:B2_shrunk")
                p_b2d, b_b2d = getter(f"{d_s}:B2_demem")
                p_b3, b_b3 = getter(f"{d_s}:B3_cohort_gIV")

                lo_b1_uni, hi_b1_uni = ci95_from_boot(b_b1 - b_uni)
                lo_b2_uni, hi_b2_uni = ci95_from_boot(b_b2 - b_uni)
                lo_b2_pl, hi_b2_pl = ci95_from_boot(b_b2 - b_pl)
                lo_b2_lr, hi_b2_lr = ci95_from_boot(b_b2 - b_lr)
                master_B_rows.append(
                    {
                        "scoring_basis": sb,
                        "design": d_s,
                        "domain": domain,
                        "stratum": strat_s,
                        "metric": met_s,
                        "inductive_Plate_unified": p_pl,
                        "inductive_LinearRidge_DC": p_lr,
                        "inductive_NN_unified": p_uni,
                        "inductive_B1_debiased": p_b1,
                        "inductive_B2_shrunk": p_b2,
                        "inductive_B2_demem": p_b2d,
                        "delta_inductive_B1_minus_NN_unified": p_b1 - p_uni,
                        "delta_inductive_B1_minus_NN_unified_ci95_lo": lo_b1_uni,
                        "delta_inductive_B1_minus_NN_unified_ci95_hi": hi_b1_uni,
                        "delta_inductive_B1_minus_NN_unified_excl0": bool(np.isfinite(lo_b1_uni) and (lo_b1_uni > 0.0 or hi_b1_uni < 0.0)),
                        "delta_inductive_B2_minus_NN_unified": p_b2 - p_uni,
                        "delta_inductive_B2_minus_NN_unified_ci95_lo": lo_b2_uni,
                        "delta_inductive_B2_minus_NN_unified_ci95_hi": hi_b2_uni,
                        "delta_inductive_B2_minus_NN_unified_excl0": bool(np.isfinite(lo_b2_uni) and (lo_b2_uni > 0.0 or hi_b2_uni < 0.0)),
                        "delta_inductive_B2_minus_Plate_unified": p_b2 - p_pl,
                        "delta_inductive_B2_minus_Plate_unified_ci95_lo": lo_b2_pl,
                        "delta_inductive_B2_minus_Plate_unified_ci95_hi": hi_b2_pl,
                        "delta_inductive_B2_minus_Plate_unified_excl0": bool(np.isfinite(lo_b2_pl) and (lo_b2_pl > 0.0 or hi_b2_pl < 0.0)),
                        "delta_inductive_B2_minus_LinearRidge_DC": p_b2 - p_lr,
                        "delta_inductive_B2_minus_LinearRidge_DC_ci95_lo": lo_b2_lr,
                        "delta_inductive_B2_minus_LinearRidge_DC_ci95_hi": hi_b2_lr,
                        "delta_inductive_B2_minus_LinearRidge_DC_excl0": bool(np.isfinite(lo_b2_lr) and (lo_b2_lr > 0.0 or hi_b2_lr < 0.0)),
                        "secondary_multi_ctx_cohort_B3_gIV": p_b3,
                    }
                )

            for m9 in ("mse", "mse_contrast", "mse_part_drug", "mse_part_drug_plate", "mse_part_interaction", "weighted_r2", "weighted_r2_contrast", "pearson_delta", "cosine_pds"):
                _emit_master_tahoe("gene_9metrics", "all_units_3fold", m9, lambda a, m9=m9: curves_9m_B[(sb, a, m9)])
            for sn_r in ("all_2009", "strict_433", "strong_both_826"):
                _emit_master_tahoe("r1_hallmark_rankings", f"{sn_r}|entry", "spearman_rho", lambda a, sn_r=sn_r: r1_curves_B[(sb, sn_r, "entry", a)])
            for sn_m in ("all_2009", "strict_433"):
                for mk, bk in MAG_METRIC_KEYS:
                    w_t = "nat" if mk == "split_gap_recovery_pct" else "std"
                    _emit_master_tahoe(
                        "levelB_magnitude", f"{sn_m}|{w_t}", mk,
                        lambda a, sn_m=sn_m, w_t=w_t, bk=bk: (
                            float(mag_cache_B[(sb, sn_m, w_t, a)][bk][0]),
                            mag_cache_B[(sb, sn_m, w_t, a)][bk][1:],
                        ),
                    )
    pd.DataFrame(master_B_rows).to_csv(res_dir / "expB_tahoe_master_comparison.csv", index=False)

    # ==========================================================================
    # BIT-EXACT PARITY AUDIT AGAINST `jean-followup-tasks12-20261219-r02` (<= 1e-12)
    # ==========================================================================
    def _chk_r02_tahoe(cur_df: pd.DataFrame, ref_name: str, keys: list[str]) -> tuple[float, int]:
        ref = pd.read_csv(R02_TASKS12_DIR / ref_name, float_precision="round_trip")
        vcols = [c for c in ref.columns if c not in keys and c in cur_df.columns and pd.api.types.is_numeric_dtype(ref[c])]
        m = ref[keys + vcols].merge(cur_df[keys + vcols], on=keys, how="inner", suffixes=("_ref", "_cur"))
        assert len(m) == len(ref), f"Missing reference rows on {ref_name}: {len(m)} vs {len(ref)}"
        md = 0.0
        nc = 0
        for col in vcols:
            a = m[f"{col}_ref"].to_numpy(np.float64)
            b = m[f"{col}_cur"].to_numpy(np.float64)
            fa = np.isfinite(a)
            assert np.array_equal(fa, np.isfinite(b)), f"NaN mismatch on {ref_name}:{col}"
            if np.any(fa):
                md = max(md, float(np.max(np.abs(a[fa] - b[fa]))))
                nc += int(fa.sum())
        assert md <= PARITY_TOL, f"Tahoe parity failed vs tasks12-r02 on {ref_name}: {md:.3e}"
        return md, nc

    d_9l, n_9l = _chk_r02_tahoe(df_9m_lvl_A, "t1_tahoe_9metric_levels.csv", ["arm_spec"])
    d_r1, n_r1 = _chk_r02_tahoe(df_r1_lvl_A, "t1_tahoe_rankings_levels.csv", ["stratum", "weighting", "arm"])
    d_mg, n_mg = _chk_r02_tahoe(df_mag_lvl_A, "t1_tahoe_magnitude_levels.csv", ["stratum", "weighting", "basis", "arm"])

    checks["expA_offset_align_max_resid"] = max_offset_align_A
    checks["expB_offset_align_max_resid"] = max_offset_align_B
    checks["max_4part_sum_err"] = max_4part_sum_err
    checks["expB_single_context_invariance_max_diff"] = max_single_ctx_inv_diff
    checks["expB_max_memorized_noise_trace"] = max_mem_noise_trace
    checks["expB_max_B_train_panel_mean"] = max_B_train_panel_mean
    checks["parity_r02_9metric_levels_max_diff"] = d_9l
    checks["parity_r02_9metric_levels_n_cells"] = n_9l
    checks["parity_r02_r1_levels_max_diff"] = d_r1
    checks["parity_r02_r1_levels_n_cells"] = n_r1
    checks["parity_r02_magnitude_levels_max_diff"] = d_mg
    checks["parity_r02_magnitude_levels_n_cells"] = n_mg
    checks["parity_r02_overall_max_diff"] = max(d_9l, d_r1, d_mg)
    checks["tahoe_wall_sec"] = float(time.monotonic() - t0)
    checks["tahoe_peak_rss_mb"] = rss_mb()

    (res_dir / "tahoe_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(
        f"[Tahoe Step-Further COMPLETE] r02_max_diff={checks['parity_r02_overall_max_diff']:.3e}, "
        f"wall={checks['tahoe_wall_sec']:.1f}s, RSS={checks['tahoe_peak_rss_mb']:.1f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    checks: dict = {}
    run_tahoe_step_further(args.out / "results", checks)


if __name__ == "__main__":
    main()
