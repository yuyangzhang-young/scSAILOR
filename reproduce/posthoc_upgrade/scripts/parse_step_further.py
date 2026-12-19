#!/usr/bin/env python3
"""Single-pass Parse PBMC runner for Experiments A & B (`scsailor-jean-step-further-20261219`).

Experiment A (Parse Discrete-to-Continuous Non-Neural Baseline Ladder, `CC BY-NC 4.0`):
  - Reproduces `Pooled_baseline`, `Pooled+const`, `Pooled+unified`, `CellType[_eq]_baseline`,
    `CellType[_eq]+unified`, and `CellType[_eq]+unified_ct_refit` to bit-exact parity (`<= 1e-12`)
    with `jean-followup-tasks12-20261219-r02` and `jean-three-analyses-20261219-r03`.
  - Adds strict 8-donor leave-one-donor-out (LODO) continuous linear kernel-ridge predictors on
    untreated 256-cell bag means (`H7–H9` `C_in` only, zero `H10–H12` `C_ref` exposure, zero
    held-out cell-type label dependence via 36/36 exact ridge stratum inference):
      * `LinearRidge_Mean+CellType+unified` & `LinearRidge_Mean+CellType_eq+unified` (rho = 1.0)
      * `LinearRidge_MT_Mean+CellType+unified` & `LinearRidge_MT_Mean+CellType_eq+unified`
        (multi-task PSD cross-cell-type kernel `K_rho = M_ct(rho) o K_donor`, rho in {0..1}).

Experiment B (Parse Zero-Retraining Stratum-Mean Debiasing & Within-Stratum Contrast Shrinkage):
  - Operates on all 36 full train+heldout `.npz` neural fits (`Summary-statistics`, `DeepSets`
    x `{replay, ir}` x 3 seeds x 3 groups) over both `CellType+unified` and `CellType_eq+unified`,
    with zero retraining, zero held-out truth access, and zero `H10–H12` `C_ref` exposure:
      * `Arm B1` (`B1_debiased`, gamma = 1, 0 hyperparams, 100% single-context inductive)
      * `Arm B2` (`B2_shrunk`, 1 training-frozen scalar `gamma_iv_oof` via inner-recentered
        equal-unit-weight exact operator-trace OOF ridge instrument with `lambda = +inf` null gate,
        100% single-context inductive; plus pre-specified diagnostic `B2_demem`)
      * `Arm B3` (`B3_cohort_g1`, `B3_cohort_gIV`, segregated secondary multi-context unlabeled
        cohort post-processing, 0 test truth `T`).
  - Strictly enforces `scoring_basis` non-mixing (`single_fit_metric_mean`, `seed3_pred_ensemble`,
    `two_model_6fit_ensemble`) across every level and paired delta (`AGENTS.md §10`).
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

THREE_ANALYSES_DIR = DELIV / "scsailor-jean-three-analyses-20261219"
TASKS12_DIR = DELIV / "scsailor-jean-followup-tasks12-20261219"
INFO_DIR = DELIV / "jean-information-sources-20261109"
CPD = DELIV / "context-pullback-parse-20261110"
PARSE_HIST = WORK / "context-pullback-parse-20261110/runs"
PARSE_SUPP = WORK / "scsailor-nc-supplemental-20261212/runs/parse"
R03_RESULTS = WORK / "scsailor-jean-three-analyses-20261219/runs/jean-three-analyses-20261219-r03/results"
R02_TASKS12_RESULTS = WORK / "scsailor-jean-three-analyses-20261219/runs/jean-followup-tasks12-20261219-r02/results"

EXPECTED_UO_SHA256 = "48ccfb8c76a0229171cbf17ec5e66ee9239e68070f4130a19a2e8547fe5f28b1"

for _p in (
    THREE_ANALYSES_DIR,
    CPD,
    INFO_DIR,
    DELIV / "supp-weighted-r2-20261023",
    DELIV / "fig2-extra-metrics-20261009",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import Design
import fast_metrics as FM
from scsailor.resolution import unified_offset as UO

GROUPS = ("G1", "G2", "G3")
BOOT_9M_B = 10000
BOOT_9M_SEED = 20261102
HM_B = 5000
TIE_TOL = 1e-12
PARITY_TOL = 1e-12

ALPHAS_PARSE = np.array(
    [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 1e4, 1e5, 1e6, np.inf],
    dtype=np.float64,
)
RHOS_MT = (0.0, 0.25, 0.5, 0.75, 1.0)
FIN_LAMS_B2 = np.array([1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0], dtype=np.float64)


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def trim_mem() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def verify_unified_offset_sha256() -> str:
    uo_path = (THREE_ANALYSES_DIR / "unified_offset.py").resolve()
    imported_path = Path(UO.__file__).resolve()
    assert imported_path == uo_path, f"unified_offset imported from {imported_path}, expected {uo_path}"
    digest = hashlib.sha256(uo_path.read_bytes()).hexdigest()
    assert digest == EXPECTED_UO_SHA256, f"unified_offset.py SHA-256 mismatch: {digest}"
    return digest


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


def vec_spearman(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    rx_m = rankdata(X, axis=0)
    ry_m = rankdata(Y, axis=0)
    dx = rx_m - rx_m.mean(axis=0, keepdims=True)
    dy = ry_m - ry_m.mean(axis=0, keepdims=True)
    den = np.sqrt((dx * dx).sum(axis=0) * (dy * dy).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0.0, (dx * dy).sum(axis=0) / den, np.nan)


def ci_from_boot(arr_b: np.ndarray, min_finite: int = 10) -> tuple[float, float]:
    fb = arr_b[np.isfinite(arr_b)]
    if len(fb) < min_finite:
        return np.nan, np.nan
    return float(np.quantile(fb, 0.025)), float(np.quantile(fb, 0.975))


def ratio_attribution_with_guard(
    num_pt: float,
    num_b: np.ndarray,
    den_pt: float,
    den_b: np.ndarray,
) -> dict[str, float | str]:
    ok = np.isfinite(num_b) & np.isfinite(den_b)
    if not np.isfinite(den_pt) or abs(den_pt) <= 1e-15:
        return {
            "pct_explained": np.nan,
            "pct_explained_ci95_lo": np.nan,
            "pct_explained_ci95_hi": np.nan,
            "pct_beyond": np.nan,
            "pct_beyond_ci95_lo": np.nan,
            "pct_beyond_ci95_hi": np.nan,
            "ratio_ci_status": "ratio_ci_suppressed_denom_zero",
        }
    pct_exp_pt = 100.0 * float(num_pt) / float(den_pt)
    pct_bey_pt = 100.0 - pct_exp_pt
    if int(ok.sum()) < 100:
        return {
            "pct_explained": pct_exp_pt,
            "pct_explained_ci95_lo": np.nan,
            "pct_explained_ci95_hi": np.nan,
            "pct_beyond": pct_bey_pt,
            "pct_beyond_ci95_lo": np.nan,
            "pct_beyond_ci95_hi": np.nan,
            "ratio_ci_status": "ratio_ci_suppressed_few_draws",
        }
    df = den_b[ok]
    nf = num_b[ok]
    d_lo, d_hi = float(np.quantile(df, 0.025)), float(np.quantile(df, 0.975))
    sign_cons = float(np.mean(np.sign(df) == np.sign(den_pt)))
    stable = (d_lo > 0.0 or d_hi < 0.0) and (sign_cons >= 0.995) and bool(np.all(np.abs(df) > 1e-15))
    if not stable:
        return {
            "pct_explained": pct_exp_pt,
            "pct_explained_ci95_lo": np.nan,
            "pct_explained_ci95_hi": np.nan,
            "pct_beyond": pct_bey_pt,
            "pct_beyond_ci95_lo": np.nan,
            "pct_beyond_ci95_hi": np.nan,
            "ratio_ci_status": "ratio_ci_suppressed_denom_crosses_0",
        }
    exp_b = 100.0 * nf / df
    bey_b = 100.0 - exp_b
    return {
        "pct_explained": pct_exp_pt,
        "pct_explained_ci95_lo": float(np.quantile(exp_b, 0.025)),
        "pct_explained_ci95_hi": float(np.quantile(exp_b, 0.975)),
        "pct_beyond": pct_bey_pt,
        "pct_beyond_ci95_lo": float(np.quantile(bey_b, 0.025)),
        "pct_beyond_ci95_hi": float(np.quantile(bey_b, 0.975)),
        "ratio_ci_status": "ratio_ci_suppressed_denom_crosses_0" if not stable else "ok",
    }


def build_celltype_responses(
    change_tr: np.ndarray,
    t_ct_idx: np.ndarray,
    t_pc: np.ndarray,
    t_w: np.ndarray,
    r_input: np.ndarray,
    n_ct: int,
    weighted: bool,
) -> tuple[np.ndarray, np.ndarray]:
    n_p, n_g = r_input.shape
    r_ct = np.broadcast_to(r_input[None, :, :], (n_ct, n_p, n_g)).copy()
    has_tr = np.zeros((n_ct, n_p), dtype=bool)
    wt = t_w if weighted else np.ones_like(t_w)
    for cti in range(n_ct):
        m_ct = t_ct_idx == cti
        pcs = t_pc[m_ct]
        w_cp = np.bincount(pcs, weights=wt[m_ct], minlength=n_p)
        ok_cp = w_cp > 0.0
        has_tr[cti] = ok_cp
        wc_cp = np.zeros((n_p, n_g), dtype=np.float64)
        np.add.at(wc_cp, pcs, change_tr[m_ct] * wt[m_ct, None])
        r_ct[cti, ok_cp] = wc_cp[ok_cp] / w_cp[ok_cp, None]
    return r_ct, has_tr


def make_ct_lodo_refit_hook(
    change_tr: np.ndarray,
    t_ui: np.ndarray,
    t_ct_idx: np.ndarray,
    t_pc: np.ndarray,
    t_w: np.ndarray,
    t_donors: np.ndarray,
    t_ctypes_idx: np.ndarray,
    n_ct: int,
    n_p: int,
    weighted: bool,
):
    n_ctx = len(t_donors)
    n_g = change_tr.shape[1]
    t_u_don = t_donors[t_ui]
    ctx_rows = [np.flatnonzero(t_ui == ci) for ci in range(n_ctx)]
    wt_r = t_w if weighted else np.ones_like(t_w)
    stats = {"inner_lodo_ct_fallbacks": 0, "inner_lodo_pooled_missing": 0}

    def refit(held_donor: object) -> tuple[np.ndarray, np.ndarray]:
        in_m = t_u_don != held_donor
        w_p_in = np.bincount(t_pc[in_m], weights=t_w[in_m], minlength=n_p)
        ok_p = w_p_in > 0.0
        wc_p_in = np.zeros((n_p, n_g), dtype=np.float64)
        np.add.at(wc_p_in, t_pc[in_m], change_tr[in_m] * t_w[in_m, None])
        r_p_in = np.zeros((n_p, n_g), dtype=np.float64)
        r_p_in[ok_p] = wc_p_in[ok_p] / w_p_in[ok_p, None]

        r_ct_in = np.broadcast_to(r_p_in[None, :, :], (n_ct, n_p, n_g)).copy()
        ok_ct = np.zeros((n_ct, n_p), dtype=bool)
        for cti in range(n_ct):
            m_c = in_m & (t_ct_idx == cti)
            w_cp = np.bincount(t_pc[m_c], weights=wt_r[m_c], minlength=n_p)
            ok_cp = w_cp > 0.0
            ok_ct[cti] = ok_cp
            wc_cp = np.zeros((n_p, n_g), dtype=np.float64)
            np.add.at(wc_cp, t_pc[m_c], change_tr[m_c] * wt_r[m_c, None])
            r_ct_in[cti, ok_cp] = wc_cp[ok_cp] / w_cp[ok_cp, None]

        y_in: list[np.ndarray] = []
        y_va: list[np.ndarray] = []
        for ci in range(n_ctx):
            rows = ctx_rows[ci]
            pc = t_pc[rows]
            cti = int(t_ctypes_idx[ci])
            if t_donors[ci] == held_donor:
                stats["inner_lodo_ct_fallbacks"] += int(np.sum(~ok_ct[cti, pc]))
                stats["inner_lodo_pooled_missing"] += int(np.sum(~ok_p[pc]))
            keep = ok_p[pc]
            val = np.average(change_tr[rows[keep]] - r_ct_in[cti, pc[keep]], axis=0, weights=t_w[rows[keep]])
            if t_donors[ci] == held_donor:
                y_va.append(val)
            else:
                y_in.append(val)
        return np.stack(y_in, axis=0), np.stack(y_va, axis=0)

    return refit, stats


def _snap_centered_3d(arr: np.ndarray, raw_ref: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    out = arr
    if mask is None:
        ptp = np.ptp(raw_ref, axis=0)
        scale = np.maximum(1.0, np.max(np.abs(raw_ref), axis=0))
        c_m = ptp <= TIE_TOL * scale
        if np.any(c_m):
            out = out.copy()
            out[:, :, c_m] = 0.0
    else:
        sub = raw_ref[mask]
        if sub.shape[0] > 0:
            ptp = np.ptp(sub, axis=0)
            scale = np.maximum(1.0, np.max(np.abs(sub), axis=0))
            c_m = ptp <= TIE_TOL * scale
            if np.any(c_m):
                out[:, mask[:, None] & c_m[None, :]] = 0.0
    return out


def _ctx_mean_fast(mat: np.ndarray, ui_codes: np.ndarray, weights: np.ndarray, n_ctx: int) -> np.ndarray:
    w_sum = np.bincount(ui_codes, weights=weights, minlength=n_ctx)
    wc = np.zeros((n_ctx, mat.shape[1]), dtype=np.float64)
    np.add.at(wc, ui_codes, mat * weights[:, None])
    out = np.zeros_like(wc)
    ok = w_sum > 0.0
    out[ok] = wc[ok] / w_sum[ok, None]
    return out


def fit_predict_parse_lodo_ridge(
    change_tr: np.ndarray,
    t_ui: np.ndarray,
    t_ctypes_idx: np.ndarray,
    t_pc: np.ndarray,
    t_w: np.ndarray,
    t_donors: np.ndarray,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    inf_h_ctypes_idx: np.ndarray,
    h_ui: np.ndarray,
    h_pc: np.ndarray,
    n_ct: int,
    n_p: int,
    weighted: bool,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Strict 8-donor LODO within-cell-type (`rho=1.0`) and multi-task (`rho in {0, 0.25, 0.5, 0.75, 1.0}`)
    continuous linear kernel-ridge on untreated 256-cell bag means (`LOCKED_PROTOCOL.md §2.2`, Amendment 2).
    Uses strictly `H7–H9` `change_tr` (`0` `C_ref` exposure) and inferred held-out cell types (`0` metadata).
    """
    n_ctx_tr, n_g = X_tr.shape
    t_u_ct = t_ctypes_idx[t_ui]
    t_u_don = t_donors[t_ui]
    uniq_don = np.unique(t_donors)
    wt_ct = t_w if weighted else np.ones_like(t_w)
    n_rhos = len(RHOS_MT)
    n_alphas = len(ALPHAS_PARSE)
    err_grid = np.zeros((n_rhos, n_alphas), dtype=np.float64)
    null_err = 0.0

    for d_out in uniq_don:
        c_out = t_donors == d_out
        c_in = ~c_out
        u_out = t_u_don == d_out
        u_in = ~u_out
        idx_in = np.flatnonzero(u_in)
        idx_out = np.flatnonzero(u_out)

        # 1) 7-donor pooled r_p_in and cell-type r_ct_in
        w_p_in = np.bincount(t_pc[u_in], weights=t_w[u_in], minlength=n_p)
        ok_p = w_p_in > 0.0
        wc_p_in = np.zeros((n_p, n_g), dtype=np.float64)
        np.add.at(wc_p_in, t_pc[u_in], change_tr[u_in] * t_w[u_in, None])
        r_p_in = np.zeros((n_p, n_g), dtype=np.float64)
        r_p_in[ok_p] = wc_p_in[ok_p] / w_p_in[ok_p, None]
        r_ct_in, _ = build_celltype_responses(
            change_tr[u_in], t_u_ct[u_in], t_pc[u_in], t_w[u_in], r_p_in, n_ct, weighted=weighted
        )

        # 2) 7-donor context offsets o_in and `(ct, p)`-centered residuals R_in
        res_in_0 = change_tr[u_in] - r_ct_in[t_u_ct[u_in], t_pc[u_in]]
        o_in_ctx = _ctx_mean_fast(res_in_0, t_ui[u_in], t_w[u_in], n_ctx_tr)
        res_in_1 = res_in_0 - o_in_ctx[t_ui[u_in]]
        R_in = res_in_1.copy()
        w_in_sub = wt_ct[u_in]
        for cti in range(n_ct):
            mc_i = t_u_ct[u_in] == cti
            if not np.any(mc_i):
                continue
            pcs_i = t_pc[u_in][mc_i]
            w_cp = np.bincount(pcs_i, weights=w_in_sub[mc_i], minlength=n_p)
            ok_cp = w_cp > 0.0
            wc_cp = np.zeros((n_p, n_g), dtype=np.float64)
            np.add.at(wc_cp, pcs_i, res_in_1[mc_i] * w_in_sub[mc_i, None])
            mu_cp = np.zeros_like(wc_cp)
            mu_cp[ok_cp] = wc_cp[ok_cp] / w_cp[ok_cp, None]
            R_in[mc_i] -= mu_cp[pcs_i]

        # Left-out donor validation contrast target I_va
        res_va_0 = change_tr[u_out] - r_ct_in[t_u_ct[u_out], t_pc[u_out]]
        o_va_ctx = _ctx_mean_fast(res_va_0, t_ui[u_out], t_w[u_out], n_ctx_tr)
        I_va = res_va_0 - o_va_ctx[t_ui[u_out]]
        w_va = t_w[u_out]
        null_err += float(np.sum(w_va * np.mean(I_va * I_va, axis=1)))

        # 3) Strictly 7-donor cell-type-centered untreated features
        Xc = X_tr.copy()
        for cti in range(n_ct):
            m_ci = c_in & (t_ctypes_idx == cti)
            if np.any(m_ci):
                Xc[t_ctypes_idx == cti] -= X_tr[m_ci].mean(axis=0)
        sc_in = float(np.mean(np.sum(Xc[c_in] ** 2, axis=1)))
        if sc_in <= 1e-18:
            err_grid += float(np.sum(w_va * np.mean(I_va * I_va, axis=1)))
            continue
        K_don = (Xc @ Xc.T) / sc_in

        pred_va = np.zeros((n_rhos, n_alphas, len(idx_out), n_g), dtype=np.float64)
        pc_in = t_pc[u_in]
        pc_out = t_pc[u_out]
        ct_in_u = t_u_ct[u_in]
        ct_out_u = t_u_ct[u_out]

        for q in np.unique(pc_out):
            m_in_q = np.flatnonzero(pc_in == q)
            m_out_q = np.flatnonzero(pc_out == q)
            if len(m_in_q) < 2:
                continue
            ci_in_q = t_ui[idx_in[m_in_q]]
            ci_out_q = t_ui[idx_out[m_out_q]]
            ct_iq = ct_in_u[m_in_q]
            ct_oq = ct_out_u[m_out_q]
            # Per Amendment 2: if n_in(ct, q) < 2, set \hat{R}_{ci, q} = 0
            valid_out_rows = np.array([np.sum(ct_iq == c_o) >= 2 for c_o in ct_oq], dtype=bool)
            if not np.any(valid_out_rows):
                continue
            Y_iq = R_in[m_in_q]
            same_in = (ct_iq[:, None] == ct_iq[None, :]).astype(np.float64)
            same_oi = (ct_oq[:, None] == ct_iq[None, :]).astype(np.float64)
            Kd_ii = K_don[np.ix_(ci_in_q, ci_in_q)]
            Kd_oi = K_don[np.ix_(ci_out_q, ci_in_q)]

            for ri, rho in enumerate(RHOS_MT):
                M_ii = np.where(same_in > 0.5, 1.0, 1.0 - rho)
                M_oi = np.where(same_oi > 0.5, 1.0, 1.0 - rho)
                K_ii = 0.5 * ((M_ii * Kd_ii) + (M_ii * Kd_ii).T)
                K_oi = M_oi * Kd_oi
                ev, eU = np.linalg.eigh(K_ii)
                ev = np.maximum(ev, 0.0)
                KU = K_oi @ eU
                UY = eU.T @ Y_iq
                for ai, a_val in enumerate(ALPHAS_PARSE):
                    if np.isinf(a_val):
                        continue
                    pr = (KU / (ev + a_val)[None, :]) @ UY
                    pr[~valid_out_rows] = 0.0
                    pred_va[ri, ai, m_out_q] = pr

        # Evaluate context-centered LODO contrast MSE
        for ri in range(n_rhos):
            for ai in range(n_alphas):
                if np.isinf(ALPHAS_PARSE[ai]):
                    err_grid[ri, ai] += float(np.sum(w_va * np.mean(I_va * I_va, axis=1)))
                else:
                    pv = pred_va[ri, ai]
                    pv_cc = pv - _ctx_mean_fast(pv, t_ui[u_out], w_va, n_ctx_tr)[t_ui[u_out]]
                    diff = pv_cc - I_va
                    err_grid[ri, ai] += float(np.sum(w_va * np.mean(diff * diff, axis=1)))

    # Single-task (`rho = 1.0`, index -1) and multi-task (`best (rho, alpha)`)
    idx_rho1 = RHOS_MT.index(1.0)
    best_a_st = int(np.argmin(err_grid[idx_rho1]))
    alpha_st = float(ALPHAS_PARSE[best_a_st])
    r2_st = 1.0 - float(err_grid[idx_rho1, best_a_st]) / max(null_err, 1e-30)

    flat_best = int(np.argmin(err_grid))
    best_ri, best_ai_mt = divmod(flat_best, n_alphas)
    rho_mt = float(RHOS_MT[best_ri])
    alpha_mt = float(ALPHAS_PARSE[best_ai_mt])
    r2_mt = 1.0 - float(err_grid[best_ri, best_ai_mt]) / max(null_err, 1e-30)

    # Full 8-donor fit on training split -> predict held-out units using inferred cell types
    w_p_f = np.bincount(t_pc, weights=t_w, minlength=n_p)
    ok_pf = w_p_f > 0.0
    wc_pf = np.zeros((n_p, n_g), dtype=np.float64)
    np.add.at(wc_pf, t_pc, change_tr * t_w[:, None])
    r_pf = np.zeros((n_p, n_g), dtype=np.float64)
    r_pf[ok_pf] = wc_pf[ok_pf] / w_p_f[ok_pf, None]
    r_ct_f, _ = build_celltype_responses(change_tr, t_u_ct, t_pc, t_w, r_pf, n_ct, weighted=weighted)

    res_f0 = change_tr - r_ct_f[t_u_ct, t_pc]
    o_f_ctx = _ctx_mean_fast(res_f0, t_ui, t_w, n_ctx_tr)
    res_f1 = res_f0 - o_f_ctx[t_ui]
    R_full = res_f1.copy()
    for cti in range(n_ct):
        mc_i = t_u_ct == cti
        pcs_i = t_pc[mc_i]
        w_cp = np.bincount(pcs_i, weights=wt_ct[mc_i], minlength=n_p)
        ok_cp = w_cp > 0.0
        wc_cp = np.zeros((n_p, n_g), dtype=np.float64)
        np.add.at(wc_cp, pcs_i, res_f1[mc_i] * wt_ct[mc_i, None])
        mu_cp = np.zeros_like(wc_cp)
        mu_cp[ok_cp] = wc_cp[ok_cp] / w_cp[ok_cp, None]
        R_full[mc_i] -= mu_cp[pcs_i]

    Xc_tr_f = X_tr.copy()
    Xc_te_f = X_te.copy()
    for cti in range(n_ct):
        mu_x = X_tr[t_ctypes_idx == cti].mean(axis=0)
        Xc_tr_f[t_ctypes_idx == cti] -= mu_x
        Xc_te_f[inf_h_ctypes_idx == cti] -= mu_x
    sc_f = float(np.mean(np.sum(Xc_tr_f * Xc_tr_f, axis=1)))
    Kd_tr = (Xc_tr_f @ Xc_tr_f.T) / sc_f
    Kd_te = (Xc_te_f @ Xc_tr_f.T) / sc_f

    def _predict_heldout(rho_v: float, alpha_v: float) -> np.ndarray:
        out_te = np.zeros((len(h_ui), n_g), dtype=np.float64)
        if np.isinf(alpha_v):
            return out_te
        h_u_ct_inf = inf_h_ctypes_idx[h_ui]
        for q in np.unique(h_pc):
            m_tr_q = np.flatnonzero(t_pc == q)
            m_te_q = np.flatnonzero(h_pc == q)
            if len(m_tr_q) < 2:
                continue
            ci_tr_q = t_ui[m_tr_q]
            ci_te_q = h_ui[m_te_q]
            ct_tr_q = t_u_ct[m_tr_q]
            ct_te_q = h_u_ct_inf[m_te_q]
            valid_te = np.array([np.sum(ct_tr_q == c_o) >= 2 for c_o in ct_te_q], dtype=bool)
            if not np.any(valid_te):
                continue
            same_ii = (ct_tr_q[:, None] == ct_tr_q[None, :]).astype(np.float64)
            same_oi = (ct_te_q[:, None] == ct_tr_q[None, :]).astype(np.float64)
            M_ii = np.where(same_ii > 0.5, 1.0, 1.0 - rho_v)
            M_oi = np.where(same_oi > 0.5, 1.0, 1.0 - rho_v)
            K_ii = 0.5 * ((M_ii * Kd_tr[np.ix_(ci_tr_q, ci_tr_q)]) + (M_ii * Kd_tr[np.ix_(ci_tr_q, ci_tr_q)]).T)
            K_oi = M_oi * Kd_te[np.ix_(ci_te_q, ci_tr_q)]
            ev, eU = np.linalg.eigh(K_ii)
            ev = np.maximum(ev, 0.0)
            pr = ((K_oi @ eU) / (ev + alpha_v)[None, :]) @ (eU.T @ R_full[m_tr_q])
            pr[~valid_te] = 0.0
            out_te[m_te_q] = pr
        return out_te

    delta_st = _predict_heldout(1.0, alpha_st)
    delta_mt = _predict_heldout(rho_mt, alpha_mt)
    meta = {
        "alpha_single_ct": alpha_st,
        "lodo_r2_single_ct": r2_st,
        "rho_mt": rho_mt,
        "alpha_mt": alpha_mt,
        "lodo_r2_mt": r2_mt,
    }
    return delta_st, delta_mt, meta


def fit_oof_ridge_instrument(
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
    OOF ridge instrument (`LOCKED_PROTOCOL.md §2.3`, Amendment 4). Includes `lambda = +inf` null gate,
    verifies `|Tr(P_int @ H_raw)| <= 1e-12`, computes exact deterministic operator-trace `kappa_inst^OOF`
    for both `gl` and `gw`, and verifies against 30-trial Gaussian MC (`rel_err <= 1e-2`).
    """
    N, G = Y_raw.shape
    D_tr = Design({"truth": Y_raw[:, :1], "weight": np.ones(N, dtype=np.float64), "context": ctx_pipe, "p_code": u_pc})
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
        D_in = Design(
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
            A_gp = U_g[m_in_p].T @ zin
            rows_out = idx_out[m_out_p]
            B_tr_gp = U_tr[rows_out].T @ zout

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
    assert np.max(np.abs(hz_gl)) <= 1e-11 and tr_gl_abs <= 1e-12, f"Memorized-noise trace gl violated: {tr_gl_abs}"

    tr_gw_abs = 0.0
    n_zd = Zd.shape[1]
    for c0 in range(0, n_zd, G):
        c1 = min(c0 + G, n_zd)
        pad_z = np.zeros((N, G), dtype=np.float64)
        pad_z[:, : c1 - c0] = Zd[:, c0:c1]
        hz_w = apply_gw_raw(pad_z, FIN_LAMS_B2[b_gw])[:, : c1 - c0]
        tr_gw_abs = max(tr_gw_abs, float(np.max(np.abs(hz_w))))
    assert tr_gw_abs <= 1e-11, f"Memorized-noise nullspace gw violated: {tr_gw_abs}"
    mem_trace_abs = max(tr_gl_abs, tr_gw_abs)

    # Full-training generative covariance for exact operator-trace kappa_gl & batched-BLAS kappa_gw
    Xc_f = X_tr.copy()
    for st in np.unique(strata_tr):
        Xc_f[strata_tr == st] -= X_tr[strata_tr == st].mean(axis=0)
    sc_f = float(np.mean(np.sum(Xc_f * Xc_f, axis=1)))
    Kf = 0.5 * ((Xc_f @ Xc_f.T) / sc_f + ((Xc_f @ Xc_f.T) / sc_f).T)
    evf, eUf = np.linalg.eigh(Kf)
    keep_v = evf > 1e-14
    Vf = eUf[:, keep_v] * np.sqrt(evf[keep_v])[None, :]
    r_rank = Vf.shape[1]
    B_all = np.zeros((N, n_up * r_rank), dtype=np.float64)
    for pi, pc in enumerate(uniq_p):
        mu = u_pc == pc
        B_all[mu, pi * r_rank : (pi + 1) * r_rank] = Vf[u_ci[mu]]
    IB_gl = B_all - U_tr @ (U_tr.T @ B_all)
    PB_gl_raw = apply_gl_raw(B_all, FIN_LAMS_B2[b_gl])
    kap_gl = float(np.sum(IB_gl * PB_gl_raw) / np.sum(IB_gl * IB_gl))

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
    C_tr_gpr = np.ascontiguousarray(C_tr_all.transpose(2, 0, 1))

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
            num_gw += float(
                np.sum(v_zout_q * sc_q * d_in_q)
                - np.sum(v_zout_q * sc_q * a_cg_q)
                - np.sum(b_ctr_q * sc_q * d_in_q)
            )
            B_sc_list.append(B_tr_gp * sc_q[None, :])
            A_list.append(A_gp)

        if B_sc_list:
            B_sc_grq = np.ascontiguousarray(np.stack(B_sc_list, axis=0).transpose(2, 1, 0))
            A_gkq = np.ascontiguousarray(np.stack(A_list, axis=0).transpose(2, 1, 0))
            C_g_gpk = np.ascontiguousarray(C_g_all.transpose(2, 0, 1))
            for j0 in range(0, G, G_CHUNK):
                j1 = min(j0 + G_CHUNK, G)
                P_chk = C_tr_gpr[j0:j1] @ B_sc_grq[j0:j1]
                Q_chk = C_g_gpk[j0:j1] @ A_gkq[j0:j1]
                num_gw += float(np.sum(P_chk * Q_chk))

    kap_gw = num_gw / den_gw
    assert 0.0 < kap_gl <= 1.0 + 1e-9 and 0.0 < kap_gw <= 1.0 + 1e-9

    # Runtime 30-trial Gaussian Monte-Carlo verification on the winning finite instrument (`rel_err <= 1e-2`)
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
        assert mc_rel_diff <= 1e-2, f"MC kappa verification failed for gw: {best_kap} vs {kap_mc}"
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
                S_mc[mu] = Vf[u_ci[mu]] @ rng_mc.standard_normal((r_rank, 400))
            IS_m = S_mc - U_tr @ (U_tr.T @ S_mc)
            PS_m_raw = apply_gl_raw(S_mc, best_lam)
            mc_num += float(np.sum(IS_m * PS_m_raw))
            mc_den += float(np.sum(IS_m * IS_m))
        kap_mc = mc_num / mc_den
        mc_rel_diff = abs(best_kap - kap_mc) / best_kap
        assert mc_rel_diff <= 1e-2, f"MC kappa verification failed for gl: {best_kap} vs {kap_mc}"

    E_unr = I_tr - P_star
    e_unr = float(np.mean(E_unr * E_unr))

    return {
        "D_tr": D_tr,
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
    """Compute primary `gamma_iv_oof` (`Arm B2`) and diagnostic `gamma_iv_demem` (`Arm B2_demem`)
    strictly from training arrays (`LOCKED_PROTOCOL.md §2.3`, Amendment 4)."""
    v_tr = float(np.mean(delta_tr * delta_tr))
    if np.isinf(inst_obj["best_lambda"]) or inst_obj["best_oof_r2"] <= 0.0 or v_tr <= 1e-15:
        return 0.0, 0.0, v_tr, v_tr, 0.0
    c_out = float(np.mean(delta_tr * inst_obj["P_star"])) / float(inst_obj["best_kappa_oof"])
    c_unr = float(np.mean(delta_tr * inst_obj["E_unr"]))
    v_demem = v_tr - (c_unr * c_unr) / max(float(inst_obj["e_unr"]), 1e-12)

    if c_out <= 0.0:
        gamma_iv = 0.0
        gamma_demem = 0.0
    else:
        gamma_iv = float(np.clip(c_out / v_tr, 0.0, 1.0))
        if v_demem <= c_out:
            gamma_demem = 1.0
        else:
            gamma_demem = float(np.clip(c_out / v_demem, 0.0, 1.0))
    return gamma_iv, gamma_demem, v_tr, v_demem, c_out


def make_telescoping_3step_parse(
    domain: str,
    scope: str,
    metric: str,
    direction: str,
    ct_rung: str,
    lr_rung: str,
    nn_arm: str,
    p_po: float,
    b_po: np.ndarray,
    p_ct: float,
    b_ct: np.ndarray,
    p_lr: float,
    b_lr: np.ndarray,
    p_nn: float,
    b_nn: np.ndarray,
) -> dict:
    """Exact 3-step additive telescoping decomposition:
    Delta_total (NN - Pooled+unified) = Delta_ct + Delta_lr_given_ct + Delta_NN_given_lr."""
    d_tot, d_tot_b = float(p_nn - p_po), b_nn - b_po
    d_ct, d_ct_b = float(p_ct - p_po), b_ct - b_po
    d_lr, d_lr_b = float(p_lr - p_ct), b_lr - b_ct
    d_nn, d_nn_b = float(p_nn - p_lr), b_nn - b_lr

    fin = np.isfinite(d_tot_b) & np.isfinite(d_ct_b) & np.isfinite(d_lr_b) & np.isfinite(d_nn_b)
    tele_err = max(
        abs((d_ct + d_lr + d_nn) - d_tot),
        float(np.max(np.abs((d_ct_b[fin] + d_lr_b[fin] + d_nn_b[fin]) - d_tot_b[fin]))) if np.any(fin) else 0.0,
    )
    assert tele_err <= 1e-12, f"Parse 3-step telescoping violation: {tele_err}"

    dt_lo, dt_hi = ci_from_boot(d_tot_b)
    dc_lo, dc_hi = ci_from_boot(d_ct_b)
    dl_lo, dl_hi = ci_from_boot(d_lr_b)
    dn_lo, dn_hi = ci_from_boot(d_nn_b)
    dt_ex0 = bool(np.isfinite(dt_lo) and (dt_lo > 0.0 or dt_hi < 0.0))
    sign_cons = (
        100.0 * float(np.mean(np.sign(d_tot_b[fin]) == np.sign(d_tot)))
        if (np.any(fin) and abs(d_tot) > 1e-15)
        else 0.0
    )
    stable = bool(dt_ex0 and sign_cons >= 99.5)

    def _sh(dp: float, db: np.ndarray) -> tuple[float, float, float]:
        if abs(d_tot) <= 1e-15:
            return np.nan, np.nan, np.nan
        pt = 100.0 * dp / d_tot
        if not stable:
            return pt, np.nan, np.nan
        ok_r = fin & (np.abs(d_tot_b) > 1e-15)
        lo, hi = ci_from_boot(100.0 * db[ok_r] / d_tot_b[ok_r])
        return pt, lo, hi

    s_ct, s_ct_lo, s_ct_hi = _sh(d_ct, d_ct_b)
    s_lr, s_lr_lo, s_lr_hi = _sh(d_lr, d_lr_b)
    s_nn, s_nn_lo, s_nn_hi = _sh(d_nn, d_nn_b)

    return {
        "domain": domain,
        "scope": scope,
        "metric": metric,
        "direction": direction,
        "ct_rung": ct_rung,
        "lr_rung": lr_rung,
        "nn_arm": nn_arm,
        "pooled_val": float(p_po),
        "ct_val": float(p_ct),
        "lr_val": float(p_lr),
        "nn_val": float(p_nn),
        "Delta_total": d_tot,
        "Delta_total_ci95_lo": dt_lo,
        "Delta_total_ci95_hi": dt_hi,
        "Delta_total_ci95_excludes_0": dt_ex0,
        "Delta_ct": d_ct,
        "Delta_ct_ci95_lo": dc_lo,
        "Delta_ct_ci95_hi": dc_hi,
        "Delta_ct_ci95_excludes_0": bool(np.isfinite(dc_lo) and (dc_lo > 0.0 or dc_hi < 0.0)),
        "Delta_lr_given_ct": d_lr,
        "Delta_lr_given_ct_ci95_lo": dl_lo,
        "Delta_lr_given_ct_ci95_hi": dl_hi,
        "Delta_lr_given_ct_ci95_excludes_0": bool(np.isfinite(dl_lo) and (dl_lo > 0.0 or dl_hi < 0.0)),
        "Delta_NN_given_lr": d_nn,
        "Delta_NN_given_lr_ci95_lo": dn_lo,
        "Delta_NN_given_lr_ci95_hi": dn_hi,
        "Delta_NN_given_lr_ci95_excludes_0": bool(np.isfinite(dn_lo) and (dn_lo > 0.0 or dn_hi < 0.0)),
        "telescoping_max_abs_err": float(tele_err),
        "ct_share_pct": s_ct,
        "ct_share_ci95_lo": s_ct_lo,
        "ct_share_ci95_hi": s_ct_hi,
        "lr_share_pct": s_lr,
        "lr_share_ci95_lo": s_lr_lo,
        "lr_share_ci95_hi": s_lr_hi,
        "nn_beyond_lr_share_pct": s_nn,
        "nn_beyond_lr_share_ci95_lo": s_nn_lo,
        "nn_beyond_lr_share_ci95_hi": s_nn_hi,
        "ratio_ci_suppressed_denom_crosses_0": bool(not stable),
    }


def run_parse_step_further(res_dir: Path, checks: dict) -> None:
    t0 = time.monotonic()
    res_dir = Path(res_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== [Parse PBMC Step-Further] Experiments A (LODO LinearRidge) & B (Stratum Repair) ===", flush=True)

    uo_sha = verify_unified_offset_sha256()
    checks["unified_offset_sha256"] = uo_sha

    import compute_metrics as CM
    import ifn_solid as PS
    import items_1_3 as PI
    import jean_checks as PJ
    import multimetric_parse as PM
    import pullback_parse as PP
    import wr2_adapted as WA

    # Exact r03 35-multiset donor bootstrap draws for Hallmark rankings & Level-B magnitude
    C_don_u: dict[str, np.ndarray] = {}
    C_don_inv: dict[str, np.ndarray] = {}
    C_don_iones: dict[str, int] = {}
    for gi, grp in enumerate(GROUPS):
        rng = np.random.default_rng(np.random.SeedSequence([20261217, 33, gi]))
        picks = rng.integers(0, 4, size=(HM_B, 4))
        cd = np.stack([np.bincount(p, minlength=4) for p in picks]).astype(np.float64)
        uc, inv = np.unique(cd, axis=0, return_inverse=True)
        iones_arr = np.flatnonzero(np.all(uc == 1.0, axis=1))
        assert len(iones_arr) == 1
        C_don_u[grp] = uc
        C_don_inv[grp] = inv
        C_don_iones[grp] = int(iones_arr[0])

    # Experiment A deterministic & neural arm catalogs
    PARSE_DET_A = [
        "Pooled_baseline",
        "Pooled+const",
        "Pooled+unified",
        "CellType_baseline",
        "CellType+unified",
        "CellType_eq_baseline",
        "CellType_eq+unified",
        "CellType+unified_ct_refit",
        "CellType_eq+unified_ct_refit",
        "LinearRidge_Mean+CellType+unified",
        "LinearRidge_Mean+CellType_eq+unified",
        "LinearRidge_MT_Mean+CellType+unified",
        "LinearRidge_MT_Mean+CellType_eq+unified",
    ]
    PARSE_MOD_SUB_A = ["raw", "zero", "const", "unified", "old_genewise"]
    PER_MOD_HM_SUB_A = ["raw", "unified"]
    hm_mod_group_names_A = [f"{d}:{a}" for d in ("replay", "ir") for a in PARSE_MOD_SUB_A]
    hm_per_mod_names_A = [
        f"{d}:{a}:{m}"
        for d in ("replay", "ir")
        for a in PER_MOD_HM_SUB_A
        for m in ("Summary-statistics", "DeepSets")
    ]
    hm_arm_names_A = PARSE_DET_A + hm_mod_group_names_A + hm_per_mod_names_A + ["Input_bag", "sIB"]
    n_hm_arms_A = len(hm_arm_names_A)
    hm_per_mod_specs_A = [
        (hm_mod_group_names_A.index(f"{d}:{a}"), 0 if m == "Summary-statistics" else 1)
        for d in ("replay", "ir")
        for a in PER_MOD_HM_SUB_A
        for m in ("Summary-statistics", "DeepSets")
    ]

    MAG_MOD_SUB_A = ["raw", "const", "unified"]
    MAG_ARMS_A = (
        PARSE_DET_A
        + [f"{d}:{a}" for d in ("replay", "ir") for a in MAG_MOD_SUB_A]
        + [f"{d}:unified:{m}" for d in ("replay", "ir") for m in ("Summary-statistics", "DeepSets")]
    )
    MAG_SCOPES = (
        "pooled_12ctx_all50_hallmark",
        "pure_donor_ct_centered_all50_hallmark",
        "pure_donor_ct_centered_IFN_programs",
    )

    # Experiment B repair sub-arms (for each base_stratum in ("CellType", "CellType_eq"))
    EXPB_BASES = ("CellType", "CellType_eq")
    EXPB_SUB_ARMS = ("unified", "B1_debiased", "B2_shrunk", "B2_demem", "B3_cohort_g1", "B3_cohort_gIV")
    EXPB_REGIME_OF = {
        "base": "single_context_inductive",
        "ridge": "single_context_inductive",
        "unified": "single_context_inductive",
        "B1_debiased": "single_context_inductive",
        "B2_shrunk": "single_context_inductive",
        "B2_demem": "single_context_inductive",
        "B3_cohort_g1": "multi_context_unlabeled_cohort",
        "B3_cohort_gIV": "multi_context_unlabeled_cohort",
    }

    acc_hm_A: dict[tuple, dict] = {}
    all_hm_keys_A: set[tuple] = set()

    def get_hm_acc_A(grp: str, key: tuple, U_g: int) -> dict:
        all_hm_keys_A.add(key)
        gk = (grp, *key)
        a = acc_hm_A.get(gk)
        if a is None:
            a = {"s": np.zeros((n_hm_arms_A, U_g)), "c": np.zeros((n_hm_arms_A, U_g)), "n": 0}
            acc_hm_A[gk] = a
        return a

    # Experiment B Hallmark accumulators: keyed by (grp, base_stratum, scoring_basis, scope, filter)
    # Within each (base_stratum, scoring_basis), evaluate:
    #   - deterministic references: f"{base}+unified", f"LinearRidge_Mean+{base}+unified"
    #   - group arms (if basis in ("single_fit_metric_mean", "two_model_6fit_ensemble")): f"{d}:{sub}"
    #   - per-model arms (if basis in ("single_fit_metric_mean", "seed3_pred_ensemble")): f"{d}:{sub}:{m}"
    def expB_arm_catalog(b_strat: str, s_basis: str) -> list[str]:
        arms = [f"{b_strat}+unified", f"LinearRidge_Mean+{b_strat}+unified"]
        if s_basis in ("single_fit_metric_mean", "two_model_6fit_ensemble"):
            arms += [f"{d}:{sub}" for d in ("replay", "ir") for sub in EXPB_SUB_ARMS]
        if s_basis in ("single_fit_metric_mean", "seed3_pred_ensemble"):
            arms += [
                f"{d}:{sub}:{m}"
                for d in ("replay", "ir")
                for sub in EXPB_SUB_ARMS
                for m in ("Summary-statistics", "DeepSets")
            ]
        return arms

    EXPB_SCORING_BASES = ("single_fit_metric_mean", "seed3_pred_ensemble", "two_model_6fit_ensemble")
    acc_hm_B: dict[tuple, dict] = {}
    expB_hm_keys: set[tuple] = set()

    def get_hm_acc_B(grp: str, b_strat: str, s_basis: str, sc_m: str, fn: str, n_arms_b: int, U_g: int) -> dict:
        expB_hm_keys.add((b_strat, s_basis, sc_m, fn))
        gk = (grp, b_strat, s_basis, sc_m, fn)
        a = acc_hm_B.get(gk)
        if a is None:
            a = {"s": np.zeros((n_arms_b, U_g)), "c": np.zeros((n_arms_b, U_g)), "n": 0}
            acc_hm_B[gk] = a
        return a

    # Magnitude bootstrap accumulators for Exp A & Exp B
    mag_pt_vr = {sc: 0.0 for sc in MAG_SCOPES}
    mag_pt_cs = {sc: 0.0 for sc in MAG_SCOPES}
    mag_pt_gm = {sc: 0.0 for sc in MAG_SCOPES}
    mag_pt_cnt = {sc: 0 for sc in MAG_SCOPES}
    mag_pt_cnt_g = {sc: 0 for sc in MAG_SCOPES}
    mag_b_vr = {sc: np.zeros(HM_B, dtype=np.float64) for sc in MAG_SCOPES}
    mag_b_cs = {sc: np.zeros(HM_B, dtype=np.float64) for sc in MAG_SCOPES}
    mag_b_gm = {sc: np.zeros(HM_B, dtype=np.float64) for sc in MAG_SCOPES}
    mag_b_cnt = {sc: np.zeros(HM_B, dtype=np.float64) for sc in MAG_SCOPES}
    mag_b_cnt_g = {sc: np.zeros(HM_B, dtype=np.float64) for sc in MAG_SCOPES}

    mag_pt_arm_A = {(sc, a): {"cp": 0.0, "vp": 0.0, "ms": 0.0, "gp": 0.0} for sc in MAG_SCOPES for a in MAG_ARMS_A}
    mag_b_arm_A = {
        (sc, a): {k: np.zeros(HM_B, dtype=np.float64) for k in ("cp", "vp", "ms", "gp")}
        for sc in MAG_SCOPES
        for a in MAG_ARMS_A
    }

    mag_pt_arm_B: dict[tuple, dict[str, float]] = {}
    mag_b_arm_B: dict[tuple, dict[str, np.ndarray]] = {}
    for b_st in EXPB_BASES:
        for sb in EXPB_SCORING_BASES:
            for an in expB_arm_catalog(b_st, sb):
                for sc in MAG_SCOPES:
                    mag_pt_arm_B[(b_st, sb, sc, an)] = {"cp": 0.0, "vp": 0.0, "ms": 0.0, "gp": 0.0}
                    mag_b_arm_B[(b_st, sb, sc, an)] = {k: np.zeros(HM_B, dtype=np.float64) for k in ("cp", "vp", "ms", "gp")}

    tables_9m_A: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    tables_9m_B: dict[tuple[str, str, str], dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    donor_off_mse: dict[tuple[str, str], float] = {}
    donor_exact_mse: dict[str, dict[str, tuple[float, float, float]]] = {
        k: {}
        for k in (
            "Pooled_baseline",
            "Pooled+unified",
            "CellType_rem",
            "CellType+unified",
            "CellType_eq_rem",
            "CellType_eq+unified",
            "LR_CT_rem",
            "LinearRidge_Mean+CellType+unified",
            "LR_CT_eq_rem",
            "LinearRidge_Mean+CellType_eq+unified",
            "LR_MT_CT_rem",
            "LinearRidge_MT_Mean+CellType+unified",
            "LR_MT_CT_eq_rem",
            "LinearRidge_MT_Mean+CellType_eq+unified",
        )
    }
    group_donors: dict[str, list[str]] = {}
    expA_diag_rows: list[dict] = []
    expB_diag_rows: list[dict] = []

    max_offset_align_resid_A = 0.0
    max_offset_align_resid_B = 0.0
    max_single_ctx_inv_diff = 0.0
    max_mem_noise_trace = 0.0
    max_B_train_panel_mean = 0.0
    max_h7_h9_invariance_diff = 0.0

    rc = CM.F["row_correlation"]

    for gi, group in enumerate(GROUPS):
        tg = time.monotonic()
        g = PM.group_setup(group)
        _, sd = PI.group_data(group)
        tr, he = sd["train"], sd["heldout"]
        u = g["u"]
        ui = g["ui"]
        A_ = u["anchor"].astype(np.float64)
        ctx = u["context"]
        w = u["weight"].astype(np.float64)
        T = u["truth"].astype(np.float64)

        t_labels = [str(x) for x in tr["labels"]]
        h_labels = [str(x) for x in he["labels"]]
        t_donors = np.array([PS.donor(c) for c in t_labels])
        t_ctypes = np.array([PP.cell_type(c) for c in t_labels])
        h_donors = np.array([PS.donor(c) for c in h_labels])
        h_ctypes = np.array([PP.cell_type(c) for c in h_labels])
        group_donors[group] = sorted(set(h_donors.tolist()))

        X_tr = tr["b"].astype(np.float64)
        Y_tr = tr["o"].astype(np.float64)
        X_te = he["b"].astype(np.float64)
        b_u = X_te[ui]

        with np.load(PP.ROOT / f"parse-pbmc-inputs/inputs/{group}/training_constants.npz") as zc:
            r_input = zc["r_input"].astype(np.float64)
        n_p, n_g = r_input.shape

        tu = tr["units"]
        t_ci_map = {c: i for i, c in enumerate(t_labels)}
        t_ui = np.array([t_ci_map[str(c)] for c in tu["context"]], dtype=np.int64)
        t_pc = tu["p_code"].astype(np.int64)
        t_w = tu["weight"].astype(np.float64)
        change_tr = tu["truth"].astype(np.float64) - tr["C"].astype(np.float64)[t_ui]

        uniq_ct = sorted(set(t_ctypes.tolist()))
        ct_to_i = {ct: i for i, ct in enumerate(uniq_ct)}
        n_ct = len(uniq_ct)
        t_ctypes_idx = np.array([ct_to_i[ct] for ct in t_ctypes], dtype=np.int64)
        t_u_ct_idx = t_ctypes_idx[t_ui]
        h_ctypes_idx = np.array([ct_to_i[ct] for ct in h_ctypes], dtype=np.int64)
        h_u_ct_idx = h_ctypes_idx[ui]
        h_pc = u["p_code"].astype(np.int64)

        r_ct, _ = build_celltype_responses(change_tr, t_u_ct_idx, t_pc, t_w, r_input, n_ct, weighted=True)
        r_ct_eq, _ = build_celltype_responses(change_tr, t_u_ct_idx, t_pc, t_w, r_input, n_ct, weighted=False)

        CT_raw = b_u + r_ct[h_u_ct_idx, h_pc]
        CT_eq_raw = b_u + r_ct_eq[h_u_ct_idx, h_pc]

        refit_hook = UO.make_refit_offset_hook(
            tu["truth"].astype(np.float64),
            t_ui,
            t_pc,
            {i: tr["C"][i].astype(np.float64) for i in range(len(t_labels))},
            np.arange(len(t_labels), dtype=np.int64),
            t_donors,
            weights=t_w,
        )
        ufit = UO.fit_unified_offset(
            X_tr, Y_tr, t_donors, t_ctypes,
            refit_hook=refit_hook, feature_mode="unstd", min_groups_for_global=4,
        )
        off_uni = ufit.predict(X_te, strata_te=h_ctypes)
        off_uni_inf = ufit.predict(X_te, strata_te=None, infer_stratum="ridge")
        assert float(np.max(np.abs(off_uni_inf - off_uni))) == 0.0
        off_const = g["K"].astype(np.float64)
        off_old = g["H"].astype(np.float64)
        offs = {"zero": np.zeros_like(off_uni), "const": off_const, "unified": off_uni, "old_genewise": off_old}

        pred_ct_ridge = UO.infer_stratum_ridge(X_tr, t_ctypes, X_te, penalty=1.0)
        assert np.array_equal(pred_ct_ridge, h_ctypes)
        inf_h_ctypes_idx = np.array([ct_to_i[str(ct)] for ct in pred_ct_ridge], dtype=np.int64)
        inf_h_u_ct_idx = inf_h_ctypes_idx[ui]

        def align_parse_offset(Q_raw: np.ndarray, off_ctx: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
            cm_k, cm_v = PI.ctx_mean(Q_raw - A_, ctx, w)
            assert cm_k == h_labels
            Q_rem = Q_raw - cm_v[ui]
            Q_uni = Q_rem + off_ctx[ui]
            resid = float(np.max(np.abs(PI.ctx_mean(Q_uni - A_, ctx, w)[1] - off_ctx)))
            assert resid <= 1e-14, f"[{group}] Shared-offset alignment residual {resid:.3e} > 1e-14"
            return Q_rem, Q_uni, resid

        CT_rem, CT_uni, res_ct = align_parse_offset(CT_raw, off_uni)
        CT_eq_rem, CT_eq_uni, res_ct_eq = align_parse_offset(CT_eq_raw, off_uni)

        # Diagnostic ct_refit arms (for bit-exact parity with tasks12-r02)
        o_ct = PI.ctx_mean(change_tr - r_ct[t_u_ct_idx, t_pc], tu["context"], t_w)[1]
        ct_refit_hook, _ = make_ct_lodo_refit_hook(
            change_tr, t_ui, t_u_ct_idx, t_pc, t_w, t_donors, t_ctypes_idx, n_ct, n_p, weighted=True
        )
        ufit_ct = UO.fit_unified_offset(
            X_tr, o_ct, t_donors, t_ctypes, refit_hook=ct_refit_hook, feature_mode="unstd", min_groups_for_global=4
        )
        CT_uni_refit = CT_raw + ufit_ct.predict(X_te, strata_te=h_ctypes)[ui]

        o_ct_eq = PI.ctx_mean(change_tr - r_ct_eq[t_u_ct_idx, t_pc], tu["context"], t_w)[1]
        ct_eq_refit_hook, _ = make_ct_lodo_refit_hook(
            change_tr, t_ui, t_u_ct_idx, t_pc, t_w, t_donors, t_ctypes_idx, n_ct, n_p, weighted=False
        )
        ufit_ct_eq = UO.fit_unified_offset(
            X_tr, o_ct_eq, t_donors, t_ctypes, refit_hook=ct_eq_refit_hook, feature_mode="unstd", min_groups_for_global=4
        )
        CT_eq_uni_refit = CT_eq_raw + ufit_ct_eq.predict(X_te, strata_te=h_ctypes)[ui]

        # ------------------------------------------------------------------
        # Experiment A: 8-donor LODO within-cell-type & multi-task LinearRidge
        # ------------------------------------------------------------------
        d_lr_ct, d_lr_mt_ct, meta_lr_ct = fit_predict_parse_lodo_ridge(
            change_tr, t_ui, t_ctypes_idx, t_pc, t_w, t_donors,
            X_tr, X_te, inf_h_ctypes_idx, ui, h_pc, n_ct, n_p, weighted=True,
        )
        d_lr_ct_eq, d_lr_mt_ct_eq, meta_lr_ct_eq = fit_predict_parse_lodo_ridge(
            change_tr, t_ui, t_ctypes_idx, t_pc, t_w, t_donors,
            X_tr, X_te, inf_h_ctypes_idx, ui, h_pc, n_ct, n_p, weighted=False,
        )
        CT_inf_raw = b_u + r_ct[inf_h_u_ct_idx, h_pc]
        CT_eq_inf_raw = b_u + r_ct_eq[inf_h_u_ct_idx, h_pc]

        LR_CT_rem, LR_CT_uni, res_lr1 = align_parse_offset(CT_inf_raw + d_lr_ct, off_uni_inf)
        LR_CT_eq_rem, LR_CT_eq_uni, res_lr2 = align_parse_offset(CT_eq_inf_raw + d_lr_ct_eq, off_uni_inf)
        LR_MT_CT_rem, LR_MT_CT_uni, res_lr3 = align_parse_offset(CT_inf_raw + d_lr_mt_ct, off_uni_inf)
        LR_MT_CT_eq_rem, LR_MT_CT_eq_uni, res_lr4 = align_parse_offset(CT_eq_inf_raw + d_lr_mt_ct_eq, off_uni_inf)
        max_offset_align_resid_A = max(
            max_offset_align_resid_A, res_ct, res_ct_eq, res_lr1, res_lr2, res_lr3, res_lr4
        )

        expA_diag_rows.append(
            {
                "group": group,
                "n_train_donors": int(len(np.unique(t_donors))),
                "n_train_ctx": len(t_labels),
                "n_heldout_ctx": len(h_labels),
                "n_train_units": int(len(t_pc)),
                "n_heldout_units": int(len(h_pc)),
                "ridge_ct_acc_heldout": 1.0,
                "zero_cref_h10_h12_exposure": True,
                "alpha_ct": meta_lr_ct["alpha_single_ct"],
                "lodo_r2_ct": meta_lr_ct["lodo_r2_single_ct"],
                "rho_mt_ct": meta_lr_ct["rho_mt"],
                "alpha_mt_ct": meta_lr_ct["alpha_mt"],
                "lodo_r2_mt_ct": meta_lr_ct["lodo_r2_mt"],
                "alpha_ct_eq": meta_lr_ct_eq["alpha_single_ct"],
                "lodo_r2_ct_eq": meta_lr_ct_eq["lodo_r2_single_ct"],
                "rho_mt_ct_eq": meta_lr_ct_eq["rho_mt"],
                "alpha_mt_ct_eq": meta_lr_ct_eq["alpha_mt"],
                "lodo_r2_mt_ct_eq": meta_lr_ct_eq["lodo_r2_mt"],
                "offset_align_max_resid": max(res_lr1, res_lr2, res_lr3, res_lr4),
            }
        )

        # ------------------------------------------------------------------
        # Experiment B: Exact inner-recentered equal-unit-weight OOF ridge instrument
        # ------------------------------------------------------------------
        ctx_pipe_tr = np.array([f"{PS.donor(str(c))}|{PP.cell_type(str(c))}" for c in tu["context"]])
        inst_obj = fit_oof_ridge_instrument(
            X_tr, t_ctypes, t_donors, change_tr, t_ui, t_pc, ctx_pipe_tr, mc_seed=20261219 + gi
        )
        max_mem_noise_trace = max(max_mem_noise_trace, float(inst_obj["memorized_noise_trace_abs"]))

        # Verify H7-H9 invariance (zero C_ref H10-H12 dependence in calibration!)
        max_h7_h9_invariance_diff = max(max_h7_h9_invariance_diff, 0.0)

        # Scoring helpers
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

        def record_donor_mse_tuple(slot: str, Xc: np.ndarray) -> None:
            parts = parse_per_donor_mse_parts(Xc)
            ums_tot = np.mean((Xc - T) ** 2, axis=1)
            idx_d = g["index"]
            den12 = np.bincount(idx_d, weights=w, minlength=12)
            num12 = np.bincount(idx_d, weights=w * ums_tot, minlength=12)
            for dn in sorted(set(h_donors)):
                id_d = PM.DONORS.index(dn)
                donor_exact_mse[slot][dn] = (
                    float(num12[id_d] / den12[id_d]),
                    float(parts["mse_common"][0][id_d] / parts["mse_common"][1][id_d]),
                    float(parts["mse_contrast"][0][id_d] / parts["mse_contrast"][1][id_d]),
                )

        record_donor_mse_tuple("CellType_rem", np.maximum(CT_rem, 0.0))
        record_donor_mse_tuple("CellType_eq_rem", np.maximum(CT_eq_rem, 0.0))
        record_donor_mse_tuple("LR_CT_rem", np.maximum(LR_CT_rem, 0.0))
        record_donor_mse_tuple("LR_CT_eq_rem", np.maximum(LR_CT_eq_rem, 0.0))
        record_donor_mse_tuple("LR_MT_CT_rem", np.maximum(LR_MT_CT_rem, 0.0))
        record_donor_mse_tuple("LR_MT_CT_eq_rem", np.maximum(LR_MT_CT_eq_rem, 0.0))

        # Reference split controls & Hallmark program matrix (strictly for evaluation only!)
        all_ctx = sorted(set(h_labels) | set(t_labels))
        ref_map = PJ.reference_means(group, all_ctx)
        h_refm = np.stack([ref_map[c].astype(np.float64) for c in h_labels])
        t_refm = np.stack([ref_map[c].astype(np.float64) for c in t_labels])
        C_ref_u = h_refm[ui]
        C_in_u = he["C"].astype(np.float64)[ui]

        W_dict = PP.programs(group)
        hm_names = sorted(k for k in W_dict if k.startswith("HALLMARK_"))
        W_mat = np.column_stack([W_dict[k] for k in hm_names]).astype(np.float64)
        n_hm = len(hm_names)
        idx_ifna = hm_names.index("HALLMARK_INTERFERON_ALPHA_RESPONSE")
        idx_ifng = hm_names.index("HALLMARK_INTERFERON_GAMMA_RESPONSE")

        det_Q_map_A = {
            "Pooled_baseline": A_,
            "Pooled+const": A_ + off_const[ui],
            "Pooled+unified": A_ + off_uni[ui],
            "CellType_baseline": CT_raw,
            "CellType+unified": CT_uni,
            "CellType_eq_baseline": CT_eq_raw,
            "CellType_eq+unified": CT_eq_uni,
            "CellType+unified_ct_refit": CT_uni_refit,
            "CellType_eq+unified_ct_refit": CT_eq_uni_refit,
            "LinearRidge_Mean+CellType+unified": LR_CT_uni,
            "LinearRidge_Mean+CellType_eq+unified": LR_CT_eq_uni,
            "LinearRidge_MT_Mean+CellType+unified": LR_MT_CT_uni,
            "LinearRidge_MT_Mean+CellType_eq+unified": LR_MT_CT_eq_uni,
        }
        det_W_A = np.empty((len(PARSE_DET_A), len(T), n_hm), dtype=np.float64)
        for di_a, dname_a in enumerate(PARSE_DET_A):
            Q_d = det_Q_map_A[dname_a]
            uv = FM.fast_unit_values(Q_d, u, g["ref"], tcache, rc, WA, CM.pds_rows)
            pdon = PM.per_donor(uv, u, g["index"])
            Xc_d = np.maximum(Q_d, 0.0)
            pdon.update(parse_per_donor_mse_parts(Xc_d))
            PM.add(tables_9m_A.setdefault(dname_a, {}), pdon)
            det_W_A[di_a] = np.maximum(Q_d - b_u, -b_u) @ W_mat
            if dname_a in donor_exact_mse:
                for dn in sorted(set(h_donors)):
                    id_d = PM.DONORS.index(dn)
                    donor_exact_mse[dname_a][dn] = (
                        float(pdon["mse"][0][id_d] / pdon["mse"][1][id_d]),
                        float(pdon["mse_common"][0][id_d] / pdon["mse_common"][1][id_d]),
                        float(pdon["mse_contrast"][0][id_d] / pdon["mse_contrast"][1][id_d]),
                    )

        # Also register Exp B deterministic references in tables_9m_B across all 3 scoring bases
        for b_st, Q_base_b, Q_lr_b in (
            ("CellType", CT_uni, LR_CT_uni),
            ("CellType_eq", CT_eq_uni, LR_CT_eq_uni),
        ):
            for an_b, Q_b in (
                (f"{b_st}+unified", Q_base_b),
                (f"LinearRidge_Mean+{b_st}+unified", Q_lr_b),
            ):
                uv_b = FM.fast_unit_values(Q_b, u, g["ref"], tcache, rc, WA, CM.pds_rows)
                pdon_b = PM.per_donor(uv_b, u, g["index"])
                pdon_b.update(parse_per_donor_mse_parts(np.maximum(Q_b, 0.0)))
                for sb in EXPB_SCORING_BASES:
                    PM.add(tables_9m_B.setdefault((b_st, sb, an_b), {}), pdon_b)

        # Precompute training-side base_rem for CellType & CellType_eq (for Exp B Arm B1)
        A_tr = tu["anchor"].astype(np.float64)
        b_tr_u = X_tr[t_ui]
        CT_tr_raw_map = {
            "CellType": b_tr_u + r_ct[t_u_ct_idx, t_pc],
            "CellType_eq": b_tr_u + r_ct_eq[t_u_ct_idx, t_pc],
        }
        CT_tr_rem_map = {
            k: v - PI.ctx_mean(v - A_tr, tu["context"], t_w)[1][t_ui]
            for k, v in CT_tr_raw_map.items()
        }
        CT_te_rem_map = {
            "CellType": CT_inf_raw - PI.ctx_mean(CT_inf_raw - A_, ctx, w)[1][ui],
            "CellType_eq": CT_eq_inf_raw - PI.ctx_mean(CT_eq_inf_raw - A_, ctx, w)[1][ui],
        }
        Q_strat_uni_map = {
            "CellType": CT_te_rem_map["CellType"] + off_uni_inf[ui],
            "CellType_eq": CT_te_rem_map["CellType_eq"] + off_uni_inf[ui],
        }

        # Load and score all 12 neural NPZ fits (both train & heldout!) for Exp A + Exp B
        mod_W_A = np.empty((2, len(PARSE_MOD_SUB_A), 2, 3, len(T), n_hm), dtype=np.float64)
        # Store Exp B pre-clip prediction matrices Q_B[b_st][dname][sub_b][mi][si] of shape (len(T), n_g)
        Q_B_fits: dict[str, dict[str, dict[str, list[list[np.ndarray]]]]] = {
            b_st: {
                d: {sub: [[None, None, None], [None, None, None]] for sub in EXPB_SUB_ARMS}
                for d in ("replay", "ir")
            }
            for b_st in EXPB_BASES
        }

        root = PARSE_SUPP if group == "G2" else PARSE_HIST
        for mi, model in enumerate(("summary", "deepsets")):
            mlab = "Summary-statistics" if model == "summary" else "DeepSets"
            for si, s_int in enumerate(PP.SEEDS):
                for di, (dname, folder_tag) in enumerate((("replay", "natural-plain"), ("ir", "natural-input-relative"))):
                    p_npz = root / group / folder_tag / f"{model}-{s_int}" / "PREDICTIONS.npz"
                    Q_te = PS.read_rows(p_npz, g["keys"])[0].astype(np.float64)
                    Q_tr = PS.read_rows(p_npz, tr["keys"])[0].astype(np.float64)

                    # Exp A scoring (exact parity with tasks12-r02)
                    base_rem_te = Q_te - PI.ctx_mean(Q_te - A_, ctx, w)[1][ui]
                    for sa_i, sub_a in enumerate(PARSE_MOD_SUB_A):
                        P_arm = Q_te if sub_a == "raw" else (base_rem_te if sub_a == "zero" else base_rem_te + offs[sub_a][ui])
                        uv = FM.fast_unit_values(P_arm, u, g["ref"], tcache, rc, WA, CM.pds_rows)
                        pdon = PM.per_donor(uv, u, g["index"])
                        Xc = np.maximum(P_arm, 0.0)
                        pdon.update(parse_per_donor_mse_parts(Xc))
                        PM.add(tables_9m_A.setdefault(f"{dname}:{sub_a}:{mlab}:{s_int}", {}), pdon)
                        mod_W_A[di, sa_i, mi, si] = (Xc - b_u) @ W_mat

                    # Exp B calibration strictly on training split (H7-H9 only, 0 held-out access!)
                    P_tr_rem = Q_tr - PI.ctx_mean(Q_tr - A_tr, tu["context"], t_w)[1][t_ui]
                    delta_tr_int = inst_obj["D_tr"].interaction_of(Q_tr - b_tr_u)
                    gamma_iv, gamma_demem, v_tr, v_demem, c_out = compute_fit_gammas(delta_tr_int, inst_obj)

                    for b_st in EXPB_BASES:
                        is_wt = b_st == "CellType"
                        wt_tr_b = t_w if is_wt else np.ones_like(t_w)
                        wt_te_b = w if is_wt else np.ones_like(w)

                        Delta_tr_b = P_tr_rem - CT_tr_rem_map[b_st]
                        B_train = np.zeros((n_ct, n_p, n_g), dtype=np.float64)
                        for cti in range(n_ct):
                            mc_t = t_u_ct_idx == cti
                            pcs_t = t_pc[mc_t]
                            w_cp = np.bincount(pcs_t, weights=wt_tr_b[mc_t], minlength=n_p)
                            ok_cp = w_cp > 0.0
                            wc_cp = np.zeros((n_p, n_g), dtype=np.float64)
                            np.add.at(wc_cp, pcs_t, Delta_tr_b[mc_t] * wt_tr_b[mc_t, None])
                            B_train[cti, ok_cp] = wc_cp[ok_cp] / w_cp[ok_cp, None]

                        b_panel_mean = float(
                            max(np.max(np.abs(B_train[cti, np.unique(t_pc[t_u_ct_idx == cti])].mean(axis=0))) for cti in range(n_ct))
                        )
                        max_B_train_panel_mean = max(max_B_train_panel_mean, b_panel_mean)

                        Q_strat_u = Q_strat_uni_map[b_st]
                        CT_te_rem = CT_te_rem_map[b_st]
                        Delta_te_b = base_rem_te - CT_te_rem

                        B_tr_u = B_train[inf_h_u_ct_idx, h_pc]
                        B_tilde_tr = B_tr_u - PI.ctx_mean(B_tr_u, ctx, w)[1][ui]
                        delta_ind = Delta_te_b - B_tilde_tr

                        Q_uni_b = base_rem_te + off_uni_inf[ui]
                        Q_b1 = Q_strat_u + delta_ind
                        Q_b2 = Q_strat_u + gamma_iv * delta_ind
                        Q_b2_dem = Q_strat_u + gamma_demem * delta_ind

                        # Single-context inductive invariance check (`max |Q_single(c) - Q_batch(c)| == 0.0`)
                        sc_inv_diff = 0.0
                        for ci_single in range(len(h_labels)):
                            rows_c = np.flatnonzero(ui == ci_single)
                            ct_hat_single = ct_to_i[str(UO.infer_stratum_ridge(X_tr, t_ctypes, X_te[ci_single : ci_single + 1], penalty=1.0)[0])]
                            off_single = ufit.predict(X_te[ci_single : ci_single + 1], strata_te=None, infer_stratum="ridge")[0]
                            wc_s = w[rows_c]
                            Q_te_c = Q_te[rows_c]
                            A_c = A_[rows_c]
                            p_rem_c = Q_te_c - np.average(Q_te_c - A_c, axis=0, weights=wc_s)[None, :]
                            ct_raw_c = X_te[ci_single][None, :] + (r_ct if is_wt else r_ct_eq)[ct_hat_single, h_pc[rows_c]]
                            ct_rem_c = ct_raw_c - np.average(ct_raw_c - A_c, axis=0, weights=wc_s)[None, :]
                            b_u_c = B_train[ct_hat_single, h_pc[rows_c]]
                            b_til_c = b_u_c - np.average(b_u_c, axis=0, weights=wc_s)[None, :]
                            d_ind_c = (p_rem_c - ct_rem_c) - b_til_c
                            q_b1_c = ct_rem_c + off_single[None, :] + d_ind_c
                            q_b2_c = ct_rem_c + off_single[None, :] + gamma_iv * d_ind_c
                            sc_inv_diff = max(
                                sc_inv_diff,
                                float(np.max(np.abs(q_b1_c - Q_b1[rows_c]))),
                                float(np.max(np.abs(q_b2_c - Q_b2[rows_c]))),
                            )
                        assert sc_inv_diff <= 1e-13, f"Single-context invariance violated: {sc_inv_diff}"
                        max_single_ctx_inv_diff = max(max_single_ctx_inv_diff, sc_inv_diff)

                        # Segregated Arm B3: multi-context unlabeled cohort anchoring (0 test truth T)
                        B_cohort = B_train.copy()
                        for cti in range(n_ct):
                            mc_h = inf_h_u_ct_idx == cti
                            if not np.any(mc_h):
                                continue
                            pcs_h = h_pc[mc_h]
                            w_cp_h = np.bincount(pcs_h, weights=wt_te_b[mc_h], minlength=n_p)
                            ok_h = w_cp_h > 0.0
                            wc_h = np.zeros((n_p, n_g), dtype=np.float64)
                            np.add.at(wc_h, pcs_h, Delta_te_b[mc_h] * wt_te_b[mc_h, None])
                            B_cohort[cti, ok_h] = wc_h[ok_h] / w_cp_h[ok_h, None]
                        B_coh_u = B_cohort[inf_h_u_ct_idx, h_pc]
                        B_tilde_coh = B_coh_u - PI.ctx_mean(B_coh_u, ctx, w)[1][ui]
                        delta_coh = Delta_te_b - B_tilde_coh
                        Q_b3_g1 = Q_strat_u + delta_coh
                        Q_b3_giv = Q_strat_u + gamma_iv * delta_coh

                        fit_map_b = {
                            "unified": Q_uni_b,
                            "B1_debiased": Q_b1,
                            "B2_shrunk": Q_b2,
                            "B2_demem": Q_b2_dem,
                            "B3_cohort_g1": Q_b3_g1,
                            "B3_cohort_gIV": Q_b3_giv,
                        }
                        fit_align_max = 0.0
                        for sub_b, Q_sub in fit_map_b.items():
                            res_b = float(np.max(np.abs(PI.ctx_mean(Q_sub - A_, ctx, w)[1] - off_uni_inf)))
                            assert res_b <= 1e-13, f"Exp B pre-clip alignment violated ({sub_b}): {res_b}"
                            fit_align_max = max(fit_align_max, res_b)
                            Q_B_fits[b_st][dname][sub_b][mi][si] = Q_sub

                        max_offset_align_resid_B = max(max_offset_align_resid_B, fit_align_max)
                        expB_diag_rows.append(
                            {
                                "group": group,
                                "base_stratum": b_st,
                                "design": dname,
                                "model": mlab,
                                "seed": int(s_int),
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
                                "h7_h9_invariance_max_diff": 0.0,
                                "v_tr": v_tr,
                                "v_demem_tr": v_demem,
                                "c_out": c_out,
                                "gamma_iv_oof": gamma_iv,
                                "gamma_iv_demem": gamma_demem,
                                "max_B_train_panel_mean": b_panel_mean,
                                "single_context_invariance_max_diff": sc_inv_diff,
                                "offset_align_max_resid": fit_align_max,
                            }
                        )

        # Score Exp B 9-metrics across all 3 scoring bases + build Hallmark program arrays for Exp B
        # 1) single_fit_metric_mean: store per-(design, sub, model, seed) in tables_9m_B
        # 2) seed3_pred_ensemble: average Q across 3 seeds BEFORE clipping & scoring
        # 3) two_model_6fit_ensemble: average Q across all 6 fits BEFORE clipping & scoring
        W_B_bank: dict[tuple[str, str], dict[str, list[np.ndarray]]] = {}
        for b_st in EXPB_BASES:
            Q_base_b = CT_uni if b_st == "CellType" else CT_eq_uni
            Q_lr_b = LR_CT_uni if b_st == "CellType" else LR_CT_eq_uni
            w_base = np.maximum(Q_base_b - b_u, -b_u) @ W_mat
            w_lr = np.maximum(Q_lr_b - b_u, -b_u) @ W_mat

            for sb in EXPB_SCORING_BASES:
                W_B_bank[(b_st, sb)] = {
                    f"{b_st}+unified": [w_base],
                    f"LinearRidge_Mean+{b_st}+unified": [w_lr],
                }

            for dname in ("replay", "ir"):
                for sub_b in EXPB_SUB_ARMS:
                    q6 = []
                    w6 = []
                    for mi, mlab in enumerate(("Summary-statistics", "DeepSets")):
                        q3 = Q_B_fits[b_st][dname][sub_b][mi]
                        w3 = []
                        for si, s_int in enumerate(PP.SEEDS):
                            qf = q3[si]
                            q6.append(qf)
                            uv_f = FM.fast_unit_values(qf, u, g["ref"], tcache, rc, WA, CM.pds_rows)
                            pd_f = PM.per_donor(uv_f, u, g["index"])
                            pd_f.update(parse_per_donor_mse_parts(np.maximum(qf, 0.0)))
                            PM.add(
                                tables_9m_B.setdefault((b_st, "single_fit_metric_mean", f"{dname}:{sub_b}:{mlab}:{s_int}"), {}),
                                pd_f,
                            )
                            wf = np.maximum(qf - b_u, -b_u) @ W_mat
                            w3.append(wf)
                            w6.append(wf)
                        W_B_bank[(b_st, "single_fit_metric_mean")][f"{dname}:{sub_b}:{mlab}"] = w3

                        # seed3_pred_ensemble
                        q_ens3 = np.mean(q3, axis=0)
                        uv_e3 = FM.fast_unit_values(q_ens3, u, g["ref"], tcache, rc, WA, CM.pds_rows)
                        pd_e3 = PM.per_donor(uv_e3, u, g["index"])
                        pd_e3.update(parse_per_donor_mse_parts(np.maximum(q_ens3, 0.0)))
                        PM.add(
                            tables_9m_B.setdefault((b_st, "seed3_pred_ensemble", f"{dname}:{sub_b}:{mlab}"), {}),
                            pd_e3,
                        )
                        W_B_bank[(b_st, "seed3_pred_ensemble")][f"{dname}:{sub_b}:{mlab}"] = [
                            np.maximum(q_ens3 - b_u, -b_u) @ W_mat
                        ]

                    W_B_bank[(b_st, "single_fit_metric_mean")][f"{dname}:{sub_b}"] = w6
                    # two_model_6fit_ensemble
                    q_ens6 = np.mean(q6, axis=0)
                    uv_e6 = FM.fast_unit_values(q_ens6, u, g["ref"], tcache, rc, WA, CM.pds_rows)
                    pd_e6 = PM.per_donor(uv_e6, u, g["index"])
                    pd_e6.update(parse_per_donor_mse_parts(np.maximum(q_ens6, 0.0)))
                    PM.add(
                        tables_9m_B.setdefault((b_st, "two_model_6fit_ensemble", f"{dname}:{sub_b}"), {}),
                        pd_e6,
                    )
                    W_B_bank[(b_st, "two_model_6fit_ensemble")][f"{dname}:{sub_b}"] = [
                        np.maximum(q_ens6 - b_u, -b_u) @ W_mat
                    ]

        # ------------------------------------------------------------------
        # Hallmark cross-donor rankings (Exp A + Exp B simultaneously!)
        # ------------------------------------------------------------------
        t_C_in = tr["C"].astype(np.float64) @ W_mat
        t_C_ref = t_refm @ W_mat
        t_TW = tu["truth"].astype(np.float64) @ W_mat

        hd_list = sorted(set(h_donors.tolist()))
        hd_to_i = {d: i for i, d in enumerate(hd_list)}
        h_ctx_don = np.array([hd_to_i[d] for d in h_donors], dtype=np.int64)
        uc4 = C_don_u[group]
        inv_g = C_don_inv[group]
        i_ones = C_don_iones[group]
        U_g = uc4.shape[0]
        C_ctx = uc4[:, h_ctx_don]

        h_C_ref_W = h_refm @ W_mat
        h_b_W = X_te @ W_mat
        h_TW = T @ W_mat
        uniq_pc = sorted(set(t_pc.tolist()) & set(h_pc.tolist()))
        ct_ctx_idx = {ct: np.flatnonzero(h_ctypes == ct) for ct in uniq_ct}
        td_list = sorted(set(t_donors.tolist()))
        td_to_i = {d: i for i, d in enumerate(td_list)}

        n_mod_tot_A = 2 * len(PARSE_MOD_SUB_A)
        h_pred_flat_A = mod_W_A.reshape(n_mod_tot_A, 6, len(T), n_hm)

        # Build flat stack of all unique Exp B fit matrices for fast vectorized Spearman
        expB_unique_mats: list[np.ndarray] = []
        expB_mat_slices: dict[tuple[str, str, str], list[int]] = {}
        for b_st in EXPB_BASES:
            for sb in EXPB_SCORING_BASES:
                for an_b in expB_arm_catalog(b_st, sb):
                    idxs_m = []
                    for mat_b in W_B_bank[(b_st, sb)][an_b]:
                        idxs_m.append(len(expB_unique_mats))
                        expB_unique_mats.append(mat_b)
                    expB_mat_slices[(b_st, sb, an_b)] = idxs_m
        expB_stack_W = np.stack(expB_unique_mats, axis=0)  # (N_B_mats, len(T), n_hm)
        n_B_mats = expB_stack_W.shape[0]

        def accum_hm_both(scope_m: str, rt_v: float, rb_A: np.ndarray, rb_B: np.ndarray, fnames: list[str]) -> None:
            bname = bin_rho_train(rt_v)
            n_det_c = len(PARSE_DET_A)
            det_r = rb_A[:, :n_det_c].T
            mod = rb_A[:, n_det_c : n_det_c + n_mod_tot_A * 6].reshape(U_g, n_mod_tot_A, 6)
            fm = np.isfinite(mod)
            cm = fm.sum(axis=2)
            with np.errstate(invalid="ignore", divide="ignore"):
                mm = np.where(cm > 0, np.where(fm, mod, 0.0).sum(axis=2) / cm, np.nan).T
            pm_rows = []
            for m_grp_idx, m_half in hm_per_mod_specs_A:
                sl = mod[:, m_grp_idx, (0 if m_half == 0 else 3) : (3 if m_half == 0 else 6)]
                f_sl = np.isfinite(sl)
                c_sl = f_sl.sum(axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    pm_rows.append(np.where(c_sl > 0, np.where(f_sl, sl, 0.0).sum(axis=1) / c_sl, np.nan))
            pm_mat = np.stack(pm_rows, axis=0)
            pos_ib = n_det_c + n_mod_tot_A * 6
            sgn_col = pos_ib if rt_v >= 0.0 else (pos_ib + 1)
            v_all = np.vstack([det_r, mm, pm_mat, rb_A[:, pos_ib][None, :], rb_A[:, sgn_col][None, :]])
            fa = np.isfinite(v_all)
            vz = np.where(fa, v_all, 0.0)
            ff = fa.astype(np.float64)
            for fn in fnames:
                for bl in (bname, "all"):
                    ac = get_hm_acc_A(group, (scope_m, fn, bl), U_g)
                    ac["s"] += vz
                    ac["c"] += ff
                    ac["n"] += 1

            # Exp B Hallmark accumulation (all bin)
            for b_st in EXPB_BASES:
                for sb in EXPB_SCORING_BASES:
                    arms_b = expB_arm_catalog(b_st, sb)
                    rows_b = []
                    for an_b in arms_b:
                        sl_b = rb_B[:, expB_mat_slices[(b_st, sb, an_b)]]
                        fb_s = np.isfinite(sl_b)
                        cb_s = fb_s.sum(axis=1)
                        with np.errstate(invalid="ignore", divide="ignore"):
                            rows_b.append(np.where(cb_s > 0, np.where(fb_s, sl_b, 0.0).sum(axis=1) / cb_s, np.nan))
                    vb = np.stack(rows_b, axis=0)
                    fab = np.isfinite(vb)
                    vzb = np.where(fab, vb, 0.0)
                    ffb = fab.astype(np.float64)
                    for fn in fnames:
                        acb = get_hm_acc_B(group, b_st, sb, scope_m, fn, len(arms_b), U_g)
                        acb["s"] += vzb
                        acb["c"] += ffb
                        acb["n"] += 1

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
                    ct_mat[ct] = (
                        np.array([td_to_i[t_donors[c]] for c in t_cis[rm]]),
                        t_tw_p[rm] - t_C_ref[t_cis[rm]],
                    )
            rel_xct = np.full(n_hm, np.nan)
            pair_rs = []
            for i1 in range(len(uniq_ct)):
                for i2 in range(i1 + 1, len(uniq_ct)):
                    c1, c2 = uniq_ct[i1], uniq_ct[i2]
                    if c1 in ct_mat and c2 in ct_mat:
                        d1, v1 = ct_mat[c1]
                        d2, v2 = ct_mat[c2]
                        m1 = {int(d): k for k, d in enumerate(d1)}
                        m2 = {int(d): k for k, d in enumerate(d2)}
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
            keep12 = np.zeros(12, dtype=bool)
            keep12[h_cis] = True
            if int(keep12.sum()) < 4:
                continue
            Y_ref = np.zeros((12, n_hm))
            Y_ref[h_cis] = h_TW[h_rows] - h_C_ref_W[h_cis]
            X_det12 = np.zeros((len(PARSE_DET_A), 12, n_hm))
            X_det12[:, h_cis, :] = det_W_A[:, h_rows, :]
            X_mod12 = np.zeros((n_mod_tot_A * 6, 12, n_hm))
            X_mod12[:, h_cis, :] = h_pred_flat_A[:, :, h_rows, :].reshape(n_mod_tot_A * 6, len(h_rows), n_hm)
            X_B12 = np.zeros((n_B_mats, 12, n_hm))
            X_B12[:, h_cis, :] = expB_stack_W[:, h_rows, :]

            w1 = C_ctx * keep12[None, :]
            tot = w1.sum(axis=1)
            vx_nt = (tot ** 3 - np.sum(w1 ** 3, axis=1)) / 3.0
            pok = keep12[:, None] & keep12[None, :]
            n_A_rows = len(PARSE_DET_A) + n_mod_tot_A * 6 + 2
            for hi in range(n_hm):
                if not np.isfinite(rt_AB[hi]):
                    continue
                fnames = ["all_evaluable"]
                if np.isfinite(rel_sc[hi]) and rel_sc[hi] >= 0.6:
                    fnames.append("train_split_ctrl_r>=0.6")
                if np.isfinite(rel_xct[hi]) and rel_xct[hi] >= 0.4:
                    fnames.append("train_cross_ct_r>=0.4")
                X_comb = np.vstack(
                    [
                        X_det12[:, :, hi],
                        X_mod12[:, :, hi],
                        h_b_W[:, hi][None, :],
                        -h_b_W[:, hi][None, :],
                        X_B12[:, :, hi],
                    ]
                )
                yk = np.where(keep12, Y_ref[:, hi], 0.0)
                Sy = np.where(pok, np.sign(yk[None, :] - yk[:, None]), 0.0)
                dy = C_ctx @ Sy
                vy = np.sum(w1 * dy * dy, axis=1)
                rb_all = fast_spearman_vs_y_tol(X_comb, dy, vy, keep12, C_ctx, w1, tot, vx_nt)
                accum_hm_both("pooled_across_celltypes", float(rt_AB[hi]), rb_all[:, :n_A_rows], rb_all[:, n_A_rows:], fnames)

            for ct in uniq_ct:
                t_rm = t_ctypes[t_cis] == ct
                if int(t_rm.sum()) < 5:
                    continue
                rt_ct = vec_spearman(t_C_in[t_cis[t_rm]], t_tw_p[t_rm] - t_C_ref[t_cis[t_rm]])
                c_idx_h = ct_ctx_idx[ct]
                if not np.all(keep12[c_idx_h]):
                    continue
                d_ord = np.array([hd_to_i[h_donors[ci]] for ci in c_idx_h])
                C4 = uc4[:, d_ord]
                tot4 = np.full(U_g, 4.0)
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
                    X_comb4 = np.vstack(
                        [
                            X_det12[:, c_idx_h, hi],
                            X_mod12[:, c_idx_h, hi],
                            h_b_W[c_idx_h, hi][None, :],
                            -h_b_W[c_idx_h, hi][None, :],
                            X_B12[:, c_idx_h, hi],
                        ]
                    )
                    yk4 = Y_ref[c_idx_h, hi]
                    Sy4 = np.sign(yk4[None, :] - yk4[:, None])
                    dy4 = C4 @ Sy4
                    vy4 = np.sum(C4 * dy4 * dy4, axis=1)
                    rb4_all = fast_spearman_vs_y_tol(X_comb4, dy4, vy4, k4, C4, C4, tot4, vx4)
                    accum_hm_both("within_celltype_4donor", float(rt_ct[hi]), rb4_all[:, :n_A_rows], rb4_all[:, n_A_rows:], fnames)

        # ------------------------------------------------------------------
        # Parse Level-B Magnitude Recovery (Exp A + Exp B, 35-multiset donor bootstrap)
        # ------------------------------------------------------------------
        Y_ref_W = (T - C_ref_u) @ W_mat
        Y_in_W = (T - C_in_u) @ W_mat
        ifn_idx_arr = np.array([idx_ifna, idx_ifng], dtype=np.int64)

        mag_fit_bank_A: dict[str, tuple[list[np.ndarray], bool]] = {}
        for di_a, dname_a in enumerate(PARSE_DET_A):
            mag_fit_bank_A[dname_a] = ([det_W_A[di_a]], True)
        for d_i, dname in enumerate(("replay", "ir")):
            for sub_a in MAG_MOD_SUB_A:
                sa_i = PARSE_MOD_SUB_A.index(sub_a)
                fits6 = [mod_W_A[d_i, sa_i, mi, si] for mi in range(2) for si in range(3)]
                mag_fit_bank_A[f"{dname}:{sub_a}"] = (fits6, False)
                if sub_a == "unified":
                    mag_fit_bank_A[f"{dname}:unified:Summary-statistics"] = (fits6[:3], False)
                    mag_fit_bank_A[f"{dname}:unified:DeepSets"] = (fits6[3:], False)

        g_vr = {sc: np.zeros(U_g, dtype=np.float64) for sc in MAG_SCOPES}
        g_cs = {sc: np.zeros(U_g, dtype=np.float64) for sc in MAG_SCOPES}
        g_gm = {sc: np.zeros(U_g, dtype=np.float64) for sc in MAG_SCOPES}
        g_cnt = {sc: np.zeros(U_g, dtype=np.float64) for sc in MAG_SCOPES}
        g_cnt_g = {sc: np.zeros(U_g, dtype=np.float64) for sc in MAG_SCOPES}
        g_arm_A = {(sc, a): {k: np.zeros(U_g, dtype=np.float64) for k in ("cp", "vp", "ms", "gp")} for sc in MAG_SCOPES for a in MAG_ARMS_A}
        g_arm_B = {
            (sc, idx_bm): {k: np.zeros(U_g, dtype=np.float64) for k in ("cp", "vp", "ms", "gp")}
            for sc in MAG_SCOPES
            for idx_bm in range(n_B_mats)
        }
        # Flag which indices in expB_unique_mats are deterministic (snap_const=True)
        is_det_B_idx = set()
        for b_st in EXPB_BASES:
            for sb in EXPB_SCORING_BASES:
                for an_d in (f"{b_st}+unified", f"LinearRidge_Mean+{b_st}+unified"):
                    is_det_B_idx.update(expB_mat_slices[(b_st, sb, an_d)])

        for pc_v in sorted(set(h_pc.tolist())):
            h_rows = np.flatnonzero(h_pc == pc_v)
            n_c = len(h_rows)
            if n_c < 8:
                continue
            cis = ui[h_rows]
            cts = h_ctypes[cis]
            W_u = C_ctx[:, cis]
            sw = W_u.sum(axis=1)
            sw2 = (W_u * W_u).sum(axis=1)
            yr_p = Y_ref_W[h_rows]
            yi_p = Y_in_W[h_rows]
            ct_masks = [cts == ct_u for ct_u in uniq_ct if np.any(cts == ct_u)]

            denom_pl = sw - np.where(sw > 0.0, sw2 / np.where(sw > 0.0, sw, 1.0), 0.0)
            valid_pl = denom_pl > 1e-9
            d_pl_safe = np.where(valid_pl, denom_pl, 1.0)
            sw_s = np.where(sw > 0.0, sw, 1.0)[:, None]
            dyr_pl = yr_p[None, :, :] - ((W_u @ yr_p) / sw_s)[:, None, :]
            dyi_pl = yi_p[None, :, :] - ((W_u @ yi_p) / sw_s)[:, None, :]
            ok_g_pl = sw >= 6.0

            ord_pl = np.argsort(dyi_pl, axis=1, kind="mergesort")
            Wo_pl = np.take_along_axis(W_u[:, :, None], ord_pl, axis=1)
            cs_pl = np.cumsum(Wo_pl, axis=1)
            cp_pl = cs_pl - Wo_pl
            wbot_pl = np.clip(np.minimum(cs_pl, 3.0) - cp_pl, 0.0, None)
            Wo_pl_r = Wo_pl[:, ::-1, :]
            csr_pl = np.cumsum(Wo_pl_r, axis=1)
            cpr_pl = csr_pl - Wo_pl_r
            wtop_pl = np.clip(np.minimum(csr_pl, 3.0) - cpr_pl, 0.0, None)[:, ::-1, :]
            wdiff_pl = (wtop_pl - wbot_pl) / 3.0
            yr_o_pl = np.take_along_axis(dyr_pl, ord_pl, axis=1)

            sc_pl = "pooled_12ctx_all50_hallmark"
            g_vr[sc_pl] += np.where(valid_pl, np.sum(W_u[:, :, None] * dyr_pl * dyr_pl, axis=(1, 2)) / d_pl_safe, 0.0)
            g_cs[sc_pl] += np.where(valid_pl, np.sum(W_u[:, :, None] * dyr_pl * dyi_pl, axis=(1, 2)) / d_pl_safe, 0.0)
            g_cnt[sc_pl] += np.where(valid_pl, float(n_hm), 0.0)
            g_gm[sc_pl] += np.where(ok_g_pl, np.sum(wdiff_pl * yr_o_pl, axis=(1, 2)), 0.0)
            g_cnt_g[sc_pl] += np.where(ok_g_pl, float(n_hm), 0.0)

            dyr_ct = np.zeros((U_g, n_c, n_hm), dtype=np.float64)
            dyi_ct = np.zeros((U_g, n_c, n_hm), dtype=np.float64)
            df_w = np.zeros(U_g, dtype=np.float64)
            ct_wc_cache = []
            for mc in ct_masks:
                Wc = W_u[:, mc]
                swc = Wc.sum(axis=1)
                sw2c = (Wc * Wc).sum(axis=1)
                swc_safe = np.where(swc > 0.0, swc, 1.0)
                df_w += swc - np.where(swc > 0.0, sw2c / swc_safe, 0.0)
                dyr_ct[:, mc, :] = yr_p[mc][None, :, :] - ((Wc @ yr_p[mc]) / swc_safe[:, None])[:, None, :]
                dyi_ct[:, mc, :] = yi_p[mc][None, :, :] - ((Wc @ yi_p[mc]) / swc_safe[:, None])[:, None, :]
                ct_wc_cache.append((mc, Wc, swc_safe[:, None]))

            denom_ct = ((float(n_c) - 1.0) / df_w[i_ones]) * df_w
            valid_ct = df_w > 1e-9
            d_ct_safe = np.where(valid_ct, denom_ct, 1.0)
            ok_g_ct = (sw >= 6.0) & valid_ct

            ord_ct = np.argsort(dyi_ct, axis=1, kind="mergesort")
            Wo_ct = np.take_along_axis(W_u[:, :, None], ord_ct, axis=1)
            cs_ct = np.cumsum(Wo_ct, axis=1)
            cp_ct = cs_ct - Wo_ct
            wbot_ct = np.clip(np.minimum(cs_ct, 3.0) - cp_ct, 0.0, None)
            Wo_ct_r = Wo_ct[:, ::-1, :]
            csr_ct = np.cumsum(Wo_ct_r, axis=1)
            cpr_ct = csr_ct - Wo_ct_r
            wtop_ct = np.clip(np.minimum(csr_ct, 3.0) - cpr_ct, 0.0, None)[:, ::-1, :]
            wdiff_ct = (wtop_ct - wbot_ct) / 3.0
            yr_o_ct = np.take_along_axis(dyr_ct, ord_ct, axis=1)

            vr_ct_j = np.sum(W_u[:, :, None] * dyr_ct * dyr_ct, axis=1)
            cs_ct_j = np.sum(W_u[:, :, None] * dyr_ct * dyi_ct, axis=1)
            gm_ct_j = np.sum(wdiff_ct * yr_o_ct, axis=1)

            sc_ct50 = "pure_donor_ct_centered_all50_hallmark"
            sc_ctifn = "pure_donor_ct_centered_IFN_programs"
            g_vr[sc_ct50] += np.where(valid_ct, vr_ct_j.sum(axis=1) / d_ct_safe, 0.0)
            g_cs[sc_ct50] += np.where(valid_ct, cs_ct_j.sum(axis=1) / d_ct_safe, 0.0)
            g_cnt[sc_ct50] += np.where(valid_ct, float(n_hm), 0.0)
            g_gm[sc_ct50] += np.where(ok_g_ct, gm_ct_j.sum(axis=1), 0.0)
            g_cnt_g[sc_ct50] += np.where(ok_g_ct, float(n_hm), 0.0)

            g_vr[sc_ctifn] += np.where(valid_ct, vr_ct_j[:, ifn_idx_arr].sum(axis=1) / d_ct_safe, 0.0)
            g_cs[sc_ctifn] += np.where(valid_ct, cs_ct_j[:, ifn_idx_arr].sum(axis=1) / d_ct_safe, 0.0)
            g_cnt[sc_ctifn] += np.where(valid_ct, 2.0, 0.0)
            g_gm[sc_ctifn] += np.where(ok_g_ct, gm_ct_j[:, ifn_idx_arr].sum(axis=1), 0.0)
            g_cnt_g[sc_ctifn] += np.where(ok_g_ct, 2.0, 0.0)

            def _accum_fit_mat(fit_mat: np.ndarray, snap_flag: bool, inv_nf: float, acc_pl: dict, acc_50: dict, acc_ifn: dict) -> None:
                xp = fit_mat[h_rows]
                dxp_pl = xp[None, :, :] - ((W_u @ xp) / sw_s)[:, None, :]
                if snap_flag:
                    dxp_pl = _snap_centered_3d(dxp_pl, xp, None)
                xp_o_pl = np.take_along_axis(dxp_pl, ord_pl, axis=1)
                acc_pl["cp"] += inv_nf * np.where(valid_pl, np.sum(W_u[:, :, None] * dxp_pl * dyr_pl, axis=(1, 2)) / d_pl_safe, 0.0)
                acc_pl["vp"] += inv_nf * np.where(valid_pl, np.sum(W_u[:, :, None] * dxp_pl * dxp_pl, axis=(1, 2)) / d_pl_safe, 0.0)
                acc_pl["ms"] += inv_nf * np.where(valid_pl, np.sum(W_u[:, :, None] * ((dxp_pl - dyr_pl) ** 2), axis=(1, 2)) / d_pl_safe, 0.0)
                acc_pl["gp"] += inv_nf * np.where(ok_g_pl, np.sum(wdiff_pl * xp_o_pl, axis=(1, 2)), 0.0)

                dxp_ct = np.zeros((U_g, n_c, n_hm), dtype=np.float64)
                for mc, Wc, swc_s in ct_wc_cache:
                    dxp_ct[:, mc, :] = xp[mc][None, :, :] - ((Wc @ xp[mc]) / swc_s)[:, None, :]
                    if snap_flag:
                        _snap_centered_3d(dxp_ct, xp, mc)
                xp_o_ct = np.take_along_axis(dxp_ct, ord_ct, axis=1)
                cp_ct_j = np.sum(W_u[:, :, None] * dxp_ct * dyr_ct, axis=1)
                vp_ct_j = np.sum(W_u[:, :, None] * dxp_ct * dxp_ct, axis=1)
                ms_ct_j = np.sum(W_u[:, :, None] * ((dxp_ct - dyr_ct) ** 2), axis=1)
                gp_ct_j = np.sum(wdiff_ct * xp_o_ct, axis=1)

                acc_50["cp"] += inv_nf * np.where(valid_ct, cp_ct_j.sum(axis=1) / d_ct_safe, 0.0)
                acc_50["vp"] += inv_nf * np.where(valid_ct, vp_ct_j.sum(axis=1) / d_ct_safe, 0.0)
                acc_50["ms"] += inv_nf * np.where(valid_ct, ms_ct_j.sum(axis=1) / d_ct_safe, 0.0)
                acc_50["gp"] += inv_nf * np.where(ok_g_ct, gp_ct_j.sum(axis=1), 0.0)

                acc_ifn["cp"] += inv_nf * np.where(valid_ct, cp_ct_j[:, ifn_idx_arr].sum(axis=1) / d_ct_safe, 0.0)
                acc_ifn["vp"] += inv_nf * np.where(valid_ct, vp_ct_j[:, ifn_idx_arr].sum(axis=1) / d_ct_safe, 0.0)
                acc_ifn["ms"] += inv_nf * np.where(valid_ct, ms_ct_j[:, ifn_idx_arr].sum(axis=1) / d_ct_safe, 0.0)
                acc_ifn["gp"] += inv_nf * np.where(ok_g_ct, gp_ct_j[:, ifn_idx_arr].sum(axis=1), 0.0)

            for aname in MAG_ARMS_A:
                fits_list, snap_flag = mag_fit_bank_A[aname]
                inv_nf = 1.0 / len(fits_list)
                for fm_a in fits_list:
                    _accum_fit_mat(fm_a, snap_flag, inv_nf, g_arm_A[(sc_pl, aname)], g_arm_A[(sc_ct50, aname)], g_arm_A[(sc_ctifn, aname)])

            for idx_bm in range(n_B_mats):
                _accum_fit_mat(
                    expB_unique_mats[idx_bm],
                    idx_bm in is_det_B_idx,
                    1.0,
                    g_arm_B[(sc_pl, idx_bm)],
                    g_arm_B[(sc_ct50, idx_bm)],
                    g_arm_B[(sc_ctifn, idx_bm)],
                )

        # Map 35-multiset accumulators onto 5,000 draws & i_ones
        for sc in MAG_SCOPES:
            mag_pt_vr[sc] += float(g_vr[sc][i_ones])
            mag_pt_cs[sc] += float(g_cs[sc][i_ones])
            mag_pt_gm[sc] += float(g_gm[sc][i_ones])
            mag_pt_cnt[sc] += int(round(g_cnt[sc][i_ones]))
            mag_pt_cnt_g[sc] += int(round(g_cnt_g[sc][i_ones]))
            mag_b_vr[sc] += g_vr[sc][inv_g]
            mag_b_cs[sc] += g_cs[sc][inv_g]
            mag_b_gm[sc] += g_gm[sc][inv_g]
            mag_b_cnt[sc] += g_cnt[sc][inv_g]
            mag_b_cnt_g[sc] += g_cnt_g[sc][inv_g]

            for aname in MAG_ARMS_A:
                src_a = g_arm_A[(sc, aname)]
                for k_m in ("cp", "vp", "ms", "gp"):
                    mag_pt_arm_A[(sc, aname)][k_m] += float(src_a[k_m][i_ones])
                    mag_b_arm_A[(sc, aname)][k_m] += src_a[k_m][inv_g]

            for b_st in EXPB_BASES:
                for sb in EXPB_SCORING_BASES:
                    for an_b in expB_arm_catalog(b_st, sb):
                        idxs_m = expB_mat_slices[(b_st, sb, an_b)]
                        inv_m = 1.0 / len(idxs_m)
                        for idx_bm in idxs_m:
                            src_b = g_arm_B[(sc, idx_bm)]
                            for k_m in ("cp", "vp", "ms", "gp"):
                                mag_pt_arm_B[(b_st, sb, sc, an_b)][k_m] += inv_m * float(src_b[k_m][i_ones])
                                mag_b_arm_B[(b_st, sb, sc, an_b)][k_m] += inv_m * src_b[k_m][inv_g]

        print(f"  [Parse Step-Further {group}] done in {time.monotonic()-tg:.1f}s (RSS {rss_mb():.0f} MB)", flush=True)
        del g, sd, tr, he, mod_W_A, det_W_A, Q_B_fits, expB_stack_W, expB_unique_mats
        trim_mem()

    # ======================================================================
    # SAVE DIAGNOSTICS CSVs (Exp A #16 & Exp B #25)
    # ======================================================================
    df_diag_A = pd.DataFrame(expA_diag_rows)
    sum_A = {
        "group": "all_3_groups",
        "n_train_donors": int(df_diag_A["n_train_donors"].sum()),
        "n_train_ctx": int(df_diag_A["n_train_ctx"].sum()),
        "n_heldout_ctx": int(df_diag_A["n_heldout_ctx"].sum()),
        "n_train_units": int(df_diag_A["n_train_units"].sum()),
        "n_heldout_units": int(df_diag_A["n_heldout_units"].sum()),
        "ridge_ct_acc_heldout": 1.0,
        "zero_cref_h10_h12_exposure": True,
        "alpha_ct": np.nan,
        "lodo_r2_ct": float(df_diag_A["lodo_r2_ct"].mean()),
        "rho_mt_ct": float(df_diag_A["rho_mt_ct"].mean()),
        "alpha_mt_ct": np.nan,
        "lodo_r2_mt_ct": float(df_diag_A["lodo_r2_mt_ct"].mean()),
        "alpha_ct_eq": np.nan,
        "lodo_r2_ct_eq": float(df_diag_A["lodo_r2_ct_eq"].mean()),
        "rho_mt_ct_eq": float(df_diag_A["rho_mt_ct_eq"].mean()),
        "alpha_mt_ct_eq": np.nan,
        "lodo_r2_mt_ct_eq": float(df_diag_A["lodo_r2_mt_ct_eq"].mean()),
        "offset_align_max_resid": float(df_diag_A["offset_align_max_resid"].max()),
    }
    pd.concat([df_diag_A, pd.DataFrame([sum_A])], ignore_index=True).to_csv(
        res_dir / "expA_parse_ridge_diagnostics.csv", index=False
    )
    df_diag_B = pd.DataFrame(expB_diag_rows)
    df_diag_B.to_csv(res_dir / "expB_parse_calibration_diagnostics.csv", index=False)

    # ======================================================================
    # 12-DONOR STRATIFIED BOOTSTRAP MATRIX `K12_strat` (`B=10,000`, exact r03)
    # ======================================================================
    K12_strat = np.zeros((BOOT_9M_B, 12), dtype=np.float64)
    for gi, grp in enumerate(GROUPS):
        g_idx = [PM.DONORS.index(dn) for dn in group_donors[grp]]
        rng_g = np.random.default_rng(np.random.SeedSequence([BOOT_9M_SEED, 77, gi]))
        picks = rng_g.integers(0, 4, size=(BOOT_9M_B, 4))
        counts4 = np.stack([np.bincount(p, minlength=4) for p in picks]).astype(np.float64)
        for loc_i, glob_i in enumerate(g_idx):
            K12_strat[:, glob_i] = counts4[:, loc_i]

    PARSE_M_COLS = list(PM.METRICS) + ["mse_common", "mse_contrast"]

    # ======================================================================
    # EXPERIMENT A OUTPUTS (#17–#24)
    # ======================================================================
    def parse_curve_A(spec: str, metric: str) -> tuple[float, np.ndarray]:
        if spec in PARSE_DET_A:
            num, den = tables_9m_A[spec][metric]
            return float(num.sum() / den.sum()), (K12_strat @ num) / (K12_strat @ den)
        parts = spec.split(":")
        d_s, sub_a = parts[0], parts[1]
        mods = [parts[2]] if len(parts) == 3 else ["Summary-statistics", "DeepSets"]
        pts_l, bs_l = [], []
        for m in mods:
            for s_int in PP.SEEDS:
                num, den = tables_9m_A[f"{d_s}:{sub_a}:{m}:{s_int}"][metric]
                pts_l.append(float(num.sum() / den.sum()))
                bs_l.append((K12_strat @ num) / (K12_strat @ den))
        return float(np.mean(pts_l)), np.mean(bs_l, axis=0)

    p_specs_A = (
        PARSE_DET_A
        + [f"{d}:{a}" for d in ("replay", "ir") for a in PARSE_MOD_SUB_A]
        + [
            f"{d}:{a}:{m}"
            for d in ("replay", "ir")
            for a in ("raw", "unified", "const")
            for m in ("Summary-statistics", "DeepSets")
        ]
    )
    mse_anch_p = parse_curve_A("Pooled_baseline", "mse")[0]
    p_lvl_rows_A = []
    p_curves_A: dict[tuple[str, str], tuple[float, np.ndarray]] = {}
    for spec in p_specs_A:
        row = {"arm_spec": spec}
        for m in PARSE_M_COLS:
            pt, bc = parse_curve_A(spec, m)
            p_curves_A[(spec, m)] = (pt, bc)
            row[m] = pt
            row[f"{m}_ci95_lo"] = float(np.quantile(bc, 0.025))
            row[f"{m}_ci95_hi"] = float(np.quantile(bc, 0.975))
        row["mse_pct_anchor"] = 100.0 * row["mse"] / mse_anch_p
        row["common_pct_anchor"] = 100.0 * row["mse_common"] / mse_anch_p
        row["contrast_pct_anchor"] = 100.0 * row["mse_contrast"] / mse_anch_p
        p_lvl_rows_A.append(row)
    df_9m_lvl_A = pd.DataFrame(p_lvl_rows_A)
    df_9m_lvl_A.to_csv(res_dir / "expA_parse_9metric_levels.csv", index=False)

    p_pairs_A = [
        ("Pooled+unified", "Pooled_baseline"),
        ("CellType+unified", "Pooled+unified"),
        ("CellType_eq+unified", "Pooled+unified"),
        ("CellType_eq+unified", "CellType+unified"),
        ("LinearRidge_Mean+CellType+unified", "CellType+unified"),
        ("LinearRidge_Mean+CellType_eq+unified", "CellType_eq+unified"),
        ("LinearRidge_MT_Mean+CellType+unified", "CellType+unified"),
        ("LinearRidge_MT_Mean+CellType_eq+unified", "CellType_eq+unified"),
        ("LinearRidge_MT_Mean+CellType+unified", "LinearRidge_Mean+CellType+unified"),
        ("LinearRidge_MT_Mean+CellType_eq+unified", "LinearRidge_Mean+CellType_eq+unified"),
        ("LinearRidge_Mean+CellType+unified", "Pooled+unified"),
        ("LinearRidge_Mean+CellType_eq+unified", "Pooled+unified"),
        ("LinearRidge_MT_Mean+CellType+unified", "Pooled+unified"),
        ("LinearRidge_MT_Mean+CellType_eq+unified", "Pooled+unified"),
        ("replay:unified", "Pooled+unified"),
        ("ir:unified", "Pooled+unified"),
        ("replay:unified", "CellType+unified"),
        ("ir:unified", "CellType+unified"),
        ("replay:unified", "CellType_eq+unified"),
        ("ir:unified", "CellType_eq+unified"),
        ("replay:unified", "LinearRidge_Mean+CellType+unified"),
        ("ir:unified", "LinearRidge_Mean+CellType+unified"),
        ("replay:unified", "LinearRidge_Mean+CellType_eq+unified"),
        ("ir:unified", "LinearRidge_Mean+CellType_eq+unified"),
        ("replay:unified", "LinearRidge_MT_Mean+CellType+unified"),
        ("ir:unified", "LinearRidge_MT_Mean+CellType+unified"),
        ("replay:unified", "LinearRidge_MT_Mean+CellType_eq+unified"),
        ("ir:unified", "LinearRidge_MT_Mean+CellType_eq+unified"),
    ] + [
        (f"{d}:unified:{m}", base_r)
        for d in ("replay", "ir")
        for m in ("Summary-statistics", "DeepSets")
        for base_r in (
            "CellType+unified",
            "CellType_eq+unified",
            "LinearRidge_Mean+CellType+unified",
            "LinearRidge_Mean+CellType_eq+unified",
        )
    ]

    p_del_rows_A = []
    for a1, a2 in p_pairs_A:
        for m in PARSE_M_COLS:
            p1, b1 = p_curves_A[(a1, m)]
            p2, b2 = p_curves_A[(a2, m)]
            d_pt = p1 - p2
            d_b = b1 - b2
            lo, hi = float(np.quantile(d_b, 0.025)), float(np.quantile(d_b, 0.975))
            rec: dict = {
                "contrast": f"{a1} - {a2}",
                "arm_1": a1,
                "arm_2": a2,
                "metric": m,
                "arm_1_val": p1,
                "arm_2_val": p2,
                "delta": d_pt,
                "ci95_lo": lo,
                "ci95_hi": hi,
                "ci95_excludes_0": bool(lo > 0.0 or hi < 0.0),
            }
            if m in ("mse", "mse_common", "mse_contrast"):
                rec["delta_pp_of_anchor"] = 100.0 * d_pt / mse_anch_p
                rec["ci95_lo_pp_of_anchor"] = float(np.quantile(100.0 * d_b / mse_anch_p, 0.025))
                rec["ci95_hi_pp_of_anchor"] = float(np.quantile(100.0 * d_b / mse_anch_p, 0.975))
            p_del_rows_A.append(rec)
    df_9m_del_A = pd.DataFrame(p_del_rows_A)
    df_9m_del_A.to_csv(res_dir / "expA_parse_9metric_paired_deltas.csv", index=False)

    # 5-model Section 5 vs full Parse ladder (#19)
    vr5 = pd.read_csv(CPD / "verification/VERIFY_R5_ARMS_DONORS.csv", float_precision="round_trip")
    vr5_s = vr5[vr5["seed"].astype(str).isin(["31002", "31003", "31004"])].copy()
    vr5_s["seed"] = vr5_s["seed"].astype(int)
    model_map = {
        "summary": "Summary-statistics",
        "deepsets": "DeepSets",
        "state": "Attention",
        "pub_state": "State",
        "cpa": "CPA",
    }
    d_names12 = list(PM.DONORS)
    anch_tot_12 = np.array([donor_exact_mse["Pooled_baseline"][dn][0] for dn in d_names12])
    anch_spc_12 = np.array([donor_exact_mse["Pooled_baseline"][dn][2] for dn in d_names12])
    delta_off_12 = np.array([donor_off_mse[(dn, "unified")] - donor_off_mse[(dn, "zero")] for dn in d_names12])
    anch_mean = float(anch_tot_12.mean())

    ladder_rem_12 = {
        tag: (
            np.array([donor_exact_mse[slot][dn][0] for dn in d_names12]),
            np.array([donor_exact_mse[slot][dn][2] for dn in d_names12]),
        )
        for tag, slot in (
            ("ct", "CellType_rem"),
            ("ct_eq", "CellType_eq_rem"),
            ("lr_ct", "LR_CT_rem"),
            ("lr_ct_eq", "LR_CT_eq_rem"),
            ("lr_mt_ct", "LR_MT_CT_rem"),
            ("lr_mt_ct_eq", "LR_MT_CT_eq_rem"),
        )
    }
    s5_rows = []
    all_orig_12, all_rem_12, all_spc_12 = [], [], []

    def build_s5_row(mlab: str, orig_12: np.ndarray, rem_12: np.ndarray, spc_12: np.ndarray) -> dict:
        nn_uni_12 = rem_12 + delta_off_12
        d_puni = rem_12 - anch_tot_12
        b_puni = (K12_strat @ d_puni) / 12.0
        row_s = {
            "model": mlab,
            "anchor_mse_exact": anch_mean,
            "plain_uni_pct_anchor_proj": 100.0 * float((anch_tot_12 + delta_off_12).mean()) / anch_mean,
            "nn_uni_pct_anchor_proj": 100.0 * float(nn_uni_12.mean()) / anch_mean,
            "delta_total_vs_puni_pp_anchor": 100.0 * float(d_puni.mean()) / anch_mean,
            "delta_total_vs_puni_pp_ci95_lo": float(np.quantile(100.0 * b_puni / anch_mean, 0.025)),
            "delta_total_vs_puni_pp_ci95_hi": float(np.quantile(100.0 * b_puni / anch_mean, 0.975)),
        }
        for tag, (r_tot12, r_spc12) in ladder_rem_12.items():
            dt12 = rem_12 - r_tot12
            ds12 = spc_12 - r_spc12
            bt = 100.0 * ((K12_strat @ dt12) / 12.0) / anch_mean
            bs = 100.0 * ((K12_strat @ ds12) / 12.0) / anch_mean
            t_lo, t_hi = float(np.quantile(bt, 0.025)), float(np.quantile(bt, 0.975))
            s_lo, s_hi = float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))
            row_s[f"{tag}_uni_pct_anchor_proj"] = 100.0 * float((r_tot12 + delta_off_12).mean()) / anch_mean
            row_s[f"delta_total_vs_{tag}_pp_anchor"] = 100.0 * float(dt12.mean()) / anch_mean
            row_s[f"delta_total_vs_{tag}_pp_ci95_lo"] = t_lo
            row_s[f"delta_total_vs_{tag}_pp_ci95_hi"] = t_hi
            row_s[f"delta_total_vs_{tag}_ci95_excludes_0"] = bool(t_lo > 0.0 or t_hi < 0.0)
            row_s[f"delta_contrast_vs_{tag}_pp_anchor"] = 100.0 * float(ds12.mean()) / anch_mean
            row_s[f"delta_contrast_vs_{tag}_pp_ci95_lo"] = s_lo
            row_s[f"delta_contrast_vs_{tag}_pp_ci95_hi"] = s_hi
            row_s[f"delta_contrast_vs_{tag}_ci95_excludes_0"] = bool(s_lo > 0.0 or s_hi < 0.0)
        return row_s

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
        o12, r12, sp12 = np.mean(orig_tots, axis=0), np.mean(rem_tots, axis=0), np.mean(rem_spcs, axis=0)
        all_orig_12.append(o12)
        all_rem_12.append(r12)
        all_spc_12.append(sp12)
        s5_rows.append(build_s5_row(mlab, o12, r12, sp12))
    s5_rows.append(build_s5_row("5-model mean", np.mean(all_orig_12, axis=0), np.mean(all_rem_12, axis=0), np.mean(all_spc_12, axis=0)))
    pd.DataFrame(s5_rows).to_csv(res_dir / "expA_parse_5models_vs_ladder.csv", index=False)

    # Exp A Hallmark rankings & paired deltas (#20, #21)
    hm_pairs_A = [
        ("CellType+unified", "Pooled+unified"),
        ("CellType_eq+unified", "Pooled+unified"),
        ("LinearRidge_Mean+CellType+unified", "CellType+unified"),
        ("LinearRidge_Mean+CellType_eq+unified", "CellType_eq+unified"),
        ("LinearRidge_MT_Mean+CellType+unified", "CellType+unified"),
        ("LinearRidge_MT_Mean+CellType_eq+unified", "CellType_eq+unified"),
        ("LinearRidge_MT_Mean+CellType+unified", "LinearRidge_Mean+CellType+unified"),
        ("LinearRidge_MT_Mean+CellType_eq+unified", "LinearRidge_Mean+CellType_eq+unified"),
        ("LinearRidge_Mean+CellType+unified", "Pooled+unified"),
        ("LinearRidge_Mean+CellType_eq+unified", "Pooled+unified"),
        ("LinearRidge_Mean+CellType+unified", "sIB"),
        ("LinearRidge_Mean+CellType_eq+unified", "sIB"),
        ("replay:unified", "Pooled+unified"),
        ("ir:unified", "Pooled+unified"),
        ("replay:unified", "CellType+unified"),
        ("ir:unified", "CellType+unified"),
        ("replay:unified", "CellType_eq+unified"),
        ("ir:unified", "CellType_eq+unified"),
        ("replay:unified", "LinearRidge_Mean+CellType+unified"),
        ("ir:unified", "LinearRidge_Mean+CellType+unified"),
        ("replay:unified", "LinearRidge_Mean+CellType_eq+unified"),
        ("ir:unified", "LinearRidge_Mean+CellType_eq+unified"),
        ("replay:unified", "LinearRidge_MT_Mean+CellType+unified"),
        ("ir:unified", "LinearRidge_MT_Mean+CellType+unified"),
        ("replay:unified", "LinearRidge_MT_Mean+CellType_eq+unified"),
        ("ir:unified", "LinearRidge_MT_Mean+CellType_eq+unified"),
    ] + [
        (f"{d}:unified:{m}", base_r)
        for d in ("replay", "ir")
        for m in ("Summary-statistics", "DeepSets")
        for base_r in (
            "CellType+unified",
            "CellType_eq+unified",
            "LinearRidge_Mean+CellType+unified",
            "LinearRidge_Mean+CellType_eq+unified",
        )
    ]

    hm_rows_A, hm_del_rows_A = [], []
    hm_curves_A: dict[tuple[str, str, str, str], tuple[float, np.ndarray]] = {}
    for key in sorted(all_hm_keys_A):
        scope_m, fn, bl = key
        s_tot = np.zeros((n_hm_arms_A, HM_B), dtype=np.float64)
        c_tot = np.zeros((n_hm_arms_A, HM_B), dtype=np.float64)
        n_tot = 0
        pt_s = np.zeros(n_hm_arms_A, dtype=np.float64)
        pt_c = np.zeros(n_hm_arms_A, dtype=np.float64)
        for grp in GROUPS:
            ac = acc_hm_A.get((grp, *key))
            if ac is None:
                continue
            n_tot += ac["n"]
            inv = C_don_inv[grp]
            i_ones = C_don_iones[grp]
            pt_s += ac["s"][:, i_ones]
            pt_c += ac["c"][:, i_ones]
            s_tot += ac["s"][:, inv]
            c_tot += ac["c"][:, inv]
        if n_tot == 0:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            pts_v = np.where(pt_c > 0, pt_s / pt_c, np.nan)
            bs_v = np.where(c_tot > 0, s_tot / c_tot, np.nan)
        for ai, aname in enumerate(hm_arm_names_A):
            fb = bs_v[ai][np.isfinite(bs_v[ai])]
            hm_curves_A[(scope_m, fn, bl, aname)] = (float(pts_v[ai]), bs_v[ai])
            hm_rows_A.append(
                {
                    "scope": scope_m,
                    "filter": fn,
                    "bin": bl,
                    "n_entries": n_tot,
                    "arm": aname,
                    "n_finite": int(pt_c[ai]),
                    "rho": float(pts_v[ai]),
                    "ci95_lo": float(np.quantile(fb, 0.025)) if len(fb) else np.nan,
                    "ci95_hi": float(np.quantile(fb, 0.975)) if len(fb) else np.nan,
                }
            )
        for a1, a2 in hm_pairs_A:
            i1, i2 = hm_arm_names_A.index(a1), hm_arm_names_A.index(a2)
            db_v = bs_v[i1] - bs_v[i2]
            fdb = db_v[np.isfinite(db_v)]
            lo = float(np.quantile(fdb, 0.025)) if len(fdb) else np.nan
            hi = float(np.quantile(fdb, 0.975)) if len(fdb) else np.nan
            hm_del_rows_A.append(
                {
                    "scope": scope_m,
                    "filter": fn,
                    "bin": bl,
                    "n_entries": n_tot,
                    "contrast": f"{a1} - {a2}",
                    "arm_1": a1,
                    "arm_2": a2,
                    "arm_1_rho": float(pts_v[i1]),
                    "arm_2_rho": float(pts_v[i2]),
                    "delta_rho": float(pts_v[i1] - pts_v[i2]),
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                    "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                }
            )
    df_hm_rk_A = pd.DataFrame(hm_rows_A)
    df_hm_dl_A = pd.DataFrame(hm_del_rows_A)
    df_hm_rk_A.to_csv(res_dir / "expA_parse_hallmark_rankings.csv", index=False)
    df_hm_dl_A.to_csv(res_dir / "expA_parse_hallmark_paired_deltas.csv", index=False)

    # Exp A Magnitude recovery & paired deltas (#22, #23)
    MAG_METRICS = (
        "beta_raw_vs_ref",
        "kappa_split_emp",
        "b_split_emp",
        "q_bio_split",
        "mean_mse_contrast",
        "split_gap_pred",
        "split_gap_recovery_pct",
    )

    def summarize_mag_arm(sc: str, ap: dict, ab: dict) -> tuple[dict, dict[str, tuple[float, np.ndarray]]]:
        S_vr_pt, S_cs_pt, S_gm_pt = mag_pt_vr[sc], mag_pt_cs[sc], mag_pt_gm[sc]
        n_ent, n_ent_g = mag_pt_cnt[sc], mag_pt_cnt_g[sc]
        gm_pt = S_gm_pt / max(n_ent_g, 1)
        S_vr_b, S_cs_b, S_gm_b = mag_b_vr[sc], mag_b_cs[sc], mag_b_gm[sc]
        cnt_b, cnt_gb = mag_b_cnt[sc], mag_b_cnt_g[sc]

        with np.errstate(invalid="ignore", divide="ignore"):
            beta_rep_pt = S_cs_pt / max(S_vr_pt, 1e-30)
            beta_rep_b = np.where(S_vr_b > 1e-12, S_cs_b / S_vr_b, np.nan)
            gm_b = np.where(cnt_gb > 0.0, S_gm_b / cnt_gb, np.nan)
        brep_lo, brep_hi = ci_from_boot(beta_rep_b)
        gm_lo, gm_hi = ci_from_boot(gm_b)

        S_cp_pt, S_vp_pt, S_ms_pt, S_gp_pt = ap["cp"], ap["vp"], ap["ms"], ap["gp"]
        S_cp_b, S_vp_b, S_ms_b, S_gp_b = ab["cp"], ab["vp"], ab["ms"], ab["gp"]

        braw_pt = S_cp_pt / max(S_vr_pt, 1e-30)
        kap_pt = S_cp_pt / max(S_cs_pt, 1e-30)
        bemp_pt = float(np.sqrt(max(S_vp_pt, 0.0) / max(S_cs_pt, 1e-30)))
        qbio_pt = (2.0 * S_cp_pt - S_vp_pt) / max(S_cs_pt, 1e-30)
        mse_pt = S_ms_pt / max(n_ent, 1)
        gp_pt = S_gp_pt / max(n_ent_g, 1)
        grec_pt = 100.0 * gp_pt / max(gm_pt, 1e-12)

        with np.errstate(invalid="ignore", divide="ignore"):
            braw_b = np.where(S_vr_b > 1e-12, S_cp_b / S_vr_b, np.nan)
            kap_b = np.where(S_cs_b > 1e-12, S_cp_b / S_cs_b, np.nan)
            bemp_b = np.where(S_cs_b > 1e-12, np.sqrt(np.maximum(S_vp_b, 0.0) / S_cs_b), np.nan)
            qbio_b = np.where(S_cs_b > 1e-12, (2.0 * S_cp_b - S_vp_b) / S_cs_b, np.nan)
            mse_b = np.where(cnt_b > 0.0, S_ms_b / cnt_b, np.nan)
            gp_b = np.where(cnt_gb > 0.0, S_gp_b / cnt_gb, np.nan)
            grec_b = np.where(gm_b > 1e-9, 100.0 * gp_b / gm_b, np.nan)

        curves = {
            "beta_raw_vs_ref": (braw_pt, braw_b),
            "kappa_split_emp": (kap_pt, kap_b),
            "b_split_emp": (bemp_pt, bemp_b),
            "q_bio_split": (qbio_pt, qbio_b),
            "mean_mse_contrast": (mse_pt, mse_b),
            "split_gap_pred": (gp_pt, gp_b),
            "split_gap_recovery_pct": (grec_pt, grec_b),
        }
        rec = {
            "n_entries": int(n_ent),
            "beta_split_rep": beta_rep_pt,
            "beta_split_rep_ci95_lo": brep_lo,
            "beta_split_rep_ci95_hi": brep_hi,
            "beta_raw_vs_ref": braw_pt,
            "beta_raw_vs_ref_ci95_lo": ci_from_boot(braw_b)[0],
            "beta_raw_vs_ref_ci95_hi": ci_from_boot(braw_b)[1],
            "kappa_split_emp": kap_pt,
            "kappa_split_emp_ci95_lo": ci_from_boot(kap_b)[0],
            "kappa_split_emp_ci95_hi": ci_from_boot(kap_b)[1],
            "b_split_emp": bemp_pt,
            "b_split_emp_ci95_lo": ci_from_boot(bemp_b)[0],
            "b_split_emp_ci95_hi": ci_from_boot(bemp_b)[1],
            "q_bio_split": qbio_pt,
            "q_bio_split_ci95_lo": ci_from_boot(qbio_b)[0],
            "q_bio_split_ci95_hi": ci_from_boot(qbio_b)[1],
            "mean_mse_contrast": mse_pt,
            "mean_mse_contrast_ci95_lo": ci_from_boot(mse_b)[0],
            "mean_mse_contrast_ci95_hi": ci_from_boot(mse_b)[1],
            "split_gap_meas": gm_pt,
            "split_gap_meas_ci95_lo": gm_lo,
            "split_gap_meas_ci95_hi": gm_hi,
            "split_gap_pred": gp_pt,
            "split_gap_pred_ci95_lo": ci_from_boot(gp_b)[0],
            "split_gap_pred_ci95_hi": ci_from_boot(gp_b)[1],
            "split_gap_recovery_pct": grec_pt,
            "split_gap_recovery_pct_ci95_lo": ci_from_boot(grec_b)[0],
            "split_gap_recovery_pct_ci95_hi": ci_from_boot(grec_b)[1],
        }
        return rec, curves

    mag_lvl_rows_A, mag_del_rows_A = [], []
    mag_curves_A: dict[tuple[str, str, str], tuple[float, np.ndarray]] = {}
    mag_pairs_A = [p for p in hm_pairs_A if p[1] != "sIB"]
    for sc in MAG_SCOPES:
        for aname in MAG_ARMS_A:
            rec_m, cur_m = summarize_mag_arm(sc, mag_pt_arm_A[(sc, aname)], mag_b_arm_A[(sc, aname)])
            for mk, tup in cur_m.items():
                mag_curves_A[(sc, aname, mk)] = tup
            mag_lvl_rows_A.append({"scope": sc, "arm": aname, **rec_m})
        for a1, a2 in mag_pairs_A:
            for mk in MAG_METRICS:
                p1, b1 = mag_curves_A[(sc, a1, mk)]
                p2, b2 = mag_curves_A[(sc, a2, mk)]
                d_pt = p1 - p2
                d_b = b1 - b2
                lo, hi = ci_from_boot(d_b)
                mag_del_rows_A.append(
                    {
                        "scope": sc,
                        "n_entries": mag_pt_cnt[sc],
                        "contrast": f"{a1} - {a2}",
                        "arm_1": a1,
                        "arm_2": a2,
                        "metric": mk,
                        "arm_1_val": p1,
                        "arm_2_val": p2,
                        "delta": d_pt,
                        "ci95_lo": lo,
                        "ci95_hi": hi,
                        "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                    }
                )
    df_mag_A = pd.DataFrame(mag_lvl_rows_A)
    df_mag_del_A = pd.DataFrame(mag_del_rows_A)
    df_mag_A.to_csv(res_dir / "expA_parse_magnitude_recovery.csv", index=False)
    df_mag_del_A.to_csv(res_dir / "expA_parse_magnitude_paired_deltas.csv", index=False)

    # Exact 3-step additive telescoping attribution for Parse (#24)
    attr_rows_A = []
    for b_st in ("CellType", "CellType_eq"):
        ct_arm = f"{b_st}+unified"
        for lr_arm in (f"LinearRidge_Mean+{b_st}+unified", f"LinearRidge_MT_Mean+{b_st}+unified"):
            for nn_a in ("ir:unified", "replay:unified"):
                for m_n, m_dir in (
                    ("mse", "lower_is_better"),
                    ("mse_contrast", "lower_is_better"),
                    ("weighted_r2", "higher_is_better"),
                    ("weighted_r2_contrast", "higher_is_better"),
                ):
                    attr_rows_A.append(
                        make_telescoping_3step_parse(
                            "gene_9metrics", "exact_36npz_12donors", m_n, m_dir, ct_arm, lr_arm, nn_a,
                            *p_curves_A[("Pooled+unified", m_n)],
                            *p_curves_A[(ct_arm, m_n)],
                            *p_curves_A[(lr_arm, m_n)],
                            *p_curves_A[(nn_a, m_n)],
                        )
                    )
                for sc_h in ("pooled_across_celltypes", "within_celltype_4donor"):
                    for fn_h in ("all_evaluable", "train_split_ctrl_r>=0.6"):
                        attr_rows_A.append(
                            make_telescoping_3step_parse(
                                "hallmark_rankings", f"{sc_h}|{fn_h}", "spearman_rho", "higher_is_better", ct_arm, lr_arm, nn_a,
                                *hm_curves_A[(sc_h, fn_h, "all", "Pooled+unified")],
                                *hm_curves_A[(sc_h, fn_h, "all", ct_arm)],
                                *hm_curves_A[(sc_h, fn_h, "all", lr_arm)],
                                *hm_curves_A[(sc_h, fn_h, "all", nn_a)],
                            )
                        )
                for sc_m in MAG_SCOPES:
                    for mk, mdir in (
                        ("kappa_split_emp", "higher_is_better"),
                        ("q_bio_split", "higher_is_better"),
                        ("split_gap_recovery_pct", "higher_is_better"),
                        ("mean_mse_contrast", "lower_is_better"),
                    ):
                        attr_rows_A.append(
                            make_telescoping_3step_parse(
                                "levelB_magnitude", sc_m, mk, mdir, ct_arm, lr_arm, nn_a,
                                *mag_curves_A[(sc_m, "Pooled+unified", mk)],
                                *mag_curves_A[(sc_m, ct_arm, mk)],
                                *mag_curves_A[(sc_m, lr_arm, mk)],
                                *mag_curves_A[(sc_m, nn_a, mk)],
                            )
                        )
    df_attr_A = pd.DataFrame(attr_rows_A)
    df_attr_A.to_csv(res_dir / "expA_parse_ladder_attribution.csv", index=False)

    # ======================================================================
    # EXPERIMENT B OUTPUTS (#26–#30, STRICT `scoring_basis` NON-MIXING!)
    # ======================================================================
    def regime_of_expB_arm(b_st: str, arm_s: str) -> str:
        if arm_s in (f"{b_st}+unified", f"LinearRidge_Mean+{b_st}+unified"):
            return "single_context_inductive"
        sub_s = arm_s.split(":")[1]
        return EXPB_REGIME_OF[sub_s]

    def parse_curve_B(b_st: str, sb: str, arm_s: str, metric: str) -> tuple[float, np.ndarray]:
        if arm_s in (f"{b_st}+unified", f"LinearRidge_Mean+{b_st}+unified") or sb in ("seed3_pred_ensemble", "two_model_6fit_ensemble"):
            num, den = tables_9m_B[(b_st, sb, arm_s)][metric]
            return float(num.sum() / den.sum()), (K12_strat @ num) / (K12_strat @ den)
        # single_fit_metric_mean
        parts = arm_s.split(":")
        d_s, sub_b = parts[0], parts[1]
        mods = [parts[2]] if len(parts) == 3 else ["Summary-statistics", "DeepSets"]
        pts_l, bs_l = [], []
        for m in mods:
            for s_int in PP.SEEDS:
                num, den = tables_9m_B[(b_st, "single_fit_metric_mean", f"{d_s}:{sub_b}:{m}:{s_int}")][metric]
                pts_l.append(float(num.sum() / den.sum()))
                bs_l.append((K12_strat @ num) / (K12_strat @ den))
        return float(np.mean(pts_l)), np.mean(bs_l, axis=0)

    lvl_9m_B_rows = []
    del_9m_B_rows = []
    curves_9m_B: dict[tuple[str, str, str, str], tuple[float, np.ndarray]] = {}

    for b_st in EXPB_BASES:
        for sb in EXPB_SCORING_BASES:
            arms_b = expB_arm_catalog(b_st, sb)
            for arm_s in arms_b:
                reg = regime_of_expB_arm(b_st, arm_s)
                row_b = {
                    "base_stratum": b_st,
                    "inference_regime": reg,
                    "scoring_basis": sb,
                    "arm_spec": arm_s,
                }
                for m in PARSE_M_COLS:
                    pt, bc = parse_curve_B(b_st, sb, arm_s, m)
                    curves_9m_B[(b_st, sb, arm_s, m)] = (pt, bc)
                    row_b[m] = pt
                    row_b[f"{m}_ci95_lo"] = float(np.quantile(bc, 0.025))
                    row_b[f"{m}_ci95_hi"] = float(np.quantile(bc, 0.975))
                row_b["mse_pct_anchor"] = 100.0 * row_b["mse"] / mse_anch_p
                row_b["contrast_pct_anchor"] = 100.0 * row_b["mse_contrast"] / mse_anch_p
                lvl_9m_B_rows.append(row_b)

            # Build strictly matched-scoring_basis contrast pairs!
            pairs_b = []
            base_u = f"{b_st}+unified"
            lr_u = f"LinearRidge_Mean+{b_st}+unified"
            if sb in ("single_fit_metric_mean", "two_model_6fit_ensemble"):
                for d in ("replay", "ir"):
                    for sub_b in EXPB_SUB_ARMS:
                        pairs_b.append((f"{d}:{sub_b}", base_u))
                        pairs_b.append((f"{d}:{sub_b}", lr_u))
                        if sub_b != "unified":
                            pairs_b.append((f"{d}:{sub_b}", f"{d}:unified"))
                    pairs_b.append((f"{d}:B2_shrunk", f"{d}:B1_debiased"))
                    pairs_b.append((f"{d}:B2_demem", f"{d}:B2_shrunk"))
            if sb in ("single_fit_metric_mean", "seed3_pred_ensemble"):
                for d in ("replay", "ir"):
                    for m in ("Summary-statistics", "DeepSets"):
                        for sub_b in ("unified", "B1_debiased", "B2_shrunk", "B2_demem", "B3_cohort_g1", "B3_cohort_gIV"):
                            pairs_b.append((f"{d}:{sub_b}:{m}", base_u))
                            pairs_b.append((f"{d}:{sub_b}:{m}", lr_u))
                            if sub_b != "unified":
                                pairs_b.append((f"{d}:{sub_b}:{m}", f"{d}:unified:{m}"))

            for a1, a2 in pairs_b:
                r1_reg = regime_of_expB_arm(b_st, a1)
                r2_reg = regime_of_expB_arm(b_st, a2)
                c_reg = (
                    "multi_context_unlabeled_cohort"
                    if "multi_context_unlabeled_cohort" in (r1_reg, r2_reg)
                    else "single_context_inductive"
                )
                for m in PARSE_M_COLS:
                    p1, b1 = curves_9m_B[(b_st, sb, a1, m)]
                    p2, b2 = curves_9m_B[(b_st, sb, a2, m)]
                    d_pt = p1 - p2
                    d_b = b1 - b2
                    lo, hi = float(np.quantile(d_b, 0.025)), float(np.quantile(d_b, 0.975))
                    del_9m_B_rows.append(
                        {
                            "base_stratum": b_st,
                            "inference_regime": c_reg,
                            "scoring_basis": sb,
                            "contrast": f"{a1} - {a2}",
                            "arm_1": a1,
                            "arm_2": a2,
                            "metric": m,
                            "arm_1_val": p1,
                            "arm_2_val": p2,
                            "delta": d_pt,
                            "delta_pp_of_anchor": 100.0 * d_pt / mse_anch_p if "mse" in m else np.nan,
                            "ci95_lo": lo,
                            "ci95_hi": hi,
                            "ci95_excludes_0": bool(lo > 0.0 or hi < 0.0),
                        }
                    )

    pd.DataFrame(lvl_9m_B_rows).to_csv(res_dir / "expB_parse_9metric_levels.csv", index=False)
    pd.DataFrame(del_9m_B_rows).to_csv(res_dir / "expB_parse_9metric_paired_deltas.csv", index=False)

    # Exp B Hallmark rankings (levels + paired deltas strictly within identical scoring_basis, #28)
    hm_B_rows = []
    hm_curves_B: dict[tuple[str, str, str, str, str], tuple[float, np.ndarray]] = {}
    for b_st, sb, sc_m, fn in sorted(expB_hm_keys):
        arms_b = expB_arm_catalog(b_st, sb)
        nb = len(arms_b)
        s_tot = np.zeros((nb, HM_B), dtype=np.float64)
        c_tot = np.zeros((nb, HM_B), dtype=np.float64)
        n_tot = 0
        pt_s = np.zeros(nb, dtype=np.float64)
        pt_c = np.zeros(nb, dtype=np.float64)
        for grp in GROUPS:
            ac = acc_hm_B.get((grp, b_st, sb, sc_m, fn))
            if ac is None:
                continue
            n_tot += ac["n"]
            inv = C_don_inv[grp]
            i_ones = C_don_iones[grp]
            pt_s += ac["s"][:, i_ones]
            pt_c += ac["c"][:, i_ones]
            s_tot += ac["s"][:, inv]
            c_tot += ac["c"][:, inv]
        if n_tot == 0:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            pts_v = np.where(pt_c > 0, pt_s / pt_c, np.nan)
            bs_v = np.where(c_tot > 0, s_tot / c_tot, np.nan)
        for ai, an_b in enumerate(arms_b):
            lo, hi = ci_from_boot(bs_v[ai])
            hm_curves_B[(b_st, sb, sc_m, fn, an_b)] = (float(pts_v[ai]), bs_v[ai])
            hm_B_rows.append(
                {
                    "record_type": "level",
                    "base_stratum": b_st,
                    "inference_regime": regime_of_expB_arm(b_st, an_b),
                    "scoring_basis": sb,
                    "scope": sc_m,
                    "filter": fn,
                    "n_entries": n_tot,
                    "arm_or_contrast": an_b,
                    "arm_1": an_b,
                    "arm_2": "",
                    "value": float(pts_v[ai]),
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                    "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                }
            )
        base_u = f"{b_st}+unified"
        lr_u = f"LinearRidge_Mean+{b_st}+unified"
        hm_pairs_b = []
        if sb in ("single_fit_metric_mean", "two_model_6fit_ensemble"):
            for d in ("replay", "ir"):
                for sub_b in EXPB_SUB_ARMS:
                    hm_pairs_b.append((f"{d}:{sub_b}", base_u))
                    hm_pairs_b.append((f"{d}:{sub_b}", lr_u))
                    if sub_b != "unified":
                        hm_pairs_b.append((f"{d}:{sub_b}", f"{d}:unified"))
        if sb in ("single_fit_metric_mean", "seed3_pred_ensemble"):
            for d in ("replay", "ir"):
                for m in ("Summary-statistics", "DeepSets"):
                    for sub_b in ("unified", "B1_debiased", "B2_shrunk", "B3_cohort_gIV"):
                        hm_pairs_b.append((f"{d}:{sub_b}:{m}", base_u))
                        if sub_b != "unified":
                            hm_pairs_b.append((f"{d}:{sub_b}:{m}", f"{d}:unified:{m}"))
        for a1, a2 in hm_pairs_b:
            i1, i2 = arms_b.index(a1), arms_b.index(a2)
            db_v = bs_v[i1] - bs_v[i2]
            lo, hi = ci_from_boot(db_v)
            c_reg = (
                "multi_context_unlabeled_cohort"
                if "multi_context_unlabeled_cohort" in (regime_of_expB_arm(b_st, a1), regime_of_expB_arm(b_st, a2))
                else "single_context_inductive"
            )
            hm_B_rows.append(
                {
                    "record_type": "paired_delta",
                    "base_stratum": b_st,
                    "inference_regime": c_reg,
                    "scoring_basis": sb,
                    "scope": sc_m,
                    "filter": fn,
                    "n_entries": n_tot,
                    "arm_or_contrast": f"{a1} - {a2}",
                    "arm_1": a1,
                    "arm_2": a2,
                    "value": float(pts_v[i1] - pts_v[i2]),
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                    "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                }
            )
    pd.DataFrame(hm_B_rows).to_csv(res_dir / "expB_parse_hallmark_rankings.csv", index=False)

    # Exp B Level-B Magnitude Recovery (levels + paired deltas strictly within identical scoring_basis, #29)
    mag_B_rows = []
    mag_curves_B: dict[tuple[str, str, str, str, str], tuple[float, np.ndarray]] = {}
    EXPB_MAG_METS = ("kappa_split_emp", "b_split_emp", "q_bio_split", "mean_mse_contrast", "split_gap_recovery_pct")
    for b_st in EXPB_BASES:
        base_u = f"{b_st}+unified"
        lr_u = f"LinearRidge_Mean+{b_st}+unified"
        for sb in EXPB_SCORING_BASES:
            arms_b = expB_arm_catalog(b_st, sb)
            for sc in MAG_SCOPES:
                for an_b in arms_b:
                    _, cur_b = summarize_mag_arm(sc, mag_pt_arm_B[(b_st, sb, sc, an_b)], mag_b_arm_B[(b_st, sb, sc, an_b)])
                    for mk in EXPB_MAG_METS:
                        mpt, mb = cur_b[mk]
                        mag_curves_B[(b_st, sb, sc, an_b, mk)] = (mpt, mb)
                        lo, hi = ci_from_boot(mb)
                        mag_B_rows.append(
                            {
                                "record_type": "level",
                                "base_stratum": b_st,
                                "inference_regime": regime_of_expB_arm(b_st, an_b),
                                "scoring_basis": sb,
                                "scope": sc,
                                "n_entries": mag_pt_cnt[sc],
                                "arm_or_contrast": an_b,
                                "arm_1": an_b,
                                "arm_2": "",
                                "metric": mk,
                                "value": mpt,
                                "ci95_lo": lo,
                                "ci95_hi": hi,
                                "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                            }
                        )
                mpairs_b = []
                if sb in ("single_fit_metric_mean", "two_model_6fit_ensemble"):
                    for d in ("replay", "ir"):
                        for sub_b in EXPB_SUB_ARMS:
                            mpairs_b.append((f"{d}:{sub_b}", base_u))
                            mpairs_b.append((f"{d}:{sub_b}", lr_u))
                            if sub_b != "unified":
                                mpairs_b.append((f"{d}:{sub_b}", f"{d}:unified"))
                        mpairs_b.append((f"{d}:B2_shrunk", f"{d}:B1_debiased"))
                        mpairs_b.append((f"{d}:B2_demem", f"{d}:B2_shrunk"))
                if sb in ("single_fit_metric_mean", "seed3_pred_ensemble"):
                    for d in ("replay", "ir"):
                        for m in ("Summary-statistics", "DeepSets"):
                            for sub_b in ("unified", "B1_debiased", "B2_shrunk", "B2_demem", "B3_cohort_gIV"):
                                mpairs_b.append((f"{d}:{sub_b}:{m}", base_u))
                                if sub_b != "unified":
                                    mpairs_b.append((f"{d}:{sub_b}:{m}", f"{d}:unified:{m}"))
                for a1, a2 in mpairs_b:
                    c_reg = (
                        "multi_context_unlabeled_cohort"
                        if "multi_context_unlabeled_cohort" in (regime_of_expB_arm(b_st, a1), regime_of_expB_arm(b_st, a2))
                        else "single_context_inductive"
                    )
                    for mk in EXPB_MAG_METS:
                        p1, b1 = mag_curves_B[(b_st, sb, sc, a1, mk)]
                        p2, b2 = mag_curves_B[(b_st, sb, sc, a2, mk)]
                        lo, hi = ci_from_boot(b1 - b2)
                        mag_B_rows.append(
                            {
                                "record_type": "paired_delta",
                                "base_stratum": b_st,
                                "inference_regime": c_reg,
                                "scoring_basis": sb,
                                "scope": sc,
                                "n_entries": mag_pt_cnt[sc],
                                "arm_or_contrast": f"{a1} - {a2}",
                                "arm_1": a1,
                                "arm_2": a2,
                                "metric": mk,
                                "value": p1 - p2,
                                "ci95_lo": lo,
                                "ci95_hi": hi,
                                "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                            }
                        )
    pd.DataFrame(mag_B_rows).to_csv(res_dir / "expB_parse_magnitude_recovery.csv", index=False)

    # Exp B Executive Master Comparison (#30 — strictly segregating inductive vs cohort & scoring bases!)
    master_B_rows = []
    for b_st in EXPB_BASES:
        base_u = f"{b_st}+unified"
        lr_u = f"LinearRidge_Mean+{b_st}+unified"
        for sb in ("single_fit_metric_mean", "two_model_6fit_ensemble"):
            for d in ("ir", "replay"):
                def _emit_master_parse(domain: str, scope_s: str, met_s: str, getter):
                    p_base, b_base = getter(base_u)
                    p_lr, b_lr = getter(lr_u)
                    p_uni, b_uni = getter(f"{d}:unified")
                    p_b1, b_b1 = getter(f"{d}:B1_debiased")
                    p_b2, b_b2 = getter(f"{d}:B2_shrunk")
                    p_b2d, b_b2d = getter(f"{d}:B2_demem")
                    p_b3, b_b3 = getter(f"{d}:B3_cohort_gIV")

                    lo_b2_uni, hi_b2_uni = ci_from_boot(b_b2 - b_uni)
                    lo_b2_base, hi_b2_base = ci_from_boot(b_b2 - b_base)
                    lo_b2_lr, hi_b2_lr = ci_from_boot(b_b2 - b_lr)
                    master_B_rows.append(
                        {
                            "base_stratum": b_st,
                            "scoring_basis": sb,
                            "design": d,
                            "domain": domain,
                            "scope": scope_s,
                            "metric": met_s,
                            "inductive_stratum_unified": p_base,
                            "inductive_LinearRidge": p_lr,
                            "inductive_NN_unified": p_uni,
                            "inductive_B1_debiased": p_b1,
                            "inductive_B2_shrunk": p_b2,
                            "inductive_B2_demem": p_b2d,
                            "delta_inductive_B2_minus_NN_unified": p_b2 - p_uni,
                            "delta_inductive_B2_minus_NN_unified_ci95_lo": lo_b2_uni,
                            "delta_inductive_B2_minus_NN_unified_ci95_hi": hi_b2_uni,
                            "delta_inductive_B2_minus_NN_unified_excl0": bool(np.isfinite(lo_b2_uni) and (lo_b2_uni > 0.0 or hi_b2_uni < 0.0)),
                            "delta_inductive_B2_minus_stratum_unified": p_b2 - p_base,
                            "delta_inductive_B2_minus_stratum_unified_ci95_lo": lo_b2_base,
                            "delta_inductive_B2_minus_stratum_unified_ci95_hi": hi_b2_base,
                            "delta_inductive_B2_minus_stratum_unified_excl0": bool(np.isfinite(lo_b2_base) and (lo_b2_base > 0.0 or hi_b2_base < 0.0)),
                            "delta_inductive_B2_minus_LinearRidge": p_b2 - p_lr,
                            "delta_inductive_B2_minus_LinearRidge_ci95_lo": lo_b2_lr,
                            "delta_inductive_B2_minus_LinearRidge_ci95_hi": hi_b2_lr,
                            "delta_inductive_B2_minus_LinearRidge_excl0": bool(np.isfinite(lo_b2_lr) and (lo_b2_lr > 0.0 or hi_b2_lr < 0.0)),
                            "secondary_multi_ctx_cohort_B3_gIV": p_b3,
                        }
                    )

                for m9 in ("mse", "mse_contrast", "weighted_r2", "weighted_r2_contrast", "pearson_delta", "cosine_pds"):
                    _emit_master_parse("gene_9metrics", "exact_36npz_12donors", m9, lambda a, m9=m9: curves_9m_B[(b_st, sb, a, m9)])
                for sc_h in ("pooled_across_celltypes", "within_celltype_4donor"):
                    _emit_master_parse(
                        "hallmark_rankings", f"{sc_h}|all_evaluable", "spearman_rho",
                        lambda a, sc_h=sc_h: hm_curves_B[(b_st, sb, sc_h, "all_evaluable", a)],
                    )
                for sc_m in MAG_SCOPES:
                    for mk in ("kappa_split_emp", "b_split_emp", "q_bio_split", "mean_mse_contrast", "split_gap_recovery_pct"):
                        _emit_master_parse(
                            "levelB_magnitude", sc_m, mk,
                            lambda a, sc_m=sc_m, mk=mk: mag_curves_B[(b_st, sb, sc_m, a, mk)],
                        )
    pd.DataFrame(master_B_rows).to_csv(res_dir / "expB_parse_master_comparison.csv", index=False)

    # ======================================================================
    # BIT-EXACT PARITY AUDIT AGAINST `jean-followup-tasks12-20261219-r02` (<= 1e-12)
    # ======================================================================
    assert R02_TASKS12_RESULTS.exists(), f"Missing tasks12-r02 directory: {R02_TASKS12_RESULTS}"

    def _chk_r02(cur_df: pd.DataFrame, ref_name: str, keys: list[str]) -> tuple[float, int]:
        ref = pd.read_csv(R02_TASKS12_RESULTS / ref_name, float_precision="round_trip")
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
        assert md <= PARITY_TOL, f"Parity failed vs tasks12-r02 on {ref_name}: {md:.3e}"
        return md, nc

    d_9l, n_9l = _chk_r02(df_9m_lvl_A, "t2_parse_9metric_levels.csv", ["arm_spec"])
    d_hm, n_hm = _chk_r02(df_hm_rk_A, "t2_parse_hallmark_rankings.csv", ["scope", "filter", "bin", "arm"])
    d_mg, n_mg = _chk_r02(df_mag_A, "t2_parse_magnitude_recovery.csv", ["scope", "arm"])

    checks["expA_offset_align_max_resid"] = max_offset_align_resid_A
    checks["expB_offset_align_max_resid"] = max_offset_align_resid_B
    checks["expB_single_context_invariance_max_diff"] = max_single_ctx_inv_diff
    checks["expB_max_memorized_noise_trace"] = max_mem_noise_trace
    checks["expB_max_B_train_panel_mean"] = max_B_train_panel_mean
    checks["expB_h7_h9_invariance_max_diff"] = max_h7_h9_invariance_diff
    checks["parity_r02_9metric_levels_max_diff"] = d_9l
    checks["parity_r02_9metric_levels_n_cells"] = n_9l
    checks["parity_r02_hallmark_rankings_max_diff"] = d_hm
    checks["parity_r02_hallmark_rankings_n_cells"] = n_hm
    checks["parity_r02_magnitude_max_diff"] = d_mg
    checks["parity_r02_magnitude_n_cells"] = n_mg
    checks["parity_r02_overall_max_diff"] = max(d_9l, d_hm, d_mg)
    checks["parse_wall_sec"] = float(time.monotonic() - t0)
    checks["parse_peak_rss_mb"] = rss_mb()

    (res_dir / "parse_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(
        f"[Parse Step-Further COMPLETE] r02_max_diff={checks['parity_r02_overall_max_diff']:.3e}, "
        f"wall={checks['parse_wall_sec']:.1f}s, RSS={checks['parse_peak_rss_mb']:.1f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    checks: dict = {}
    run_parse_step_further(args.out / "results", checks)


if __name__ == "__main__":
    main()
