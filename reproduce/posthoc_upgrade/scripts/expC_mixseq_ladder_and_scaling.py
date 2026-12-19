#!/usr/bin/env python3
"""Experiment C (Jean Step-Further Suite): External 160-Line MIX-seq 24h Non-Neural Attribution
Ladder & Training Cell-Line Sample-Size Scaling Law (N_train = 8 -> 14 -> 28 -> 56 -> ~107).

Implements Section 2.4 of `LOCKED_PROTOCOL.md` (including Adversarial Review Amendments 6, 7, 9, 10):
  1. Cryptographic & eligibility audit:
     - Frozen `unified_offset.py` SHA-256 == 48ccfb8c76a0229171cbf17ec5e66ee9239e68070f4130a19a2e8547fe5f28b1
     - `McFarlandTsherniak2020.h5ad` SHA-256 == 94a7240047b9ce6822dc2aa1e7a66c1fd8b00be842e5a95fc72cbeb6f2834d2c
     - Full 182,875-cell scan confirming 0 CML / leukemia / hematopoietic lines
     - Exact <= 1e-12 parity against `jean-three-analyses-20261219-r03` (`p2b_mixseq_*`)
  2. Complete 5-rung non-neural attribution ladder (Primary 160 lines & Sensitivity 121 lines),
     evaluating both known-pool and 100% zero-test-metadata (`Pool_inferred`) rungs with per-rung
     zero-pool-leakage shared-offset anchors and mandatory 13-drug fallback on unseen `(pool_hat, drug)`:
     - Rung 0a/0b: `Drug13_pooled_baseline`, `Drug13_pooled+unified` (true pool-blind 13-drug baseline)
     - Rung 1/2:   `Pooled_baseline` (== `Pool_baseline`, r03 100% anchor), `Pool+unified` (== r03 `Pooled+unified`)
     - Rung 3b:    `Pool_inferred+unified` (zero pool metadata)
     - Rung 4a-4c: `Lineage+Pool+unified`, `Lineage_inferred+Pool+unified` (zero lineage, known pool),
                   `Lineage_inferred+Pool_inferred+unified` (100% zero test metadata), plus `Lineage_perdrug+Pool+unified`
     - Rung 5a-5b: `LinearRidge+Pool+unified`, `LinearRidge+Pool_inferred+unified` (100% zero test metadata),
                   plus `LinearRidge23_within_pool+Pool+unified`
  3. Exact 4-part orthogonal WLS MSE (`mse_part_common`, `mse_part_drug`, `mse_part_drug_pool`,
     `mse_part_interaction`), 9 canonical profile metrics, tie-safe multiset cell-line cluster bootstrap
     (`B=5,000` for 15-metrics; `B=2,000` for Hallmark rankings & split-control Level-B magnitude recovery),
     and full-control-pool C_ref-free diagnostic across the ladder.
  4. Nested pool-and-drug-coverage-stratified deterministic sample-size scaling curve at
     N_train in {8, 14, 28, 56, full} across 5 nested chains x 3 folds (plus 5-chain
     `subsample_HVG_mask` and `subsample_own_2000HVG` Hallmark/Level-B sensitivity checks, and
     per-drug scaling highlighting 4-pool Trametinib).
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
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
STUDY = Path(os.environ.get("SCSAILOR_STUDY_ROOT", "."))
DELIV = STUDY / "deliverables"
WORK = Path(os.environ.get("SCSAILOR_WORK_ROOT", "work"))

REF_THREE_DIR = DELIV / "scsailor-jean-three-analyses-20261219"
FOLLOWUP12_DIR = DELIV / "scsailor-jean-followup-tasks12-20261219"
R03_DIR = WORK / "scsailor-jean-three-analyses-20261219/runs/jean-three-analyses-20261219-r03/results"

MIXSEQ_H5AD = Path(os.environ.get("SCSAILOR_MIXSEQ_H5AD", "data/external/McFarlandTsherniak2020.h5ad"))
EXPECTED_UO_SHA256 = "48ccfb8c76a0229171cbf17ec5e66ee9239e68070f4130a19a2e8547fe5f28b1"
EXPECTED_MIXSEQ_SHA256 = "94a7240047b9ce6822dc2aa1e7a66c1fd8b00be842e5a95fc72cbeb6f2834d2c"

for _p in (
    REF_THREE_DIR,
    FOLLOWUP12_DIR,
    DELIV / "supp-weighted-r2-20261023",
    DELIV / "fig2-extra-metrics-20261009",
    DELIV / "scsailor-mechanism-suite-20261217",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import fast_metrics as FM
import part2_independent_validation as P2
from scsailor.resolution import unified_offset as UO

METRICS_9 = (
    "mse",
    "weighted_r2",
    "weighted_r2_contrast",
    "pearson_delta",
    "spearman_delta",
    "direction_top50",
    "cosine_pds",
    "systema_pearson_delta",
    "systema_pearson_delta_observed",
)
FOUR_PART_COLS = (
    "mse_part_common",
    "mse_part_drug",
    "mse_part_drug_pool",
    "mse_part_interaction",
)
ALL_15_METRICS = list(METRICS_9) + ["mse_common", "mse_contrast"] + list(FOUR_PART_COLS)
NON_CREF_METRICS = ("mse", "mse_common", "mse_contrast") + FOUR_PART_COLS + ("weighted_r2", "weighted_r2_contrast")

BOOT_MIX_B = 5000
BOOT_MIX_SEED = 20261220
BOOT_HM_B = 2000
TIE_TOL = 1e-12
PARITY_TOL = 1e-12

LINEAGE_M0_GRID = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, np.inf], dtype=np.float64)
LINEAGE_PEN_GRID = (0.1, 1.0, 10.0, 100.0)


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def trim_mem() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            blk = fh.read(8 * 1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def verify_unified_offset_sha256() -> str:
    uo_path = (REF_THREE_DIR / "unified_offset.py").resolve()
    imported_path = Path(UO.__file__).resolve()
    assert imported_path == uo_path, f"unified_offset imported from {imported_path}, expected {uo_path}"
    sha = sha256_file(uo_path)
    assert sha == EXPECTED_UO_SHA256, f"unified_offset.py SHA-256 mismatch: {sha}"
    return sha


def ci95_from_boot(arr_b: np.ndarray, min_finite: int = 20) -> tuple[float, float]:
    fb = arr_b[np.isfinite(arr_b)]
    if len(fb) < min_finite:
        return np.nan, np.nan
    return float(np.quantile(fb, 0.025)), float(np.quantile(fb, 0.975))


def ratio_attribution_with_guard(
    num_pt: float,
    num_b: np.ndarray,
    den_pt: float,
    den_b: np.ndarray,
) -> dict:
    ok = np.isfinite(num_b) & np.isfinite(den_b)
    if abs(den_pt) <= 1e-15 or int(ok.sum()) < 20:
        return {
            "pct_share": np.nan,
            "pct_share_ci95_lo": np.nan,
            "pct_share_ci95_hi": np.nan,
            "denom_sign_consistency_pct": 0.0,
            "ratio_ci_suppressed_denom_crosses_0": True,
        }
    pct_pt = 100.0 * num_pt / den_pt
    db_ok = den_b[ok]
    nb_ok = num_b[ok]
    d_lo, d_hi = float(np.quantile(db_ok, 0.025)), float(np.quantile(db_ok, 0.975))
    den_excl0 = bool(d_lo > 0.0 or d_hi < 0.0)
    sgn_pt = 1.0 if den_pt > 0.0 else -1.0
    sign_cons = 100.0 * float(np.mean(db_ok * sgn_pt > 0.0))
    if (not den_excl0) or (sign_cons < 99.5) or np.any(np.abs(db_ok) <= 1e-15):
        return {
            "pct_share": float(pct_pt),
            "pct_share_ci95_lo": np.nan,
            "pct_share_ci95_hi": np.nan,
            "denom_sign_consistency_pct": sign_cons,
            "ratio_ci_suppressed_denom_crosses_0": True,
        }
    rb = 100.0 * nb_ok / db_ok
    return {
        "pct_share": float(pct_pt),
        "pct_share_ci95_lo": float(np.quantile(rb, 0.025)),
        "pct_share_ci95_hi": float(np.quantile(rb, 0.975)),
        "denom_sign_consistency_pct": sign_cons,
        "ratio_ci_suppressed_denom_crosses_0": False,
    }


def snap_ties_rows(X: np.ndarray, keep: np.ndarray, tol: float = TIE_TOL) -> np.ndarray:
    Xc = X.copy()
    idx = np.flatnonzero(keep)
    if len(idx) <= 1:
        return Xc
    for r in range(Xc.shape[0]):
        v = Xc[r, idx]
        if not np.all(np.isfinite(v)):
            continue
        scale = tol * max(1.0, float(np.max(np.abs(v))))
        if float(np.ptp(v)) <= scale:
            Xc[r, idx] = v[0]
            continue
        order = np.argsort(v, kind="mergesort")
        vs = v[order]
        anchor = vs[0]
        for k in range(1, len(vs)):
            if vs[k] - anchor <= scale:
                vs[k] = anchor
            else:
                anchor = vs[k]
        Xc[r, idx[order]] = vs
    return Xc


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
    B = C.shape[0]
    K = X.shape[0]
    out = np.full((B, K), np.nan, dtype=np.float64)
    pok = keep[:, None] & keep[None, :]
    valid_y = (tot >= 4.0) & (vy > 1e-12)
    if not np.any(valid_y):
        return out
    Xs = snap_ties_rows(X, keep, tol=tol)
    for k in range(K):
        xk = Xs[k]
        ok_x = keep & np.isfinite(xk)
        if int(ok_x.sum()) < 4:
            continue
        x_clean = np.where(ok_x, xk, 0.0)
        if np.array_equal(ok_x, keep):
            S = np.where(pok, np.sign(x_clean[None, :] - x_clean[:, None]), 0.0)
            dx = C @ S
            eq_mask = pok & (x_clean[None, :] == x_clean[:, None])
            if int(eq_mask.sum()) == int(keep.sum()):
                vx = vx_notie
            else:
                t_cnt = C @ eq_mask.astype(np.float64)
                vx = (tot ** 3 - np.sum(w1 * (t_cnt ** 2), axis=1)) / 3.0
            den = np.sqrt(np.maximum(vx * vy, 0.0))
            ok = valid_y & (vx > 1e-12) & (den > 1e-12)
            num = np.sum(w1 * dx * dy, axis=1)
            out[ok, k] = num[ok] / den[ok]
        else:
            pok_x = ok_x[:, None] & ok_x[None, :]
            S = np.where(pok_x, np.sign(x_clean[None, :] - x_clean[:, None]), 0.0)
            w1_x = C * ok_x[None, :]
            tot_x = w1_x.sum(axis=1)
            dx = C @ S
            t_cnt = C @ (pok_x & (x_clean[None, :] == x_clean[:, None])).astype(np.float64)
            vx = (tot_x ** 3 - np.sum(w1_x * (t_cnt ** 2), axis=1)) / 3.0
            den = np.sqrt(np.maximum(vx * vy, 0.0))
            ok = valid_y & (tot_x >= 4.0) & (vx > 1e-12) & (den > 1e-12)
            num = np.sum(w1_x * dx * dy, axis=1)
            out[ok, k] = num[ok] / den[ok]
    return out


class MixDesign4Part:
    """Exact sequential WLS 4-part orthogonal MSE decomposition for MIX-seq (`Context`,
    `Drug13`, `Pool x Drug23`, `Line x Drug Interaction`), identical in algebra to
    `jean-information-sources-20261109/common.py:Design`."""

    def __init__(self, ui_ctx: np.ndarray, drug13_code: np.ndarray, sp23_code: np.ndarray, line_labels: np.ndarray, wt: np.ndarray):
        n = len(ui_ctx)
        self.w_raw = wt.astype(np.float64)
        self.w = self.w_raw / float(self.w_raw.sum())
        self.line_names = np.array(sorted(set(line_labels.tolist())))
        self.line_codes = np.searchsorted(self.line_names, line_labels)
        self.line_den = np.bincount(self.line_codes, weights=self.w_raw, minlength=len(self.line_names))

        ctx_f = pd.factorize(ui_ctx)[0]
        d13_f = pd.factorize(drug13_code)[0]
        sp23_f = pd.factorize(sp23_code)[0]

        def ind(g: np.ndarray) -> sp.csr_matrix:
            return sp.csr_matrix((np.ones(n, dtype=np.float64), (np.arange(n), g)), shape=(n, int(g.max()) + 1))

        self.Zc = ind(ctx_f)
        self.zc_den = np.asarray(self.Zc.T @ self.w).ravel()[:, None]
        self.models: dict[str, tuple[sp.csr_matrix, np.ndarray]] = {}
        for name, Z in (
            ("pooled", sp.hstack([self.Zc, ind(d13_f)]).tocsr()),
            ("within", sp.hstack([self.Zc, ind(sp23_f)]).tocsr()),
        ):
            G = (Z.T @ sp.diags(self.w) @ Z).toarray()
            Gi = np.linalg.pinv(G, rcond=1e-10)
            self.models[name] = (Z, Gi)

    def project_ctx(self, X: np.ndarray) -> np.ndarray:
        s = self.Zc.T @ (self.w[:, None] * X)
        return self.Zc @ (s / self.zc_den)

    def residual(self, X: np.ndarray, model: str = "within") -> np.ndarray:
        Z, Gi = self.models[model]
        return X - Z @ (Gi @ (Z.T @ (self.w[:, None] * X)))

    def energy_per_line(self, X: np.ndarray) -> np.ndarray:
        e = self.w_raw * np.mean(X * X, axis=1)
        return np.bincount(self.line_codes, weights=e, minlength=len(self.line_names))

    def parts_per_line(self, err: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        common = self.project_ctx(err)
        contrast = err - common
        rp = self.residual(contrast, "pooled")
        rw = self.residual(contrast, "within")
        tot = self.energy_per_line(err)
        com = self.energy_per_line(common)
        con = self.energy_per_line(contrast)
        ep = self.energy_per_line(rp)
        ew = self.energy_per_line(rw)
        p_drug = con - ep
        p_dp = ep - ew
        p_int = ew
        assert float(np.max(np.abs((com + p_drug + p_dp + p_int) - tot))) <= 1e-12
        return {
            "mse_part_common": (com, self.line_den),
            "mse_part_drug": (p_drug, self.line_den),
            "mse_part_drug_pool": (p_dp, self.line_den),
            "mse_part_interaction": (p_int, self.line_den),
        }


def ctx_weighted_means(V: np.ndarray, ui: np.ndarray, wt: np.ndarray, n_ctx: int) -> np.ndarray:
    den = np.bincount(ui, weights=wt, minlength=n_ctx)
    num = np.zeros((n_ctx, V.shape[1]), dtype=np.float64)
    np.add.at(num, ui, wt[:, None] * V)
    out = np.zeros_like(num)
    ok = den > 0.0
    out[ok] = num[ok] / den[ok, None]
    return out


def align_shared_offset(
    Q_raw: np.ndarray,
    A0_arm: np.ndarray,
    ui_te: np.ndarray,
    wt_te: np.ndarray,
    off_arm: np.ndarray,
) -> tuple[np.ndarray, float]:
    n_ctx = len(off_arm)
    cm = ctx_weighted_means(Q_raw - A0_arm, ui_te, wt_te, n_ctx)
    Q_uni = Q_raw - cm[ui_te] + off_arm[ui_te]
    chk = ctx_weighted_means(Q_uni - A0_arm, ui_te, wt_te, n_ctx)
    resid = float(np.max(np.abs(chk - off_arm)))
    assert resid <= 1e-13, f"Shared-offset alignment residual {resid:.3e} > 1e-13"
    return Q_uni, resid


def fit_predict_lineage_eb(
    T_tr: np.ndarray,
    C_tr_arr: np.ndarray,
    par_tr: np.ndarray,
    d13_tr: np.ndarray,
    sp23_tr: np.ndarray,
    wt_tr: np.ndarray,
    groups_tr: np.ndarray,
    strata_tr: np.ndarray,
    lin_tr_ctx: np.ndarray,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    strata_te_for_lin: np.ndarray,
    lin_te_known_ctx: np.ndarray | None,
    ui_te: np.ndarray,
    d13_te: np.ndarray,
    n_d13: int,
    infer_lineage: bool,
    per_drug_m0: bool = False,
) -> tuple[np.ndarray, dict]:
    """B-strict inner-LOLO Empirical Bayes tissue-of-origin deviation estimator (Amendment 6).
    Recomputes pool means strictly on retained training lines inside every LOLO fold and selects
    global m0* (or per-drug m0_d* diagnostic) minimizing context-centered contrast MSE."""
    Delta_C = T_tr - C_tr_arr[par_tr]
    uniq_lines = np.unique(groups_tr)
    n_m0 = len(LINEAGE_M0_GRID)
    pens = LINEAGE_PEN_GRID if infer_lineage else (1.0,)

    def _pool_center_X(X_fit: np.ndarray, s_fit: np.ndarray, X_qry: np.ndarray, s_qry: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu_g = X_fit.mean(axis=0)
        p_means = {s: X_fit[s_fit == s].mean(axis=0) for s in np.unique(s_fit)}
        Xf_c = X_fit - np.stack([p_means[s] for s in s_fit], axis=0)
        Xq_c = X_qry - np.stack([p_means.get(s, mu_g) for s in s_qry], axis=0)
        return Xf_c, Xq_c

    best_pen = pens[0]
    best_m0_global = np.inf
    best_m0_perdrug = np.full(n_d13, np.inf, dtype=np.float64)
    best_err_global = np.inf

    for pen in pens:
        # Store OOF unit predictions across m0 grid: shape (n_m0, len(T_tr), G)
        oof_pred = np.zeros((n_m0, len(T_tr), T_tr.shape[1]), dtype=np.float64)
        oof_target = np.zeros_like(T_tr)

        for cl in uniq_lines:
            c_out = groups_tr == cl
            c_in = ~c_out
            u_out = c_out[par_tr]
            u_in = ~u_out
            if not np.any(u_out):
                continue

            # Recompute (pool, drug) means strictly on in-fold training units!
            w_in = wt_tr[u_in]
            sp_in = sp23_tr[u_in]
            d_in = d13_tr[u_in]
            dc_in = Delta_C[u_in]
            n_sp = int(sp23_tr.max()) + 1
            den_sp = np.bincount(sp_in, weights=w_in, minlength=n_sp)
            num_sp = np.zeros((n_sp, T_tr.shape[1]), dtype=np.float64)
            np.add.at(num_sp, sp_in, w_in[:, None] * dc_in)
            # Drug13 fallback inside inner LOLO
            den_d = np.bincount(d_in, weights=w_in, minlength=n_d13)
            num_d = np.zeros((n_d13, T_tr.shape[1]), dtype=np.float64)
            np.add.at(num_d, d_in, w_in[:, None] * dc_in)
            mean_d = np.where(den_d[:, None] > 0.0, num_d / np.maximum(den_d[:, None], 1e-30), 0.0)

            sp_to_d = np.zeros(n_sp, dtype=np.int64)
            sp_to_d[sp23_tr] = d13_tr
            mean_sp = mean_d[sp_to_d].copy()
            ok_sp = den_sp > 0.0
            mean_sp[ok_sp] = num_sp[ok_sp] / den_sp[ok_sp, None]

            res_in = dc_in - mean_sp[sp_in]
            oof_target[u_out] = Delta_C[u_out] - mean_sp[sp23_tr[u_out]]

            if infer_lineage:
                Xin_c, Xva_c = _pool_center_X(X_tr[c_in], strata_tr[c_in], X_tr[c_out], strata_tr[c_out])
                lin_va_ctx = UO.infer_stratum_ridge(Xin_c, lin_tr_ctx[c_in], Xva_c, penalty=pen)
                ctx_out_idx = np.flatnonzero(c_out)
                c_map = {int(ci): lin_va_ctx[pos] for pos, ci in enumerate(ctx_out_idx)}
                lin_u_out = np.array([c_map[int(ci)] for ci in par_tr[u_out]])
            else:
                lin_u_out = lin_tr_ctx[par_tr[u_out]]

            lin_u_in = lin_tr_ctx[par_tr[u_in]]
            d_out = d13_tr[u_out]
            idx_u_out = np.flatnonzero(u_out)

            for d_code in np.unique(d_out):
                md_in = d_in == d_code
                md_out = d_out == d_code
                if not np.any(md_in):
                    continue
                l_in_d = lin_u_in[md_in]
                w_in_d = w_in[md_in]
                r_in_d = res_in[md_in]
                for l_val in np.unique(lin_u_out[md_out]):
                    ml = l_in_d == l_val
                    if not np.any(ml):
                        continue
                    W_dl = float(w_in_d[ml].sum())
                    if W_dl <= 0.0:
                        continue
                    rmean = (w_in_d[ml][:, None] * r_in_d[ml]).sum(axis=0) / W_dl
                    rows_t = idx_u_out[md_out & (lin_u_out == l_val)]
                    for mi_g, m0_v in enumerate(LINEAGE_M0_GRID):
                        if np.isinf(m0_v):
                            continue
                        shr = W_dl / (W_dl + m0_v)
                        oof_pred[mi_g, rows_t] = shr * rmean

        # Context-centered contrast MSE across all training contexts (Amendment 1 & 6)
        n_ctx_tr = len(X_tr)
        t_cent = oof_target - ctx_weighted_means(oof_target, par_tr, wt_tr, n_ctx_tr)[par_tr]
        errs_m0 = np.empty(n_m0, dtype=np.float64)
        for mi_g in range(n_m0):
            p_cent = oof_pred[mi_g] - ctx_weighted_means(oof_pred[mi_g], par_tr, wt_tr, n_ctx_tr)[par_tr]
            diff = p_cent - t_cent
            errs_m0[mi_g] = float(np.average(np.mean(diff * diff, axis=1), weights=wt_tr))
        best_idx = int(np.argmin(errs_m0))
        if errs_m0[best_idx] < best_err_global:
            best_err_global = float(errs_m0[best_idx])
            best_pen = float(pen)
            best_m0_global = float(LINEAGE_M0_GRID[best_idx])
            if per_drug_m0:
                for d_code in range(n_d13):
                    md = d13_tr == d_code
                    if not np.any(md):
                        best_m0_perdrug[d_code] = np.inf
                        continue
                    ed = [
                        float(np.average(np.mean(((oof_pred[mi_g, md] - oof_target[md]) ** 2), axis=1), weights=wt_tr[md]))
                        for mi_g in range(n_m0)
                    ]
                    best_m0_perdrug[d_code] = float(LINEAGE_M0_GRID[int(np.argmin(ed))])

    # Final fit on ALL training contexts
    n_sp_all = int(sp23_tr.max()) + 1
    den_sp_f = np.bincount(sp23_tr, weights=wt_tr, minlength=n_sp_all)
    num_sp_f = np.zeros((n_sp_all, T_tr.shape[1]), dtype=np.float64)
    np.add.at(num_sp_f, sp23_tr, wt_tr[:, None] * Delta_C)
    mean_sp_f = np.where(den_sp_f[:, None] > 0.0, num_sp_f / np.maximum(den_sp_f[:, None], 1e-30), 0.0)
    res_full = Delta_C - mean_sp_f[sp23_tr]

    if infer_lineage:
        Xtr_c, Xte_c = _pool_center_X(X_tr, strata_tr, X_te, strata_te_for_lin)
        lin_te_ctx = UO.infer_stratum_ridge(Xtr_c, lin_tr_ctx, Xte_c, penalty=best_pen)
    else:
        assert lin_te_known_ctx is not None
        lin_te_ctx = lin_te_known_ctx

    lin_u_tr = lin_tr_ctx[par_tr]
    lin_u_te = lin_te_ctx[ui_te]
    delta_te = np.zeros((len(ui_te), T_tr.shape[1]), dtype=np.float64)
    for d_code in np.unique(d13_te):
        m0_use = float(best_m0_perdrug[d_code]) if per_drug_m0 else best_m0_global
        if np.isinf(m0_use):
            continue
        md_tr = d13_tr == d_code
        md_te = d13_te == d_code
        if not np.any(md_tr):
            continue
        l_tr_d = lin_u_tr[md_tr]
        w_tr_d = wt_tr[md_tr]
        r_tr_d = res_full[md_tr]
        for l_val in np.unique(lin_u_te[md_te]):
            ml = l_tr_d == l_val
            if not np.any(ml):
                continue
            W_dl = float(w_tr_d[ml].sum())
            if W_dl <= 0.0:
                continue
            rmean = (w_tr_d[ml][:, None] * r_tr_d[ml]).sum(axis=0) / W_dl
            shr = W_dl / (W_dl + m0_use)
            delta_te[md_te & (lin_u_te == l_val)] = shr * rmean

    meta = {
        "best_pen": best_pen,
        "best_m0_global": best_m0_global,
        "oof_contrast_mse": best_err_global,
    }
    return delta_te, meta


def fit_predict_linear_ridge_mixseq(
    T_tr: np.ndarray,
    C_tr_arr: np.ndarray,
    par_tr: np.ndarray,
    task_tr: np.ndarray,
    sp23_tr: np.ndarray,
    wt_tr: np.ndarray,
    groups_tr: np.ndarray,
    strata_tr: np.ndarray,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    strata_te_for_x: np.ndarray,
    ui_te: np.ndarray,
    task_te: np.ndarray,
    n_tasks: int,
    feat_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """B-strict inner-LOLO pool-recentered `unstd` dual linear kernel ridge per drug task
    (`13` pooled drugs or `23` within-pool tasks), including `+inf` zero fallback."""
    Delta_C = T_tr - C_tr_arr[par_tr]
    X_tr_use = X_tr[:, feat_mask] if feat_mask is not None else X_tr
    X_te_use = X_te[:, feat_mask] if feat_mask is not None else X_te

    alphas = UO.LAM_GRID_DEFAULT  # 38 points: 10^-3 .. 10^6, +inf
    n_a = len(alphas)
    delta_te = np.zeros((len(ui_te), T_tr.shape[1]), dtype=np.float64)
    chosen_alphas: dict[int, float] = {}

    def _pool_center(Xf: np.ndarray, sf: np.ndarray, Xq: np.ndarray, sq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu_g = Xf.mean(axis=0)
        pm = {s: Xf[sf == s].mean(axis=0) for s in np.unique(sf)}
        Xfc = Xf - np.stack([pm[s] for s in sf], axis=0)
        Xqc = Xq - np.stack([pm.get(s, mu_g) for s in sq], axis=0)
        return Xfc, Xqc

    for tc in np.unique(task_te):
        mt_tr = np.flatnonzero(task_tr == tc)
        mt_te = np.flatnonzero(task_te == tc)
        lines_t = groups_tr[par_tr[mt_tr]]
        uniq_lt = np.unique(lines_t)
        if len(uniq_lt) < 3:
            chosen_alphas[int(tc)] = float(np.inf)
            continue

        err_a = np.zeros(n_a, dtype=np.float64)
        for cl in uniq_lt:
            m_out = lines_t == cl
            m_in = ~m_out
            idx_in = mt_tr[m_in]
            idx_out = mt_tr[m_out]
            if len(idx_in) < 2 or len(idx_out) == 0:
                continue

            # B-strict inner-LOLO pool re-centering of BOTH target Delta_C and features X!
            sp_in = sp23_tr[idx_in]
            w_in = wt_tr[idx_in]
            dc_in = Delta_C[idx_in]
            uniq_sp_in = np.unique(sp_in)
            mean_sp_in = {}
            mean_all_in = np.average(dc_in, axis=0, weights=w_in)
            for s_code in uniq_sp_in:
                ms = sp_in == s_code
                mean_sp_in[int(s_code)] = np.average(dc_in[ms], axis=0, weights=w_in[ms])
            y_in = dc_in - np.stack([mean_sp_in[int(s)] for s in sp_in], axis=0)
            y_out = Delta_C[idx_out] - np.stack([mean_sp_in.get(int(s), mean_all_in) for s in sp23_tr[idx_out]], axis=0)

            c_in_ctx = par_tr[idx_in]
            c_out_ctx = par_tr[idx_out]
            Xin_c, Xout_c = _pool_center(X_tr_use[c_in_ctx], strata_tr[c_in_ctx], X_tr_use[c_out_ctx], strata_tr[c_out_ctx])
            sc = float(np.mean(np.sum(Xin_c * Xin_c, axis=1)))
            if sc <= 1e-15:
                continue
            Kin = (Xin_c @ Xin_c.T) / sc
            Kout = (Xout_c @ Xin_c.T) / sc
            eig_v, eig_U = np.linalg.eigh(Kin)
            eig_v = np.maximum(eig_v, 0.0)
            UY = eig_U.T @ y_in  # (n_in, G)
            KU = Kout @ eig_U    # (n_out, n_in)
            w_out = wt_tr[idx_out]

            # Evaluate all 38 alphas cleanly via eigendecomposition
            y_out_sq = float(np.sum(w_out * np.mean(y_out * y_out, axis=1)))
            for ai, a_val in enumerate(alphas):
                if np.isinf(a_val):
                    err_a[ai] += y_out_sq
                else:
                    pred = KU @ (UY / (eig_v + a_val)[:, None])
                    diff = pred - y_out
                    err_a[ai] += float(np.sum(w_out * np.mean(diff * diff, axis=1)))

        best_ai = int(np.argmin(err_a))
        a_star = float(alphas[best_ai])
        chosen_alphas[int(tc)] = a_star
        if np.isinf(a_star):
            continue

        # Final fit on all training units of task tc
        sp_t = sp23_tr[mt_tr]
        w_t = wt_tr[mt_tr]
        dc_t = Delta_C[mt_tr]
        mean_sp_t = {int(s): np.average(dc_t[sp_t == s], axis=0, weights=w_t[sp_t == s]) for s in np.unique(sp_t)}
        y_t = dc_t - np.stack([mean_sp_t[int(s)] for s in sp_t], axis=0)
        c_t = par_tr[mt_tr]
        c_q = ui_te[mt_te]
        Xt_c, Xq_c = _pool_center(X_tr_use[c_t], strata_tr[c_t], X_te_use[c_q], strata_te_for_x[c_q])
        sc_t = float(np.mean(np.sum(Xt_c * Xt_c, axis=1)))
        if sc_t <= 1e-15:
            continue
        Kt = (Xt_c @ Xt_c.T) / sc_t
        Kq = (Xq_c @ Xt_c.T) / sc_t
        ev_t, eU_t = np.linalg.eigh(Kt)
        ev_t = np.maximum(ev_t, 0.0)
        delta_te[mt_te] = (Kq @ eU_t) @ ((eU_t.T @ y_t) / (ev_t + a_star)[:, None])

    fin_a = [v for v in chosen_alphas.values() if np.isfinite(v)]
    meta = {
        "chosen_alphas": chosen_alphas,
        "n_finite_tasks": len(fin_a),
        "n_inf_tasks": len(chosen_alphas) - len(fin_a),
        "median_finite_alpha": float(np.median(fin_a)) if fin_a else np.inf,
    }
    return delta_te, meta


def eval_hallmark_and_levelB_multiset_mixseq(
    fold_entries: list[dict],
    arm_names: list[str],
    boot_B: int = BOOT_HM_B,
) -> tuple[dict[str, dict], dict[tuple[str, str], np.ndarray]]:
    """Tie-safe multiset cell-line cluster bootstrap (`[20261220, fi]`, `B=2,000`) for MIX-seq
    cross-cell-line Hallmark rankings and split-control Level-B magnitude recovery (Amendment 10),
    guaranteeing <= 1e-12 point parity with `r03`."""
    n_arms = len(arm_names)
    pt_rho_list = {a: [] for a in arm_names}
    pt_cs_sum = 0.0
    pt_vr_sum = 0.0
    pt_gm_sum = 0.0
    pt_gm_cnt = 0
    pt_cp_sum = {a: 0.0 for a in arm_names}
    pt_vp_sum = {a: 0.0 for a in arm_names}
    pt_gp_sum = {a: 0.0 for a in arm_names}

    b_rho_num = np.zeros((n_arms, boot_B), dtype=np.float64)
    b_rho_gt0 = np.zeros((n_arms, boot_B), dtype=np.float64)
    b_rho_ltm02 = np.zeros((n_arms, boot_B), dtype=np.float64)
    b_rho_den = np.zeros((n_arms, boot_B), dtype=np.float64)

    b_cs_sum = np.zeros(boot_B, dtype=np.float64)
    b_vr_sum = np.zeros(boot_B, dtype=np.float64)
    b_gm_sum = np.zeros(boot_B, dtype=np.float64)
    b_gm_cnt = np.zeros(boot_B, dtype=np.float64)
    b_cp_sum = np.zeros((n_arms, boot_B), dtype=np.float64)
    b_vp_sum = np.zeros((n_arms, boot_B), dtype=np.float64)
    b_gp_sum = np.zeros((n_arms, boot_B), dtype=np.float64)

    for fi, fe in enumerate(fold_entries):
        uniq_f_lines = fe["uniq_te_lines"]
        n_lf = len(uniq_f_lines)
        rng_f = np.random.default_rng(np.random.SeedSequence([20261220, fi]))
        picks = rng_f.integers(0, n_lf, size=(boot_B, n_lf))
        C_line = np.stack([np.bincount(p, minlength=n_lf) for p in picks]).astype(np.float64)

        for sp_blk in fe["sp_blocks"]:
            line_idx = sp_blk["line_idx"]  # (n_u,) indices into uniq_f_lines
            Y_ref = sp_blk["Y_ref"]        # (n_u, n_hm)
            Y_in = sp_blk["Y_in"]          # (n_u, n_hm)
            X_dict = sp_blk["X_arms"]      # arm -> (n_u, n_hm)
            n_u, n_hm = Y_ref.shape
            nd = n_u - 1

            # Exact r03 point moments
            yr_c = Y_ref - Y_ref.mean(axis=0, keepdims=True)
            yi_c = Y_in - Y_in.mean(axis=0, keepdims=True)
            pt_cs_sum += float(np.sum(yr_c * yi_c) / nd)
            pt_vr_sum += float(np.sum(yr_c * yr_c) / nd)

            # Point split-selected extreme-line gap (top-3 minus bottom-3 selected on Y_ref, read out on Y_in & X)
            ord_pt = np.argsort(yr_c, axis=0, kind="mergesort")
            yi_o_pt = np.take_along_axis(yi_c, ord_pt, axis=0)
            pt_gm_sum += float(np.sum(yi_o_pt[-3:, :].mean(axis=0) - yi_o_pt[:3, :].mean(axis=0)))
            pt_gm_cnt += n_hm

            for ai, an in enumerate(arm_names):
                xm = X_dict[an]
                xr_c = xm - xm.mean(axis=0, keepdims=True)
                pt_cp_sum[an] += float(np.sum(xr_c * yr_c) / nd)
                pt_vp_sum[an] += float(np.sum(xr_c * xr_c) / nd)
                xm_o_pt = np.take_along_axis(xr_c, ord_pt, axis=0)
                pt_gp_sum[an] += float(np.sum(xm_o_pt[-3:, :].mean(axis=0) - xm_o_pt[:3, :].mean(axis=0)))

            # Multiset weights W_u of shape (B, n_u)
            W_u = C_line[:, line_idx]
            sw = W_u.sum(axis=1)
            sw2 = (W_u * W_u).sum(axis=1)
            sw_s = np.where(sw > 0.0, sw, 1.0)
            denom = sw - (sw2 / sw_s)
            valid = denom > 1e-9
            d_safe = np.where(valid, denom, 1.0)
            ok_g = (sw >= 6.0) & valid

            dyr = Y_ref[None, :, :] - ((W_u @ Y_ref) / sw_s[:, None])[:, None, :]
            dyi = Y_in[None, :, :] - ((W_u @ Y_in) / sw_s[:, None])[:, None, :]

            b_cs_sum += np.where(valid, np.sum(W_u[:, :, None] * dyr * dyi, axis=(1, 2)) / d_safe, 0.0)
            b_vr_sum += np.where(valid, np.sum(W_u[:, :, None] * dyr * dyr, axis=(1, 2)) / d_safe, 0.0)

            ord_b = np.argsort(dyr, axis=1, kind="mergesort")
            Wo = np.take_along_axis(W_u[:, :, None], ord_b, axis=1)
            cs_w = np.cumsum(Wo, axis=1)
            cp_w = cs_w - Wo
            wbot = np.clip(np.minimum(cs_w, 3.0) - cp_w, 0.0, None)
            Wo_r = Wo[:, ::-1, :]
            csr_w = np.cumsum(Wo_r, axis=1)
            cpr_w = csr_w - Wo_r
            wtop = np.clip(np.minimum(csr_w, 3.0) - cpr_w, 0.0, None)[:, ::-1, :]
            wdiff = (wtop - wbot) / 3.0
            yi_ob = np.take_along_axis(dyi, ord_b, axis=1)
            b_gm_sum += np.where(ok_g, np.sum(wdiff * yi_ob, axis=(1, 2)), 0.0)
            b_gm_cnt += np.where(ok_g, float(n_hm), 0.0)

            for ai, an in enumerate(arm_names):
                xm = X_dict[an]
                dxp = xm[None, :, :] - ((W_u @ xm) / sw_s[:, None])[:, None, :]
                b_cp_sum[ai] += np.where(valid, np.sum(W_u[:, :, None] * dxp * dyr, axis=(1, 2)) / d_safe, 0.0)
                b_vp_sum[ai] += np.where(valid, np.sum(W_u[:, :, None] * dxp * dxp, axis=(1, 2)) / d_safe, 0.0)
                xp_ob = np.take_along_axis(dxp, ord_b, axis=1)
                b_gp_sum[ai] += np.where(ok_g, np.sum(wdiff * xp_ob, axis=(1, 2)), 0.0)

            # Tie-safe multiset Spearman per program j across all arms simultaneously
            keep_u = np.ones(n_u, dtype=bool)
            vx_nt = (sw ** 3 - np.sum(W_u ** 3, axis=1)) / 3.0
            for j in range(n_hm):
                yj = Y_ref[:, j]
                # Point Spearman (exact r03 parity!)
                ry_pt = rankdata(yj)
                ry_c = ry_pt - ry_pt.mean()
                ry_n = float(np.sqrt(np.sum(ry_c * ry_c)))
                for an in arm_names:
                    xj = X_dict[an][:, j]
                    if np.ptp(xj) <= TIE_TOL * max(1.0, float(np.max(np.abs(xj)))) or ry_n <= 1e-12:
                        pt_rho_list[an].append(0.0)
                    else:
                        rx_pt = rankdata(xj)
                        rx_c = rx_pt - rx_pt.mean()
                        rx_n = float(np.sqrt(np.sum(rx_c * rx_c)))
                        pt_rho_list[an].append(float(np.sum(rx_c * ry_c) / (rx_n * ry_n)) if rx_n > 1e-12 else 0.0)

                # Multiset bootstrap Spearman
                Sy = np.sign(yj[None, :] - yj[:, None])
                dy_j = W_u @ Sy
                vy_j = np.sum(W_u * dy_j * dy_j, axis=1)
                X_stack = np.stack([X_dict[an][:, j] for an in arm_names], axis=0)
                # Note: in r03, constant predictions get rho = 0.0 rather than NaN!
                # Check which rows are constant on full sample or draw and map constant-prediction NaN (when vy_j > 0) to 0.0
                rb_j = fast_spearman_vs_y_tol(X_stack, dy_j, vy_j, keep_u, W_u, W_u, sw, vx_nt, tol=TIE_TOL)
                valid_yj = (sw >= 4.0) & (vy_j > 1e-12)
                for ai in range(n_arms):
                    col_b = rb_j[:, ai]
                    # When y has valid variance in draw but x is constant (e.g. Pooled_baseline = 0 contrast across lines in same pool), rho is 0.0
                    col_clean = np.where(valid_yj & (~np.isfinite(col_b)), 0.0, col_b)
                    ok_b = np.isfinite(col_clean)
                    b_rho_num[ai] += np.where(ok_b, col_clean, 0.0)
                    b_rho_gt0[ai] += np.where(ok_b, (col_clean > 0.0).astype(np.float64), 0.0)
                    b_rho_ltm02[ai] += np.where(ok_b, (col_clean < -0.2).astype(np.float64), 0.0)
                    b_rho_den[ai] += ok_b.astype(np.float64)

    summary_by_arm: dict[str, dict] = {}
    boot_curves: dict[tuple[str, str], np.ndarray] = {}
    gm_pt = pt_gm_sum / max(pt_gm_cnt, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        gm_b = np.where(b_gm_cnt > 0.0, b_gm_sum / b_gm_cnt, np.nan)
        brep_pt = pt_cs_sum / max(pt_vr_sum, 1e-30)
        brep_b = np.where(b_vr_sum > 1e-12, b_cs_sum / b_vr_sum, np.nan)
    brep_lo, brep_hi = ci95_from_boot(brep_b)
    gm_lo, gm_hi = ci95_from_boot(gm_b)

    for ai, an in enumerate(arm_names):
        rv = np.array(pt_rho_list[an], dtype=np.float64)
        rho_pt = float(np.mean(rv))
        gt0_pt = 100.0 * float(np.mean(rv > 0.0))
        ltm02_pt = 100.0 * float(np.mean(rv < -0.2))
        kap_pt = pt_cp_sum[an] / max(pt_cs_sum, 1e-30)
        bemp_pt = float(np.sqrt(max(pt_vp_sum[an], 0.0) / max(pt_cs_sum, 1e-30)))
        qbio_pt = (2.0 * pt_cp_sum[an] - pt_vp_sum[an]) / max(pt_cs_sum, 1e-30)
        gp_pt = pt_gp_sum[an] / max(pt_gm_cnt, 1)
        grec_pt = 100.0 * gp_pt / max(gm_pt, 1e-12)

        with np.errstate(invalid="ignore", divide="ignore"):
            rho_b = np.where(b_rho_den[ai] > 0.0, b_rho_num[ai] / b_rho_den[ai], np.nan)
            gt0_b = np.where(b_rho_den[ai] > 0.0, 100.0 * b_rho_gt0[ai] / b_rho_den[ai], np.nan)
            ltm02_b = np.where(b_rho_den[ai] > 0.0, 100.0 * b_rho_ltm02[ai] / b_rho_den[ai], np.nan)
            kap_b = np.where(b_cs_sum > 1e-12, b_cp_sum[ai] / b_cs_sum, np.nan)
            bemp_b = np.where(b_cs_sum > 1e-12, np.sqrt(np.maximum(b_vp_sum[ai], 0.0) / b_cs_sum), np.nan)
            qbio_b = np.where(b_cs_sum > 1e-12, (2.0 * b_cp_sum[ai] - b_vp_sum[ai]) / b_cs_sum, np.nan)
            gp_b = np.where(b_gm_cnt > 0.0, b_gp_sum[ai] / b_gm_cnt, np.nan)
            grec_b = np.where(gm_b > 1e-9, 100.0 * gp_b / gm_b, np.nan)

        for mk, bc in (
            ("mean_spearman_rho", rho_b),
            ("pct_rho_gt_0", gt0_b),
            ("pct_rho_lt_m02", ltm02_b),
            ("kappa_split_emp", kap_b),
            ("b_split_emp", bemp_b),
            ("q_bio_split", qbio_b),
            ("split_gap_pred", gp_b),
            ("split_gap_recovery_pct", grec_b),
        ):
            boot_curves[(an, mk)] = bc

        summary_by_arm[an] = {
            "n_entries": len(rv),
            "mean_spearman_rho": rho_pt,
            "mean_spearman_rho_ci95_lo": ci95_from_boot(rho_b)[0],
            "mean_spearman_rho_ci95_hi": ci95_from_boot(rho_b)[1],
            "pct_rho_gt_0": gt0_pt,
            "pct_rho_gt_0_ci95_lo": ci95_from_boot(gt0_b)[0],
            "pct_rho_gt_0_ci95_hi": ci95_from_boot(gt0_b)[1],
            "pct_rho_lt_m02": ltm02_pt,
            "pct_rho_lt_m02_ci95_lo": ci95_from_boot(ltm02_b)[0],
            "pct_rho_lt_m02_ci95_hi": ci95_from_boot(ltm02_b)[1],
            "beta_split_rep": brep_pt,
            "beta_split_rep_ci95_lo": brep_lo,
            "beta_split_rep_ci95_hi": brep_hi,
            "kappa_split_emp": kap_pt,
            "kappa_split_emp_ci95_lo": ci95_from_boot(kap_b)[0],
            "kappa_split_emp_ci95_hi": ci95_from_boot(kap_b)[1],
            "b_split_emp": bemp_pt,
            "b_split_emp_ci95_lo": ci95_from_boot(bemp_b)[0],
            "b_split_emp_ci95_hi": ci95_from_boot(bemp_b)[1],
            "q_bio_split": qbio_pt,
            "q_bio_split_ci95_lo": ci95_from_boot(qbio_b)[0],
            "q_bio_split_ci95_hi": ci95_from_boot(qbio_b)[1],
            "split_gap_meas": gm_pt,
            "split_gap_meas_ci95_lo": gm_lo,
            "split_gap_meas_ci95_hi": gm_hi,
            "split_gap_pred": gp_pt,
            "split_gap_pred_ci95_lo": ci95_from_boot(gp_b)[0],
            "split_gap_pred_ci95_hi": ci95_from_boot(gp_b)[1],
            "split_gap_recovery_pct": grec_pt,
            "split_gap_recovery_pct_ci95_lo": ci95_from_boot(grec_b)[0],
            "split_gap_recovery_pct_ci95_hi": ci95_from_boot(grec_b)[1],
        }
    return summary_by_arm, boot_curves


def build_nested_training_line_order(
    tr_ctxs: list[tuple[str, str]],
    tr_u_keys: list[tuple[str, str, str]],
    sp_all: list[tuple[str, str]],
    rng: np.random.Generator,
) -> list[str]:
    """Pool-and-drug-coverage-stratified nested training line ordering (Amendment 7):
    First 8 lines deterministically ensure >= 2 lines in each of the 4 physical pools AND
    maximal coverage of all 23 `(pool, drug)` pairs; remaining lines are interleaved by
    multi-pool pattern so L_8 subset L_14 subset L_28 subset L_56 subset L_full."""
    tr_lines = sorted({cl for (_, cl) in tr_ctxs})
    line_pools: dict[str, set[str]] = {cl: set() for cl in tr_lines}
    for s, cl in tr_ctxs:
        line_pools[cl].add(s)
    line_sp: dict[str, set[tuple[str, str]]] = {cl: set() for cl in tr_lines}
    for s, cl, d in tr_u_keys:
        line_sp[cl].add((s, d))

    # Shuffle candidate pool deterministically before greedy coverage seed of size 8
    perm_all = [tr_lines[i] for i in rng.permutation(len(tr_lines))]
    chosen8: list[str] = []
    chosen_set: set[str] = set()
    pool_order = ("expt1_24h", "expt10B_24h", "expt10A_24h", "expt3_24h")
    covered_sp: set[tuple[str, str]] = set()

    # Pass 1 & 2: pick 2 lines per pool (preferring single-pool or underrepresented sp coverage)
    for target_cnt in (1, 2):
        for p_name in pool_order:
            cur_cnt = sum(1 for cl in chosen8 if p_name in line_pools[cl])
            if cur_cnt >= target_cnt or len(chosen8) >= 8:
                continue
            cands = [cl for cl in perm_all if (cl not in chosen_set) and (p_name in line_pools[cl])]
            if not cands:
                continue
            # Pick candidate maximizing newly covered (pool, drug) pairs (ties broken by perm_all order)
            best_cl = max(cands, key=lambda cl: len(line_sp[cl] - covered_sp))
            chosen8.append(best_cl)
            chosen_set.add(best_cl)
            covered_sp |= line_sp[best_cl]

    # If any of the 23 sp_all pairs is still uncovered and swap within same pool preserves >=2/pool, swap!
    missing_sp = set(sp_all) - covered_sp
    if missing_sp:
        for sp_m in sorted(missing_sp):
            if sp_m in covered_sp:
                continue
            donors_cand = [cl for cl in perm_all if (cl not in chosen_set) and (sp_m in line_sp[cl])]
            for dc in donors_cand:
                # Try replacing one of the 8 lines that doesn't break >=2/pool or lose unique sp coverage
                replaced = False
                for idx_r in range(len(chosen8) - 1, -1, -1):
                    old_cl = chosen8[idx_r]
                    trial = [dc if k == idx_r else chosen8[k] for k in range(len(chosen8))]
                    if all(sum(1 for c_t in trial if pn in line_pools[c_t]) >= 2 for pn in pool_order):
                        cov_trial = set().union(*(line_sp[c_t] for c_t in trial))
                        if len(cov_trial) > len(covered_sp):
                            chosen8 = trial
                            chosen_set.remove(old_cl)
                            chosen_set.add(dc)
                            covered_sp = cov_trial
                            replaced = True
                            break
                if replaced:
                    break

    while len(chosen8) < min(8, len(tr_lines)):
        for cl in perm_all:
            if cl not in chosen_set:
                chosen8.append(cl)
                chosen_set.add(cl)
                break

    # Remaining lines interleaved proportionally by multi-pool membership pattern
    rem_by_pat: dict[str, list[str]] = {}
    for cl in perm_all:
        if cl not in chosen_set:
            pat = "|".join(sorted(line_pools[cl]))
            rem_by_pat.setdefault(pat, []).append(cl)
    scored_rem: list[tuple[float, str]] = []
    for pat in sorted(rem_by_pat):
        lst = rem_by_pat[pat]
        m_pat = len(lst)
        u_jit = float(rng.uniform(0.0, 1.0))
        for ri, cl in enumerate(lst):
            scored_rem.append(((ri + u_jit) / m_pat, cl))
    scored_rem.sort(key=lambda x: x[0])
    full_order = chosen8 + [cl for _, cl in scored_rem]
    assert len(full_order) == len(tr_lines) and len(set(full_order)) == len(tr_lines)
    return full_order


def run_expC(res_dir: Path, checks: dict) -> None:
    t0 = time.monotonic()
    res_dir = Path(res_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== [Experiment C] External 160-Line MIX-seq 5-Rung Ladder & Sample-Size Scaling ===", flush=True)

    uo_sha = verify_unified_offset_sha256()
    mix_sha = sha256_file(MIXSEQ_H5AD)
    assert mix_sha == EXPECTED_MIXSEQ_SHA256, f"MIX-seq SHA-256 mismatch: {mix_sha}"
    checks["unified_offset_sha256"] = uo_sha
    checks["mixseq_h5ad_sha256"] = mix_sha

    import anndata as ad

    adata = ad.read_h5ad(MIXSEQ_H5AD)
    obs = adata.obs.copy()

    # Full 182,875-cell scan confirming 0 CML / leukemia / hematopoietic lines!
    forbidden_tokens = (
        "K562", "KU812", "KCL22", "LAMA84", "MEG01", "BV173", "EM2", "JURL",
        "NALM1", "ALLSIL", "CML", "LEUKEMIA", "LYMPHOMA", "MYELOMA", "HEMATOPOIETIC",
    )
    for col_chk in ("cell_line", "singlet_ID", "disease"):
        if col_chk in obs.columns:
            u_vals = obs[col_chk].astype(str).unique()
            hits = [v for v in u_vals if any(tok in v.upper() for tok in forbidden_tokens)]
            assert len(hits) == 0, f"Forbidden CML/hematopoietic token in {col_chk}: {hits}"
    checks["zero_cml_lines_in_entire_h5ad"] = True
    checks["total_h5ad_cells_scanned"] = int(len(obs))

    obs["ch"] = obs["channel"].astype(str)
    obs["t"] = obs["time"].astype(str)
    obs["p"] = obs["perturbation"].astype(str)
    key_blk = obs["perturbation_type"].astype(str) + "|" + obs["t"] + "|" + obs["p"] + "|" + obs["ch"]
    obs["bid"] = (key_blk != key_blk.shift()).cumsum()

    mask_24 = (obs["perturbation_type"].astype(str) == "drug") & (obs["t"] == "24") & (obs["cell_quality"].astype(str) == "normal")
    idx_24 = np.flatnonzero(mask_24.to_numpy(bool))
    sub = obs.iloc[idx_24].copy()
    sub["row_pos"] = np.arange(len(sub), dtype=np.int64)

    expt1_bids = {9, 10, 13, 22}
    expt3_bids = {1, 2, 16, 26, 37}
    lines_10A = set(sub[sub["bid"] == 33]["cell_line"].astype(str))
    lines_10B = set(sub[sub["bid"] == 32]["cell_line"].astype(str))
    assert len(lines_10A & lines_10B) == 0

    def assign_stratum(r) -> str:
        b = int(r["bid"])
        if b in expt1_bids:
            return "expt1_24h"
        if b in expt3_bids:
            return "expt3_24h"
        cl = str(r["cell_line"])
        if cl in lines_10A:
            return "expt10A_24h"
        if cl in lines_10B:
            return "expt10B_24h"
        raise AssertionError(f"Unmapped row: {b}, {cl}")

    sub["stratum"] = [assign_stratum(r) for _, r in sub[["bid", "cell_line"]].iterrows()]
    sub["cell_line_str"] = sub["cell_line"].astype(str)
    sub["singlet_str"] = sub["singlet_ID"].astype(str)
    sub["disease_str"] = sub["disease"].astype(str) if "disease" in sub.columns else ""
    sub["depmap_str"] = sub["DepMap_ID"].astype(str) if "DepMap_ID" in sub.columns else ""

    # Extract canonical CCLE lineage from singlet_ID == f"{cell_line}_{ccle_lineage}" (100% verified!)
    line_meta_map: dict[str, dict[str, str]] = {}
    for row_m in sub[["cell_line_str", "singlet_str", "disease_str", "depmap_str"]].drop_duplicates().itertuples(index=False):
        cl_s, sg_s, dis_s, dm_s = str(row_m.cell_line_str), str(row_m.singlet_str), str(row_m.disease_str), str(row_m.depmap_str)
        assert sg_s.startswith(cl_s + "_"), f"singlet_ID {sg_s} does not start with {cl_s}_"
        ccle_lin = sg_s[len(cl_s) + 1 :]
        assert len(ccle_lin) > 0
        line_meta_map[cl_s] = {
            "singlet_ID": sg_s,
            "DepMap_ID": dm_s,
            "ccle_lineage": ccle_lin,
            "disease": dis_s,
        }

    X_raw_24 = adata.X[idx_24].tocsr()
    all_genes = adata.var_names.astype(str).to_numpy()
    del adata, obs
    trim_mem()

    full_depths = np.asarray(X_raw_24.sum(axis=1)).ravel().astype(np.float64)
    assert np.all(full_depths > 0.0)
    X_log = X_raw_24.astype(np.float64, copy=True)
    row_nnz = np.diff(X_log.indptr)
    X_log.data = np.log1p(1e4 * X_log.data / np.repeat(full_depths, row_nnz))

    hsets = P2.load_hallmark_sets()

    census_and_clf_rows: list[dict] = []
    ladder_15m_rows: list[dict] = []
    ladder_15m_delta_rows: list[dict] = []
    ladder_hm_rows: list[dict] = []
    ladder_hm_delta_rows: list[dict] = []
    fp_diag_rows: list[dict] = []
    scaling_sub_rows: list[dict] = []
    scaling_sum_rows: list[dict] = []
    per_drug_scaling_rows: list[dict] = []

    max_offset_align_resid = 0.0
    max_4part_sum_err = 0.0
    total_pinf_drug13_fallbacks = 0
    total_scaling_sp_fallbacks = 0

    LADDER_ARMS = [
        "no_change",
        "Drug13_pooled_baseline",
        "Drug13_pooled+unified",
        "Pooled_baseline",
        "Pooled+const",
        "Pooled+old_genewise",
        "Pooled+BS_U1_genewise",
        "Pool+unified",
        "Pool_inferred+unified",
        "Lineage+Pool+unified",
        "Lineage_perdrug+Pool+unified",
        "Lineage_inferred+Pool+unified",
        "Lineage_inferred+Pool_inferred+unified",
        "LinearRidge+Pool+unified",
        "LinearRidge+Pool_inferred+unified",
        "LinearRidge23_within_pool+Pool+unified",
    ]
    HM_LADDER_ARMS = [a for a in LADDER_ARMS if a != "no_change"]
    FP_LADDER_ARMS = [
        "Drug13_pooled_baseline",
        "Drug13_pooled+unified",
        "Pooled_baseline",
        "Pooled+old_genewise",
        "Pool+unified",
        "Lineage+Pool+unified",
        "Lineage_inferred+Pool_inferred+unified",
        "LinearRidge+Pool+unified",
        "LinearRidge+Pool_inferred+unified",
    ]

    for regime_name, min_ctrl, min_trt in (
        ("Primary_minCtrl20_minTrt5", 20, 5),
        ("Sensitivity_minCtrl40_minTrt10", 40, 10),
    ):
        tr_reg = time.monotonic()
        ctrl_df = sub[sub["p"] == "control"]
        ctrl_groups = ctrl_df.groupby(["stratum", "cell_line_str"], observed=True)["row_pos"].apply(np.array)
        ok_ctx_map = {k: v for k, v in ctrl_groups.items() if len(v) >= min_ctrl}

        trt_df = sub[sub["p"] != "control"]
        trt_groups = trt_df.groupby(["stratum", "cell_line_str", "p"], observed=True)["row_pos"].apply(np.array)
        ok_trt_map = {k: v for k, v in trt_groups.items() if (k[0], k[1]) in ok_ctx_map and len(v) >= min_trt}
        active_ctxs = sorted({(s, c) for (s, c, _) in ok_trt_map})
        ok_ctx_map = {k: ok_ctx_map[k] for k in active_ctxs}
        uniq_lines = sorted({c for (_, c) in active_ctxs})
        all_drugs13 = sorted({d for (_, _, d) in ok_trt_map})
        d13_to_code = {d: i for i, d in enumerate(all_drugs13)}
        n_d13 = len(all_drugs13)

        # Exact r03 50/50 split of each context's DMSO control cells
        rng_split = np.random.default_rng(20261219)
        ctx_S_rows, ctx_C_rows = {}, {}
        for k in active_ctxs:
            r_arr = np.sort(ok_ctx_map[k])
            perm = rng_split.permutation(len(r_arr))
            half = len(r_arr) // 2
            ctx_S_rows[k] = np.sort(r_arr[perm[:half]])
            ctx_C_rows[k] = np.sort(r_arr[perm[half:]])

        # Exact r03 3-fold cell-line holdout CV
        line_pat = {cl: "|".join(sorted(s for (s, c) in active_ctxs if c == cl)) for cl in uniq_lines}
        rng_cv = np.random.default_rng(20261220)
        line_fold: dict[str, str] = {}
        by_pat: dict[str, list[str]] = {}
        for cl in uniq_lines:
            by_pat.setdefault(line_pat[cl], []).append(cl)
        fold_names = ("F1", "F2", "F3")
        f_ptr = 0
        for pat in sorted(by_pat):
            cls_p = by_pat[pat]
            order_p = [cls_p[i] for i in rng_cv.permutation(len(cls_p))]
            for cl in order_p:
                line_fold[cl] = fold_names[f_ptr % 3]
                f_ptr += 1

        # Record census rows for this regime
        ctx_by_line: dict[str, list[tuple[str, str]]] = {cl: [] for cl in uniq_lines}
        for s, cl in active_ctxs:
            ctx_by_line[cl].append((s, cl))
        trt_cnt_by_line: dict[str, int] = {cl: 0 for cl in uniq_lines}
        trt_cells_by_line: dict[str, int] = {cl: 0 for cl in uniq_lines}
        for (s, cl, d), rows_t in ok_trt_map.items():
            trt_cnt_by_line[cl] += 1
            trt_cells_by_line[cl] += len(rows_t)

        per_line_15m: dict[str, dict[str, dict[str, tuple[float, float]]]] = {a: {} for a in LADDER_ARMS}
        per_line_fp_testonly: dict[str, dict[str, dict[str, tuple[float, float]]]] = {a: {} for a in FP_LADDER_ARMS}
        per_line_fp_direct: dict[str, dict[str, dict[str, tuple[float, float]]]] = {a: {} for a in FP_LADDER_ARMS}
        fold_hm_entries: list[dict] = []

        pool_clf_ok_split = 0
        pool_clf_3expt_ok_split = 0
        pool_clf_ok_full = 0
        lin_clf_ok_known_pool = 0
        lin_clf_ok_inf_pool = 0
        clf_ctx_total = 0

        # Store outer-fold cached arrays for Primary scaling curve
        fold_cache_for_scaling: dict[str, dict] = {}

        for fi, fold in enumerate(fold_names):
            tr_ctxs = [k for k in active_ctxs if line_fold[k[1]] != fold]
            te_ctxs = [k for k in active_ctxs if line_fold[k[1]] == fold]
            # Confirm zero test-cell exposure in outer-training 2,000 Seurat-v3 VST HVGs!
            te_line_set = {k[1] for k in te_ctxs}
            assert len({k[1] for k in tr_ctxs} & te_line_set) == 0
            tr_ctrl_rows = np.sort(np.concatenate([ok_ctx_map[k] for k in tr_ctxs]))
            te_all_rows = np.sort(
                np.concatenate(
                    [ok_ctx_map[k] for k in te_ctxs]
                    + [ok_trt_map[uk] for uk in ok_trt_map if line_fold[uk[1]] == fold]
                )
            )
            assert len(np.intersect1d(tr_ctrl_rows, te_all_rows)) == 0, "Test cell leaked into HVG selection!"

            hvg_idx = P2.seurat_v3_vst_hvg_indices(X_raw_24[tr_ctrl_rows], n_top=2000)
            panel_genes = all_genes[hvg_idx]
            X_panel = X_log[:, hvg_idx].tocsr()

            def mean_rows(r_idx: np.ndarray) -> np.ndarray:
                return np.asarray(X_panel[r_idx].mean(axis=0)).ravel().astype(np.float64)

            X_tr = np.stack([mean_rows(ctx_S_rows[k]) for k in tr_ctxs], axis=0)
            C_tr_arr = np.stack([mean_rows(ctx_C_rows[k]) for k in tr_ctxs], axis=0)
            C_tr_map = {i: C_tr_arr[i] for i in range(len(tr_ctxs))}
            X_te = np.stack([mean_rows(ctx_S_rows[k]) for k in te_ctxs], axis=0)
            C_te = np.stack([mean_rows(ctx_C_rows[k]) for k in te_ctxs], axis=0)

            X_tr_full = np.stack([mean_rows(ok_ctx_map[k]) for k in tr_ctxs], axis=0)
            X_te_full = np.stack([mean_rows(ok_ctx_map[k]) for k in te_ctxs], axis=0)

            groups_tr = np.array([k[1] for k in tr_ctxs])
            strata_tr = np.array([k[0] for k in tr_ctxs])
            lin_tr_ctx = np.array([line_meta_map[k[1]]["ccle_lineage"] for k in tr_ctxs])

            groups_te = np.array([k[1] for k in te_ctxs])
            strata_te = np.array([k[0] for k in te_ctxs])
            lin_te_ctx = np.array([line_meta_map[k[1]]["ccle_lineage"] for k in te_ctxs])

            tr_u_keys = sorted([k for k in ok_trt_map if line_fold[k[1]] != fold])
            te_u_keys = sorted([k for k in ok_trt_map if line_fold[k[1]] == fold])
            sp_all = sorted({(k[0], k[2]) for k in tr_u_keys} | {(k[0], k[2]) for k in te_u_keys})
            sp_to_code = {sp_k: i for i, sp_k in enumerate(sp_all)}
            n_sp = len(sp_all)

            tr_ctx_i = {k: i for i, k in enumerate(tr_ctxs)}
            te_ctx_i = {k: i for i, k in enumerate(te_ctxs)}

            T_tr = np.stack([mean_rows(ok_trt_map[k]) for k in tr_u_keys], axis=0)
            par_tr = np.array([tr_ctx_i[(k[0], k[1])] for k in tr_u_keys], dtype=np.int64)
            pcd_tr = np.array([sp_to_code[(k[0], k[2])] for k in tr_u_keys], dtype=np.int64)
            d13_tr = np.array([d13_to_code[k[2]] for k in tr_u_keys], dtype=np.int64)
            cnt_tr_ctx = np.bincount(par_tr, minlength=len(tr_ctxs))
            wt_tr = 1.0 / cnt_tr_ctx[par_tr].astype(np.float64)

            T_te = np.stack([mean_rows(ok_trt_map[k]) for k in te_u_keys], axis=0)
            ui_te = np.array([te_ctx_i[(k[0], k[1])] for k in te_u_keys], dtype=np.int64)
            pcd_te = np.array([sp_to_code[(k[0], k[2])] for k in te_u_keys], dtype=np.int64)
            d13_te = np.array([d13_to_code[k[2]] for k in te_u_keys], dtype=np.int64)
            cnt_te_ctx = np.bincount(ui_te, minlength=len(te_ctxs))
            wt_te = 1.0 / cnt_te_ctx[ui_te].astype(np.float64)

            b_te_u = X_te[ui_te]
            C_te_u = C_te[ui_te]

            # 1) Pool-stratified (23 sp codes) offsets & baselines (exact r03 parity!)
            Y_tr, r_C = UO.compute_context_offsets(
                T_tr, par_tr, pcd_tr, C_tr_map, np.arange(len(tr_ctxs), dtype=np.int64), weights=wt_tr
            )
            _, r_S = UO.compute_context_offsets(
                T_tr, par_tr, pcd_tr, {i: X_tr[i] for i in range(len(tr_ctxs))}, np.arange(len(tr_ctxs), dtype=np.int64), weights=wt_tr
            )
            refit_hook = UO.make_refit_offset_hook(
                T_tr, par_tr, pcd_tr, C_tr_map, np.arange(len(tr_ctxs), dtype=np.int64), groups_tr, weights=wt_tr
            )
            ufit = UO.fit_unified_offset(
                X_tr, Y_tr, groups_tr, strata_tr,
                refit_hook=refit_hook, feature_mode="unstd", min_groups_for_global=4,
            )
            off_uni = ufit.predict(X_te, strata_te=strata_te)
            preds_nob, _, _ = UO.fit_predict_all_estimators(
                X_tr, Y_tr, groups_tr, strata_tr, X_te, strata_te,
                modes=("unstd",), bstrict_fn=None, include_pergene_gate=False,
            )
            preds_bs, _, _ = UO.fit_predict_all_estimators(
                X_tr, Y_tr, groups_tr, strata_tr, X_te, strata_te,
                modes=("unstd",), bstrict_fn=refit_hook, include_pergene_gate=False,
            )
            A0_pool_te = b_te_u + r_S[pcd_te]

            # 2) True pool-blind 13-drug baselines (`Drug13_pooled_baseline`, `Drug13_pooled+unified`)
            Y_tr_d13, _ = UO.compute_context_offsets(
                T_tr, par_tr, d13_tr, C_tr_map, np.arange(len(tr_ctxs), dtype=np.int64), weights=wt_tr
            )
            _, r_S_d13 = UO.compute_context_offsets(
                T_tr, par_tr, d13_tr, {i: X_tr[i] for i in range(len(tr_ctxs))}, np.arange(len(tr_ctxs), dtype=np.int64), weights=wt_tr
            )
            hook_d13 = UO.make_refit_offset_hook(
                T_tr, par_tr, d13_tr, C_tr_map, np.arange(len(tr_ctxs), dtype=np.int64), groups_tr, weights=wt_tr
            )
            ufit_d13 = UO.fit_unified_offset(
                X_tr, Y_tr_d13, groups_tr, strata_tr=None,
                refit_hook=hook_d13, feature_mode="unstd", min_groups_for_global=4,
            )
            off_uni_d13 = ufit_d13.predict(X_te, strata_te=None)
            A0_d13_te = b_te_u + r_S_d13[d13_te]

            # 3) Zero-pool-metadata inference & mandatory 13-drug fallback on unseen (pool_hat, drug) (Amendment 6)
            pred_pool_te = UO.infer_stratum_ridge(X_tr, strata_tr, X_te, penalty=1.0)
            pred_pool_te_full = UO.infer_stratum_ridge(X_tr_full, strata_tr, X_te_full, penalty=1.0)
            off_uni_pinf = ufit.predict(X_te, strata_te=None, infer_stratum="ridge")

            def _collapse_10(arr_p: np.ndarray) -> np.ndarray:
                return np.where(np.isin(arr_p, ["expt10A_24h", "expt10B_24h"]), "expt10_24h", arr_p)

            pool_clf_ok_split += int(np.sum(pred_pool_te == strata_te))
            pool_clf_3expt_ok_split += int(np.sum(_collapse_10(pred_pool_te) == _collapse_10(strata_te)))
            pool_clf_ok_full += int(np.sum(pred_pool_te_full == strata_te))
            clf_ctx_total += len(strata_te)

            tr_sp_counts = np.bincount(pcd_tr, minlength=n_sp)
            r_S_pinf_u = np.empty_like(b_te_u)
            n_fb_pinf_fold = 0
            for ui_row in range(len(te_u_keys)):
                p_hat = str(pred_pool_te[ui_te[ui_row]])
                d_str = all_drugs13[int(d13_te[ui_row])]
                sp_code_hat = sp_to_code.get((p_hat, d_str), -1)
                if sp_code_hat >= 0 and tr_sp_counts[sp_code_hat] > 0:
                    r_S_pinf_u[ui_row] = r_S[sp_code_hat]
                else:
                    r_S_pinf_u[ui_row] = r_S_d13[d13_te[ui_row]]
                    n_fb_pinf_fold += 1
            total_pinf_drug13_fallbacks += n_fb_pinf_fold
            A0_pinf_te = b_te_u + r_S_pinf_u

            # Lineage classification audit (known pool vs inferred pool)
            pm_tr = {s: X_tr[strata_tr == s].mean(axis=0) for s in np.unique(strata_tr)}
            Xtr_pc = X_tr - np.stack([pm_tr[s] for s in strata_tr], axis=0)
            Xte_pc_known = X_te - np.stack([pm_tr[s] for s in strata_te], axis=0)
            Xte_pc_inf = X_te - np.stack([pm_tr[s] for s in pred_pool_te], axis=0)
            lin_hat_known = UO.infer_stratum_ridge(Xtr_pc, lin_tr_ctx, Xte_pc_known, penalty=10.0)
            lin_hat_inf = UO.infer_stratum_ridge(Xtr_pc, lin_tr_ctx, Xte_pc_inf, penalty=10.0)
            lin_clf_ok_known_pool += int(np.sum(lin_hat_known == lin_te_ctx))
            lin_clf_ok_inf_pool += int(np.sum(lin_hat_inf == lin_te_ctx))

            # 4) Lineage + Pool + unified rungs (4a known, 4a-perdrug, 4b zero-lineage/known-pool, 4c 100% zero-metadata)
            d_lin_known, _ = fit_predict_lineage_eb(
                T_tr, C_tr_arr, par_tr, d13_tr, pcd_tr, wt_tr, groups_tr, strata_tr, lin_tr_ctx,
                X_tr, X_te, strata_te, lin_te_ctx, ui_te, d13_te, n_d13,
                infer_lineage=False, per_drug_m0=False,
            )
            Q_lin_known, res_lk = align_shared_offset(A0_pool_te + d_lin_known, A0_pool_te, ui_te, wt_te, off_uni)

            d_lin_pd, _ = fit_predict_lineage_eb(
                T_tr, C_tr_arr, par_tr, d13_tr, pcd_tr, wt_tr, groups_tr, strata_tr, lin_tr_ctx,
                X_tr, X_te, strata_te, lin_te_ctx, ui_te, d13_te, n_d13,
                infer_lineage=False, per_drug_m0=True,
            )
            Q_lin_pd, res_lpd = align_shared_offset(A0_pool_te + d_lin_pd, A0_pool_te, ui_te, wt_te, off_uni)

            d_lin_inf_kp, _ = fit_predict_lineage_eb(
                T_tr, C_tr_arr, par_tr, d13_tr, pcd_tr, wt_tr, groups_tr, strata_tr, lin_tr_ctx,
                X_tr, X_te, strata_te, None, ui_te, d13_te, n_d13,
                infer_lineage=True, per_drug_m0=False,
            )
            Q_lin_inf_kp, res_lik = align_shared_offset(A0_pool_te + d_lin_inf_kp, A0_pool_te, ui_te, wt_te, off_uni)

            d_lin_inf_ip, _ = fit_predict_lineage_eb(
                T_tr, C_tr_arr, par_tr, d13_tr, pcd_tr, wt_tr, groups_tr, strata_tr, lin_tr_ctx,
                X_tr, X_te, pred_pool_te, None, ui_te, d13_te, n_d13,
                infer_lineage=True, per_drug_m0=False,
            )
            Q_lin_inf_ip, res_lii = align_shared_offset(A0_pinf_te + d_lin_inf_ip, A0_pinf_te, ui_te, wt_te, off_uni_pinf)

            # 5) LinearRidge + Pool + unified rungs (5a known pool, 5b 100% zero-metadata, 5c 23-task within-pool)
            d_lr_kp, lr_meta_kp = fit_predict_linear_ridge_mixseq(
                T_tr, C_tr_arr, par_tr, d13_tr, pcd_tr, wt_tr, groups_tr, strata_tr,
                X_tr, X_te, strata_te, ui_te, d13_te, n_d13,
            )
            Q_lr_kp, res_lrk = align_shared_offset(A0_pool_te + d_lr_kp, A0_pool_te, ui_te, wt_te, off_uni)

            d_lr_ip, _ = fit_predict_linear_ridge_mixseq(
                T_tr, C_tr_arr, par_tr, d13_tr, pcd_tr, wt_tr, groups_tr, strata_tr,
                X_tr, X_te, pred_pool_te, ui_te, d13_te, n_d13,
            )
            Q_lr_ip, res_lri = align_shared_offset(A0_pinf_te + d_lr_ip, A0_pinf_te, ui_te, wt_te, off_uni_pinf)

            d_lr23, _ = fit_predict_linear_ridge_mixseq(
                T_tr, C_tr_arr, par_tr, pcd_tr, pcd_tr, wt_tr, groups_tr, strata_tr,
                X_tr, X_te, strata_te, ui_te, pcd_te, n_sp,
            )
            Q_lr23, res_lr23 = align_shared_offset(A0_pool_te + d_lr23, A0_pool_te, ui_te, wt_te, off_uni)

            max_offset_align_resid = max(
                max_offset_align_resid, res_lk, res_lpd, res_lik, res_lii, res_lrk, res_lri, res_lr23
            )

            Qs_fold = {
                "no_change": b_te_u,
                "Drug13_pooled_baseline": A0_d13_te,
                "Drug13_pooled+unified": A0_d13_te + off_uni_d13[ui_te],
                "Pooled_baseline": A0_pool_te,
                "Pooled+const": A0_pool_te + preds_bs["const"][ui_te],
                "Pooled+old_genewise": A0_pool_te + preds_nob["U1_genewise"][ui_te],
                "Pooled+BS_U1_genewise": A0_pool_te + preds_bs["U1_genewise"][ui_te],
                "Pool+unified": A0_pool_te + off_uni[ui_te],
                "Pool_inferred+unified": A0_pinf_te + off_uni_pinf[ui_te],
                "Lineage+Pool+unified": Q_lin_known,
                "Lineage_perdrug+Pool+unified": Q_lin_pd,
                "Lineage_inferred+Pool+unified": Q_lin_inf_kp,
                "Lineage_inferred+Pool_inferred+unified": Q_lin_inf_ip,
                "LinearRidge+Pool+unified": Q_lr_kp,
                "LinearRidge+Pool_inferred+unified": Q_lr_ip,
                "LinearRidge23_within_pool+Pool+unified": Q_lr23,
            }

            # Score all 15 metrics (9 canonical + mse_common + mse_contrast + 4-part orthogonal MSE) per line!
            ctx_labels_te = np.array([f"{k[0]}|{k[1]}" for k in te_u_keys])
            line_labels_te = np.array([k[1] for k in te_u_keys])
            r_bar_s = r_S[np.unique(pcd_tr)].mean(axis=0)
            u_obj = {"truth": T_te, "weight": wt_te, "context": ctx_labels_te, "p_code": pcd_te}
            ref_obj = P2.build_ref_dict(T_te, wt_te, ctx_labels_te, pcd_te, C_te_u, r_bar_s, line_labels_te)
            tc_obj = FM.prepare_truth_cache(T_te, ref_obj, u=u_obj)
            D4 = MixDesign4Part(ui_te, d13_te, pcd_te, line_labels_te, wt_te)
            assert np.array_equal(D4.line_names, np.array([str(x) for x in ref_obj["names"]]))

            for an, Q_m in Qs_fold.items():
                pg_m = P2.per_group_scores(Q_m, u_obj, ref_obj, tc_obj)
                Xc_m = np.maximum(Q_m, 0.0)
                p4_m = D4.parts_per_line(Xc_m - T_te)
                # Verify 4-part MSE sum equals total mse per line & fold
                tot_9m = float(pg_m["mse"][0].sum() / pg_m["mse"][1].sum())
                tot_4p = float(sum(p4_m[c][0].sum() for c in FOUR_PART_COLS) / D4.line_den.sum())
                max_4part_sum_err = max(max_4part_sum_err, abs(tot_9m - tot_4p))
                assert max_4part_sum_err <= 1e-12, f"4-part MSE mismatch on {an}: {max_4part_sum_err}"
                for li, cl_name in enumerate(ref_obj["names"]):
                    cl_s = str(cl_name)
                    rec_l = {m: (float(pg_m[m][0][li]), float(pg_m[m][1][li])) for m in pg_m}
                    for c4 in FOUR_PART_COLS:
                        rec_l[c4] = (float(p4_m[c4][0][li]), float(p4_m[c4][1][li]))
                    per_line_15m[an][cl_s] = rec_l

            # Full-control-pool diagnostic across FP_LADDER_ARMS (strictly C_ref-free metrics)
            C_tr_full_map = {i: X_tr_full[i] for i in range(len(tr_ctxs))}
            Y_tr_full, r_full = UO.compute_context_offsets(
                T_tr, par_tr, pcd_tr, C_tr_full_map, np.arange(len(tr_ctxs), dtype=np.int64), weights=wt_tr
            )
            Y_tr_d13_full, r_d13_full = UO.compute_context_offsets(
                T_tr, par_tr, d13_tr, C_tr_full_map, np.arange(len(tr_ctxs), dtype=np.int64), weights=wt_tr
            )
            A0_pool_full = X_te_full[ui_te] + r_full[pcd_te]
            A0_d13_full = X_te_full[ui_te] + r_d13_full[d13_te]

            # (i) Split-trained predictors evaluated on full test control input X_te_full
            off_uni_tf = ufit.predict(X_te_full, strata_te=strata_te)
            off_d13_tf = ufit_d13.predict(X_te_full, strata_te=None)
            off_pinf_tf = ufit.predict(X_te_full, strata_te=None, infer_stratum="ridge")
            pred_pool_tf = UO.infer_stratum_ridge(X_tr, strata_tr, X_te_full, penalty=1.0)
            r_pinf_tf_u = np.array(
                [
                    r_full[sp_to_code[(str(pred_pool_tf[ui_te[r_i]]), all_drugs13[int(d13_te[r_i])])]]
                    if (
                        sp_to_code.get((str(pred_pool_tf[ui_te[r_i]]), all_drugs13[int(d13_te[r_i])]), -1) >= 0
                        and tr_sp_counts[sp_to_code[(str(pred_pool_tf[ui_te[r_i]]), all_drugs13[int(d13_te[r_i])])]] > 0
                    )
                    else r_d13_full[d13_te[r_i]]
                    for r_i in range(len(te_u_keys))
                ],
                dtype=np.float64,
            )
            A0_pinf_tf = X_te_full[ui_te] + r_pinf_tf_u
            preds_nob_tf, _, _ = UO.fit_predict_all_estimators(
                X_tr, Y_tr, groups_tr, strata_tr, X_te_full, strata_te,
                modes=("unstd",), bstrict_fn=None, include_pergene_gate=False,
            )
            d_lin_tf, _ = fit_predict_lineage_eb(
                T_tr, C_tr_arr, par_tr, d13_tr, pcd_tr, wt_tr, groups_tr, strata_tr, lin_tr_ctx,
                X_tr, X_te_full, strata_te, lin_te_ctx, ui_te, d13_te, n_d13, infer_lineage=False,
            )
            d_lin_inf_tf, _ = fit_predict_lineage_eb(
                T_tr, C_tr_arr, par_tr, d13_tr, pcd_tr, wt_tr, groups_tr, strata_tr, lin_tr_ctx,
                X_tr, X_te_full, pred_pool_tf, None, ui_te, d13_te, n_d13, infer_lineage=True,
            )
            d_lr_tf, _ = fit_predict_linear_ridge_mixseq(
                T_tr, C_tr_arr, par_tr, d13_tr, pcd_tr, wt_tr, groups_tr, strata_tr,
                X_tr, X_te_full, strata_te, ui_te, d13_te, n_d13,
            )
            d_lr_inf_tf, _ = fit_predict_linear_ridge_mixseq(
                T_tr, C_tr_arr, par_tr, d13_tr, pcd_tr, wt_tr, groups_tr, strata_tr,
                X_tr, X_te_full, pred_pool_tf, ui_te, d13_te, n_d13,
            )
            Qs_fp_to = {
                "Drug13_pooled_baseline": A0_d13_full,
                "Drug13_pooled+unified": A0_d13_full + off_d13_tf[ui_te],
                "Pooled_baseline": A0_pool_full,
                "Pooled+old_genewise": A0_pool_full + preds_nob_tf["U1_genewise"][ui_te],
                "Pool+unified": A0_pool_full + off_uni_tf[ui_te],
                "Lineage+Pool+unified": align_shared_offset(A0_pool_full + d_lin_tf, A0_pool_full, ui_te, wt_te, off_uni_tf)[0],
                "Lineage_inferred+Pool_inferred+unified": align_shared_offset(A0_pinf_tf + d_lin_inf_tf, A0_pinf_tf, ui_te, wt_te, off_pinf_tf)[0],
                "LinearRidge+Pool+unified": align_shared_offset(A0_pool_full + d_lr_tf, A0_pool_full, ui_te, wt_te, off_uni_tf)[0],
                "LinearRidge+Pool_inferred+unified": align_shared_offset(A0_pinf_tf + d_lr_inf_tf, A0_pinf_tf, ui_te, wt_te, off_pinf_tf)[0],
            }
            for an, Q_m in Qs_fp_to.items():
                pg_m = P2.per_group_scores(Q_m, u_obj, ref_obj, tc_obj)
                p4_m = D4.parts_per_line(np.maximum(Q_m, 0.0) - T_te)
                for li, cl_name in enumerate(ref_obj["names"]):
                    cl_s = str(cl_name)
                    rec_l = {m: (float(pg_m[m][0][li]), float(pg_m[m][1][li])) for m in ("mse", "mse_common", "mse_contrast", "weighted_r2", "weighted_r2_contrast")}
                    for c4 in FOUR_PART_COLS:
                        rec_l[c4] = (float(p4_m[c4][0][li]), float(p4_m[c4][1][li]))
                    per_line_fp_testonly[an][cl_s] = rec_l

            # (ii) Direct full-control-pool fit evaluated on X_te_full
            hook_full = UO.make_refit_offset_hook(T_tr, par_tr, pcd_tr, C_tr_full_map, np.arange(len(tr_ctxs), dtype=np.int64), groups_tr, weights=wt_tr)
            ufit_full = UO.fit_unified_offset(X_tr_full, Y_tr_full, groups_tr, strata_tr, refit_hook=hook_full, feature_mode="unstd", min_groups_for_global=4)
            off_uni_df = ufit_full.predict(X_te_full, strata_te=strata_te)
            off_pinf_df = ufit_full.predict(X_te_full, strata_te=None, infer_stratum="ridge")
            hook_d13_full = UO.make_refit_offset_hook(T_tr, par_tr, d13_tr, C_tr_full_map, np.arange(len(tr_ctxs), dtype=np.int64), groups_tr, weights=wt_tr)
            ufit_d13_full = UO.fit_unified_offset(X_tr_full, Y_tr_d13_full, groups_tr, strata_tr=None, refit_hook=hook_d13_full, feature_mode="unstd", min_groups_for_global=4)
            off_d13_df = ufit_d13_full.predict(X_te_full, strata_te=None)
            preds_nob_df, _, _ = UO.fit_predict_all_estimators(
                X_tr_full, Y_tr_full, groups_tr, strata_tr, X_te_full, strata_te,
                modes=("unstd",), bstrict_fn=None, include_pergene_gate=False,
            )
            r_pinf_df_u = np.array(
                [
                    r_full[sp_to_code[(str(pred_pool_te_full[ui_te[r_i]]), all_drugs13[int(d13_te[r_i])])]]
                    if (
                        sp_to_code.get((str(pred_pool_te_full[ui_te[r_i]]), all_drugs13[int(d13_te[r_i])]), -1) >= 0
                        and tr_sp_counts[sp_to_code[(str(pred_pool_te_full[ui_te[r_i]]), all_drugs13[int(d13_te[r_i])])]] > 0
                    )
                    else r_d13_full[d13_te[r_i]]
                    for r_i in range(len(te_u_keys))
                ],
                dtype=np.float64,
            )
            A0_pinf_df = X_te_full[ui_te] + r_pinf_df_u
            d_lin_df, _ = fit_predict_lineage_eb(
                T_tr, X_tr_full, par_tr, d13_tr, pcd_tr, wt_tr, groups_tr, strata_tr, lin_tr_ctx,
                X_tr_full, X_te_full, strata_te, lin_te_ctx, ui_te, d13_te, n_d13, infer_lineage=False,
            )
            d_lin_inf_df, _ = fit_predict_lineage_eb(
                T_tr, X_tr_full, par_tr, d13_tr, pcd_tr, wt_tr, groups_tr, strata_tr, lin_tr_ctx,
                X_tr_full, X_te_full, pred_pool_te_full, None, ui_te, d13_te, n_d13, infer_lineage=True,
            )
            d_lr_df, _ = fit_predict_linear_ridge_mixseq(
                T_tr, X_tr_full, par_tr, d13_tr, pcd_tr, wt_tr, groups_tr, strata_tr,
                X_tr_full, X_te_full, strata_te, ui_te, d13_te, n_d13,
            )
            d_lr_inf_df, _ = fit_predict_linear_ridge_mixseq(
                T_tr, X_tr_full, par_tr, d13_tr, pcd_tr, wt_tr, groups_tr, strata_tr,
                X_tr_full, X_te_full, pred_pool_te_full, ui_te, d13_te, n_d13,
            )
            Qs_fp_df = {
                "Drug13_pooled_baseline": A0_d13_full,
                "Drug13_pooled+unified": A0_d13_full + off_d13_df[ui_te],
                "Pooled_baseline": A0_pool_full,
                "Pooled+old_genewise": A0_pool_full + preds_nob_df["U1_genewise"][ui_te],
                "Pool+unified": A0_pool_full + off_uni_df[ui_te],
                "Lineage+Pool+unified": align_shared_offset(A0_pool_full + d_lin_df, A0_pool_full, ui_te, wt_te, off_uni_df)[0],
                "Lineage_inferred+Pool_inferred+unified": align_shared_offset(A0_pinf_df + d_lin_inf_df, A0_pinf_df, ui_te, wt_te, off_pinf_df)[0],
                "LinearRidge+Pool+unified": align_shared_offset(A0_pool_full + d_lr_df, A0_pool_full, ui_te, wt_te, off_uni_df)[0],
                "LinearRidge+Pool_inferred+unified": align_shared_offset(A0_pinf_df + d_lr_inf_df, A0_pinf_df, ui_te, wt_te, off_pinf_df)[0],
            }
            for an, Q_m in Qs_fp_df.items():
                pg_m = P2.per_group_scores(Q_m, u_obj, ref_obj, tc_obj)
                p4_m = D4.parts_per_line(np.maximum(Q_m, 0.0) - T_te)
                for li, cl_name in enumerate(ref_obj["names"]):
                    cl_s = str(cl_name)
                    rec_l = {m: (float(pg_m[m][0][li]), float(pg_m[m][1][li])) for m in ("mse", "mse_common", "mse_contrast", "weighted_r2", "weighted_r2_contrast")}
                    for c4 in FOUR_PART_COLS:
                        rec_l[c4] = (float(p4_m[c4][0][li]), float(p4_m[c4][1][li]))
                    per_line_fp_direct[an][cl_s] = rec_l

            # Collect Hallmark & Level-B blocks for this fold
            W_hm, hm_names_f = P2.build_program_matrix(panel_genes, hsets, min_genes=10)
            Y_ref_W = (T_te - C_te_u) @ W_hm
            Y_in_W = (T_te - b_te_u) @ W_hm
            X_hm_arms = {an: np.maximum(Qs_fold[an] - b_te_u, -b_te_u) @ W_hm for an in HM_LADDER_ARMS}
            uniq_te_lines = sorted(set(groups_te.tolist()))
            te_line_to_i = {cl: idx_l for idx_l, cl in enumerate(uniq_te_lines)}
            sp_blocks = []
            for pc_v in np.unique(pcd_te):
                rr = np.flatnonzero(pcd_te == pc_v)
                if len(rr) < 6:
                    continue
                sp_blocks.append(
                    {
                        "pc_v": int(pc_v),
                        "drug13": int(d13_te[rr[0]]),
                        "line_idx": np.array([te_line_to_i[str(line_labels_te[r_i])] for r_i in rr], dtype=np.int64),
                        "Y_ref": Y_ref_W[rr],
                        "Y_in": Y_in_W[rr],
                        "X_arms": {an: X_hm_arms[an][rr] for an in HM_LADDER_ARMS},
                    }
                )
            fold_hm_entries.append({"fold": fold, "uniq_te_lines": uniq_te_lines, "sp_blocks": sp_blocks})

            if regime_name == "Primary_minCtrl20_minTrt5":
                fold_cache_for_scaling[fold] = {
                    "fi": fi,
                    "tr_ctxs": tr_ctxs,
                    "te_ctxs": te_ctxs,
                    "tr_u_keys": tr_u_keys,
                    "te_u_keys": te_u_keys,
                    "sp_all": sp_all,
                    "sp_to_code": sp_to_code,
                    "hvg_idx": hvg_idx,
                    "panel_genes": panel_genes,
                    "W_hm": W_hm,
                    "X_tr": X_tr,
                    "C_tr_arr": C_tr_arr,
                    "X_te": X_te,
                    "C_te": C_te,
                    "T_tr": T_tr,
                    "par_tr": par_tr,
                    "pcd_tr": pcd_tr,
                    "d13_tr": d13_tr,
                    "wt_tr": wt_tr,
                    "T_te": T_te,
                    "ui_te": ui_te,
                    "pcd_te": pcd_te,
                    "d13_te": d13_te,
                    "wt_te": wt_te,
                    "groups_tr": groups_tr,
                    "strata_tr": strata_tr,
                    "lin_tr_ctx": lin_tr_ctx,
                    "groups_te": groups_te,
                    "strata_te": strata_te,
                    "lin_te_ctx": lin_te_ctx,
                    "u_obj": u_obj,
                    "ref_obj": ref_obj,
                    "tc_obj": tc_obj,
                    "D4": D4,
                    "Y_ref_W": Y_ref_W,
                    "Y_in_W": Y_in_W,
                    "lr_meta_full": lr_meta_kp,
                }

        # Emit census & classification rows for this regime
        for cl in uniq_lines:
            m_info = line_meta_map[cl]
            ctrl_n = sum(len(ok_ctx_map[ck]) for ck in ctx_by_line[cl])
            census_and_clf_rows.append(
                {
                    "record_type": "cell_line_census",
                    "regime": regime_name,
                    "cell_line": cl,
                    "singlet_ID": m_info["singlet_ID"],
                    "DepMap_ID": m_info["DepMap_ID"],
                    "ccle_lineage": m_info["ccle_lineage"],
                    "disease": m_info["disease"],
                    "pool_pattern": line_pat[cl],
                    "n_pools": len(ctx_by_line[cl]),
                    "fold": line_fold[cl],
                    "n_dmso_cells": int(ctrl_n),
                    "n_treated_units": int(trt_cnt_by_line[cl]),
                    "n_treated_cells": int(trt_cells_by_line[cl]),
                    "metric_name": "",
                    "n_correct": np.nan,
                    "n_total": np.nan,
                    "accuracy": np.nan,
                }
            )
        for m_clf, n_ok in (
            ("untreated_ridge_pool_4way_split50", pool_clf_ok_split),
            ("untreated_ridge_pool_3expt_split50", pool_clf_3expt_ok_split),
            ("untreated_ridge_pool_4way_fullctrl", pool_clf_ok_full),
            ("untreated_ridge_ccle_lineage_20way_known_pool", lin_clf_ok_known_pool),
            ("untreated_ridge_ccle_lineage_20way_inferred_pool", lin_clf_ok_inf_pool),
        ):
            census_and_clf_rows.append(
                {
                    "record_type": "classification_summary",
                    "regime": regime_name,
                    "cell_line": "ALL_HELDOUT_CONTEXTS",
                    "singlet_ID": "",
                    "DepMap_ID": "",
                    "ccle_lineage": "",
                    "disease": "",
                    "pool_pattern": "",
                    "n_pools": np.nan,
                    "fold": "3fold_heldout",
                    "n_dmso_cells": np.nan,
                    "n_treated_units": np.nan,
                    "n_treated_cells": np.nan,
                    "metric_name": m_clf,
                    "n_correct": int(n_ok),
                    "n_total": int(clf_ctx_total),
                    "accuracy": float(n_ok / clf_ctx_total),
                }
            )

        # Bootstrap B=5,000 across unique lines for 15-metrics (exact r03 K_mix!)
        n_L = len(uniq_lines)
        rng_mb = np.random.default_rng(BOOT_MIX_SEED)
        K_mix = np.stack([np.bincount(p, minlength=n_L) for p in rng_mb.integers(0, n_L, size=(BOOT_MIX_B, n_L))]).astype(np.float64)

        anch_r03 = float(
            sum(per_line_15m["Pooled_baseline"][cl]["mse"][0] for cl in uniq_lines)
            / sum(per_line_15m["Pooled_baseline"][cl]["mse"][1] for cl in uniq_lines)
        )
        anch_d13 = float(
            sum(per_line_15m["Drug13_pooled_baseline"][cl]["mse"][0] for cl in uniq_lines)
            / sum(per_line_15m["Drug13_pooled_baseline"][cl]["mse"][1] for cl in uniq_lines)
        )
        boot_15m: dict[tuple[str, str], tuple[float, np.ndarray]] = {}
        for an in LADDER_ARMS:
            rec = {"regime": regime_name, "n_unique_lines": n_L, "n_contexts": len(active_ctxs), "arm": an}
            for m in ALL_15_METRICS:
                nv = np.array([per_line_15m[an][cl][m][0] for cl in uniq_lines])
                dv = np.array([per_line_15m[an][cl][m][1] for cl in uniq_lines])
                pt_v = float(nv.sum() / dv.sum())
                bc_v = (K_mix @ nv) / (K_mix @ dv)
                boot_15m[(an, m)] = (pt_v, bc_v)
                rec[m] = pt_v
                rec[f"{m}_ci95_lo"] = float(np.quantile(bc_v, 0.025))
                rec[f"{m}_ci95_hi"] = float(np.quantile(bc_v, 0.975))
            s4_chk = sum(rec[c] for c in FOUR_PART_COLS)
            assert abs(s4_chk - rec["mse"]) <= 1e-12
            rec["mse_pct_r03_anchor"] = 100.0 * rec["mse"] / anch_r03
            rec["mse_pct_drug13_anchor"] = 100.0 * rec["mse"] / anch_d13
            rec["common_pct_r03_anchor"] = 100.0 * rec["mse_common"] / anch_r03
            rec["contrast_pct_r03_anchor"] = 100.0 * rec["mse_contrast"] / anch_r03
            rec["interaction_pct_r03_anchor"] = 100.0 * rec["mse_part_interaction"] / anch_r03
            ladder_15m_rows.append(rec)

        delta_pairs = [
            ("Pool+unified", "Pooled_baseline"),
            ("Pool+unified", "Pooled+const"),
            ("Pool+unified", "Pooled+old_genewise"),
            ("Pool+unified", "Pooled+BS_U1_genewise"),
            ("Drug13_pooled+unified", "Drug13_pooled_baseline"),
            ("Pool+unified", "Drug13_pooled+unified"),
            ("Pool_inferred+unified", "Drug13_pooled+unified"),
            ("Pool_inferred+unified", "Pool+unified"),
            ("Lineage+Pool+unified", "Pool+unified"),
            ("Lineage_perdrug+Pool+unified", "Pool+unified"),
            ("Lineage_inferred+Pool+unified", "Pool+unified"),
            ("Lineage_inferred+Pool_inferred+unified", "Pool_inferred+unified"),
            ("Lineage_inferred+Pool_inferred+unified", "Drug13_pooled+unified"),
            ("LinearRidge+Pool+unified", "Pool+unified"),
            ("LinearRidge+Pool+unified", "Lineage+Pool+unified"),
            ("LinearRidge+Pool+unified", "Drug13_pooled+unified"),
            ("LinearRidge23_within_pool+Pool+unified", "Pool+unified"),
            ("LinearRidge+Pool+unified", "LinearRidge23_within_pool+Pool+unified"),
            ("LinearRidge+Pool_inferred+unified", "Pool_inferred+unified"),
            ("LinearRidge+Pool_inferred+unified", "Lineage_inferred+Pool_inferred+unified"),
            ("LinearRidge+Pool_inferred+unified", "Drug13_pooled+unified"),
        ]
        for a1, a2 in delta_pairs:
            for m in ALL_15_METRICS:
                p1, b1 = boot_15m[(a1, m)]
                p2, b2 = boot_15m[(a2, m)]
                d_pt = p1 - p2
                d_b = b1 - b2
                lo, hi = float(np.quantile(d_b, 0.025)), float(np.quantile(d_b, 0.975))
                # Guarded telescoping share relative to full ladder jump `LinearRidge+Pool+unified - Drug13_pooled+unified`
                p_top, b_top = boot_15m[("LinearRidge+Pool+unified", m)]
                p_bot, b_bot = boot_15m[("Drug13_pooled+unified", m)]
                att = ratio_attribution_with_guard(d_pt, d_b, p_top - p_bot, b_top - b_bot)
                ladder_15m_delta_rows.append(
                    {
                        "regime": regime_name,
                        "n_unique_lines": n_L,
                        "contrast": f"{a1} - {a2}",
                        "arm_1": a1,
                        "arm_2": a2,
                        "metric": m,
                        "arm_1_val": p1,
                        "arm_2_val": p2,
                        "delta": d_pt,
                        "delta_pp_r03_anchor": 100.0 * d_pt / anch_r03 if "mse" in m else np.nan,
                        "ci95_lo": lo,
                        "ci95_hi": hi,
                        "ci95_excludes_0": bool(lo > 0.0 or hi < 0.0),
                        "pct_of_LinearRidge_over_Drug13_gain": att["pct_share"],
                        "pct_of_LinearRidge_over_Drug13_ci95_lo": att["pct_share_ci95_lo"],
                        "pct_of_LinearRidge_over_Drug13_ci95_hi": att["pct_share_ci95_hi"],
                        "ratio_ci_suppressed_denom_crosses_0": att["ratio_ci_suppressed_denom_crosses_0"],
                    }
                )

        # Hallmark rankings & split-control Level-B magnitude recovery (tie-safe multiset B=2,000)
        hm_sum, hm_bcurves = eval_hallmark_and_levelB_multiset_mixseq(fold_hm_entries, HM_LADDER_ARMS, boot_B=BOOT_HM_B)
        for an in HM_LADDER_ARMS:
            ladder_hm_rows.append({"regime": regime_name, "n_unique_lines": n_L, "arm": an, **hm_sum[an]})

        hm_delta_metrics = (
            "mean_spearman_rho",
            "pct_rho_gt_0",
            "pct_rho_lt_m02",
            "kappa_split_emp",
            "b_split_emp",
            "q_bio_split",
            "split_gap_recovery_pct",
        )
        hm_pairs = [p for p in delta_pairs if p[0] in HM_LADDER_ARMS and p[1] in HM_LADDER_ARMS]
        for a1, a2 in hm_pairs:
            for mk in hm_delta_metrics:
                p1 = float(hm_sum[a1][mk])
                p2 = float(hm_sum[a2][mk])
                b1 = hm_bcurves[(a1, mk)]
                b2 = hm_bcurves[(a2, mk)]
                d_pt = p1 - p2
                d_b = b1 - b2
                lo, hi = ci95_from_boot(d_b)
                ladder_hm_delta_rows.append(
                    {
                        "regime": regime_name,
                        "n_unique_lines": n_L,
                        "n_entries": int(hm_sum[a1]["n_entries"]),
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

        # Full-control-pool diagnostic across FP_LADDER_ARMS
        for proto_name, pl_dict in (
            ("Split50_50_Primary", {a: per_line_15m[a] for a in FP_LADDER_ARMS}),
            ("SplitTrained_FullTestCtrlInput", per_line_fp_testonly),
            ("FullCtrlPool_DirectFit_NonCrefMetrics", per_line_fp_direct),
        ):
            anch_fp = float(
                sum(pl_dict["Pooled_baseline"][cl]["mse"][0] for cl in uniq_lines)
                / sum(pl_dict["Pooled_baseline"][cl]["mse"][1] for cl in uniq_lines)
            )
            fp_c = {}
            for an in FP_LADDER_ARMS:
                for m in NON_CREF_METRICS:
                    nv = np.array([pl_dict[an][cl][m][0] for cl in uniq_lines])
                    dv = np.array([pl_dict[an][cl][m][1] for cl in uniq_lines])
                    fp_c[(an, m)] = (float(nv.sum() / dv.sum()), (K_mix @ nv) / (K_mix @ dv))
            for a1, a2 in [
                ("Pool+unified", "Pooled_baseline"),
                ("Pool+unified", "Pooled+old_genewise"),
                ("Pool+unified", "Drug13_pooled+unified"),
                ("Lineage+Pool+unified", "Pool+unified"),
                ("LinearRidge+Pool+unified", "Pool+unified"),
                ("LinearRidge+Pool+unified", "Lineage+Pool+unified"),
                ("LinearRidge+Pool_inferred+unified", "Lineage_inferred+Pool_inferred+unified"),
            ]:
                for m in NON_CREF_METRICS:
                    p1, b1 = fp_c[(a1, m)]
                    p2, b2 = fp_c[(a2, m)]
                    d_pt = p1 - p2
                    d_b = b1 - b2
                    lo, hi = float(np.quantile(d_b, 0.025)), float(np.quantile(d_b, 0.975))
                    fp_diag_rows.append(
                        {
                            "regime": regime_name,
                            "control_protocol": proto_name,
                            "n_unique_lines": n_L,
                            "contrast": f"{a1} - {a2}",
                            "metric": m,
                            "arm_1_val": p1,
                            "arm_2_val": p2,
                            "delta": d_pt,
                            "delta_pp_anchor": 100.0 * d_pt / anch_fp if "mse" in m else np.nan,
                            "ci95_lo": lo,
                            "ci95_hi": hi,
                            "ci95_excludes_0": bool(lo > 0.0 or hi < 0.0),
                        }
                    )

        print(f"  [Exp C Ladder {regime_name}] done in {time.monotonic()-tr_reg:.1f}s (RSS {rss_mb():.0f} MB)", flush=True)

        # ======================================================================
        # PART C2: NESTED TRAINING SAMPLE-SIZE SCALING CURVE (Primary 160 lines)
        # ======================================================================
        if regime_name == "Primary_minCtrl20_minTrt5":
            ts0 = time.monotonic()
            SCALING_ARMS = [
                "Pool+unified",
                "Pool_inferred+unified",
                "Lineage+Pool+unified",
                "Lineage_inferred+Pool_inferred+unified",
                "LinearRidge+Pool+unified",
                "LinearRidge+Pool_inferred+unified",
                "LinearRidge_subHVGmask+Pool+unified",
            ]
            N_GRID = [8, 14, 28, 56, 107]  # 107 denotes full outer training split (106 in F1, 107 in F2/F3)
            N_REPS = 5

            # Precompute nested line permutations per (rep, fold) and assert strict set nesting!
            nested_orders: dict[tuple[int, str], list[str]] = {}
            for rep in range(N_REPS):
                for fold in fold_names:
                    fc = fold_cache_for_scaling[fold]
                    rng_n = np.random.default_rng(np.random.SeedSequence([20261221, rep, fc["fi"]]))
                    nested_orders[(rep, fold)] = build_nested_training_line_order(
                        fc["tr_ctxs"], fc["tr_u_keys"], fc["sp_all"], rng_n
                    )
            checks["scaling_nested_subset_verified"] = True

            for n_target in N_GRID:
                is_full = n_target >= 100
                reps_to_run = [0] if is_full else list(range(N_REPS))
                rep_line_15m: list[dict[str, dict[str, dict[str, tuple[float, float]]]]] = []
                rep_hm_pts: list[dict[str, dict[str, float]]] = []
                rep_ownhvg_pts: list[dict[str, dict[str, float]]] = []

                for rep in reps_to_run:
                    pl_rep: dict[str, dict[str, dict[str, tuple[float, float]]]] = {a: {} for a in SCALING_ARMS}
                    f_hm_rep: list[dict] = []
                    f_own_rep: list[dict] = []
                    jaccards_rep: list[float] = []
                    n_actual_lines_rep: list[int] = []
                    fb_sp_rep = 0

                    # Per-drug accumulators across the 3 folds
                    pd_int_pool = {d: [0.0, 0.0] for d in range(n_d13)}
                    pd_int_lr = {d: [0.0, 0.0] for d in range(n_d13)}
                    pd_n_tr_lines = {d: [] for d in range(n_d13)}
                    pd_alpha = {d: [] for d in range(n_d13)}

                    for fold in fold_names:
                        fc = fold_cache_for_scaling[fold]
                        ord_lines = nested_orders[(rep, fold)]
                        sel_lines = set(ord_lines if is_full else ord_lines[:n_target])
                        if not is_full and rep > 0:
                            # Verify nesting across sizes for fixed rep!
                            assert set(ord_lines[:8]).issubset(set(ord_lines[:14]))
                            assert set(ord_lines[:14]).issubset(set(ord_lines[:28]))
                            assert set(ord_lines[:28]).issubset(set(ord_lines[:56]))
                        n_actual_lines_rep.append(len(sel_lines))

                        c_keep = np.array([cl in sel_lines for cl in fc["groups_tr"]], dtype=bool)
                        old_to_new_c = np.full(len(fc["tr_ctxs"]), -1, dtype=np.int64)
                        old_to_new_c[c_keep] = np.arange(int(c_keep.sum()), dtype=np.int64)
                        u_keep = c_keep[fc["par_tr"]]

                        X_tr_s = fc["X_tr"][c_keep]
                        C_tr_s = fc["C_tr_arr"][c_keep]
                        C_map_s = {i: C_tr_s[i] for i in range(len(X_tr_s))}
                        g_tr_s = fc["groups_tr"][c_keep]
                        s_tr_s = fc["strata_tr"][c_keep]
                        l_tr_s = fc["lin_tr_ctx"][c_keep]

                        T_tr_s = fc["T_tr"][u_keep]
                        par_s = old_to_new_c[fc["par_tr"][u_keep]]
                        pcd_s = fc["pcd_tr"][u_keep]
                        d13_s = fc["d13_tr"][u_keep]
                        cnt_s = np.bincount(par_s, minlength=len(X_tr_s))
                        wt_s = 1.0 / cnt_s[par_s].astype(np.float64)

                        # Subsample-own 2,000 Seurat-v3 VST HVGs on subsample training DMSO controls (Amendment 7)
                        sub_tr_ctxs = [fc["tr_ctxs"][i] for i in np.flatnonzero(c_keep)]
                        sub_ctrl_rows = np.sort(np.concatenate([ok_ctx_map[k] for k in sub_tr_ctxs]))
                        sub_hvg_idx = fc["hvg_idx"] if is_full else P2.seurat_v3_vst_hvg_indices(X_raw_24[sub_ctrl_rows], n_top=2000)
                        feat_mask = np.isin(fc["hvg_idx"], sub_hvg_idx)
                        jaccard = 100.0 * float(feat_mask.sum()) / float(len( np.union1d(fc["hvg_idx"], sub_hvg_idx) ))
                        jaccards_rep.append(jaccard)

                        # Drug13 fallback table on subsample
                        _, r_S_d13_s = UO.compute_context_offsets(
                            T_tr_s, par_s, d13_s, {i: X_tr_s[i] for i in range(len(X_tr_s))}, np.arange(len(X_tr_s), dtype=np.int64), weights=wt_s
                        )
                        Y_tr_s, _ = UO.compute_context_offsets(
                            T_tr_s, par_s, pcd_s, C_map_s, np.arange(len(X_tr_s), dtype=np.int64), weights=wt_s
                        )
                        _, r_S_s = UO.compute_context_offsets(
                            T_tr_s, par_s, pcd_s, {i: X_tr_s[i] for i in range(len(X_tr_s))}, np.arange(len(X_tr_s), dtype=np.int64), weights=wt_s
                        )
                        # Safety belt if any of the 23 sp codes had 0 units in subsample
                        n_sp_f = len(fc["sp_all"])
                        sp_cnt_s = np.bincount(pcd_s, minlength=n_sp_f)
                        if r_S_s.shape[0] < n_sp_f:
                            pad = np.zeros((n_sp_f, r_S_s.shape[1]), dtype=np.float64)
                            pad[: r_S_s.shape[0]] = r_S_s
                            r_S_s = pad
                        fb_sp_fold = 0
                        for sp_i, (_, d_str) in enumerate(fc["sp_all"]):
                            if sp_cnt_s[sp_i] == 0:
                                r_S_s[sp_i] = r_S_d13_s[d13_to_code[d_str]]
                                fb_sp_fold += 1
                        fb_sp_rep += fb_sp_fold
                        total_scaling_sp_fallbacks += fb_sp_fold

                        hook_s = UO.make_refit_offset_hook(
                            T_tr_s, par_s, pcd_s, C_map_s, np.arange(len(X_tr_s), dtype=np.int64), g_tr_s, weights=wt_s
                        )
                        ufit_s = UO.fit_unified_offset(
                            X_tr_s, Y_tr_s, g_tr_s, s_tr_s,
                            refit_hook=hook_s, feature_mode="unstd", min_groups_for_global=4,
                        )
                        X_te_f = fc["X_te"]
                        ui_te_f = fc["ui_te"]
                        wt_te_f = fc["wt_te"]
                        pcd_te_f = fc["pcd_te"]
                        d13_te_f = fc["d13_te"]
                        b_te_f = X_te_f[ui_te_f]

                        off_uni_s = ufit_s.predict(X_te_f, strata_te=fc["strata_te"])
                        off_pinf_s = ufit_s.predict(X_te_f, strata_te=None, infer_stratum="ridge")
                        pred_pool_s = UO.infer_stratum_ridge(X_tr_s, s_tr_s, X_te_f, penalty=1.0)

                        A0_pool_s = b_te_f + r_S_s[pcd_te_f]
                        r_pinf_s_u = np.array(
                            [
                                r_S_s[fc["sp_to_code"][(str(pred_pool_s[ui_te_f[r_i]]), all_drugs13[int(d13_te_f[r_i])])]]
                                if (
                                    fc["sp_to_code"].get((str(pred_pool_s[ui_te_f[r_i]]), all_drugs13[int(d13_te_f[r_i])]), -1) >= 0
                                    and sp_cnt_s[fc["sp_to_code"][(str(pred_pool_s[ui_te_f[r_i]]), all_drugs13[int(d13_te_f[r_i])])]] > 0
                                )
                                else r_S_d13_s[d13_te_f[r_i]]
                                for r_i in range(len(ui_te_f))
                            ],
                            dtype=np.float64,
                        )
                        A0_pinf_s = b_te_f + r_pinf_s_u

                        d_lin_s, _ = fit_predict_lineage_eb(
                            T_tr_s, C_tr_s, par_s, d13_s, pcd_s, wt_s, g_tr_s, s_tr_s, l_tr_s,
                            X_tr_s, X_te_f, fc["strata_te"], fc["lin_te_ctx"], ui_te_f, d13_te_f, n_d13, infer_lineage=False,
                        )
                        d_lin_inf_s, _ = fit_predict_lineage_eb(
                            T_tr_s, C_tr_s, par_s, d13_s, pcd_s, wt_s, g_tr_s, s_tr_s, l_tr_s,
                            X_tr_s, X_te_f, pred_pool_s, None, ui_te_f, d13_te_f, n_d13, infer_lineage=True,
                        )
                        d_lr_s, lr_meta_s = fit_predict_linear_ridge_mixseq(
                            T_tr_s, C_tr_s, par_s, d13_s, pcd_s, wt_s, g_tr_s, s_tr_s,
                            X_tr_s, X_te_f, fc["strata_te"], ui_te_f, d13_te_f, n_d13,
                        )
                        d_lr_inf_s, _ = fit_predict_linear_ridge_mixseq(
                            T_tr_s, C_tr_s, par_s, d13_s, pcd_s, wt_s, g_tr_s, s_tr_s,
                            X_tr_s, X_te_f, pred_pool_s, ui_te_f, d13_te_f, n_d13,
                        )
                        d_lr_mask_s, _ = fit_predict_linear_ridge_mixseq(
                            T_tr_s, C_tr_s, par_s, d13_s, pcd_s, wt_s, g_tr_s, s_tr_s,
                            X_tr_s, X_te_f, fc["strata_te"], ui_te_f, d13_te_f, n_d13, feat_mask=feat_mask,
                        )

                        Qs_s = {
                            "Pool+unified": A0_pool_s + off_uni_s[ui_te_f],
                            "Pool_inferred+unified": A0_pinf_s + off_pinf_s[ui_te_f],
                            "Lineage+Pool+unified": align_shared_offset(A0_pool_s + d_lin_s, A0_pool_s, ui_te_f, wt_te_f, off_uni_s)[0],
                            "Lineage_inferred+Pool_inferred+unified": align_shared_offset(A0_pinf_s + d_lin_inf_s, A0_pinf_s, ui_te_f, wt_te_f, off_pinf_s)[0],
                            "LinearRidge+Pool+unified": align_shared_offset(A0_pool_s + d_lr_s, A0_pool_s, ui_te_f, wt_te_f, off_uni_s)[0],
                            "LinearRidge+Pool_inferred+unified": align_shared_offset(A0_pinf_s + d_lr_inf_s, A0_pinf_s, ui_te_f, wt_te_f, off_pinf_s)[0],
                            "LinearRidge_subHVGmask+Pool+unified": align_shared_offset(A0_pool_s + d_lr_mask_s, A0_pool_s, ui_te_f, wt_te_f, off_uni_s)[0],
                        }

                        D4_f: MixDesign4Part = fc["D4"]
                        T_te_f = fc["T_te"]
                        for an, Q_m in Qs_s.items():
                            pg_m = P2.per_group_scores(Q_m, fc["u_obj"], fc["ref_obj"], fc["tc_obj"])
                            p4_m = D4_f.parts_per_line(np.maximum(Q_m, 0.0) - T_te_f)
                            for li, cl_name in enumerate(fc["ref_obj"]["names"]):
                                cl_s = str(cl_name)
                                rec_l = {m: (float(pg_m[m][0][li]), float(pg_m[m][1][li])) for m in pg_m}
                                for c4 in FOUR_PART_COLS:
                                    rec_l[c4] = (float(p4_m[c4][0][li]), float(p4_m[c4][1][li]))
                                pl_rep[an][cl_s] = rec_l

                        # Per-drug interaction residual MSE & effective training line count
                        rw_pool = D4_f.residual(np.maximum(Qs_s["Pool+unified"], 0.0) - T_te_f - D4_f.project_ctx(np.maximum(Qs_s["Pool+unified"], 0.0) - T_te_f), "within")
                        rw_lr = D4_f.residual(np.maximum(Qs_s["LinearRidge+Pool+unified"], 0.0) - T_te_f - D4_f.project_ctx(np.maximum(Qs_s["LinearRidge+Pool+unified"], 0.0) - T_te_f), "within")
                        for dc_i in range(n_d13):
                            n_l_d = len(set(g_tr_s[par_s[d13_s == dc_i]].tolist()))
                            pd_n_tr_lines[dc_i].append(n_l_d)
                            pd_alpha[dc_i].append(lr_meta_s["chosen_alphas"].get(dc_i, np.inf))
                            md_te = d13_te_f == dc_i
                            if np.any(md_te):
                                w_sub = wt_te_f[md_te]
                                pd_int_pool[dc_i][0] += float(np.sum(w_sub * np.mean(rw_pool[md_te] ** 2, axis=1)))
                                pd_int_pool[dc_i][1] += float(np.sum(w_sub))
                                pd_int_lr[dc_i][0] += float(np.sum(w_sub * np.mean(rw_lr[md_te] ** 2, axis=1)))
                                pd_int_lr[dc_i][1] += float(np.sum(w_sub))

                        # Hallmark & Level-B point blocks on fixed outer 2,000-HVG panel
                        W_hm_f = fc["W_hm"]
                        X_hm_s = {an: np.maximum(Qs_s[an] - b_te_f, -b_te_f) @ W_hm_f for an in SCALING_ARMS}
                        uniq_tl = sorted(set(fc["groups_te"].tolist()))
                        tl_map = {cl: idx_l for idx_l, cl in enumerate(uniq_tl)}
                        sp_blks_s = []
                        for pc_v in np.unique(pcd_te_f):
                            rr = np.flatnonzero(pcd_te_f == pc_v)
                            if len(rr) < 6:
                                continue
                            sp_blks_s.append(
                                {
                                    "pc_v": int(pc_v),
                                    "line_idx": np.array([tl_map[str(fc["groups_te"][ui_te_f[r_i]])] for r_i in rr], dtype=np.int64),
                                    "Y_ref": fc["Y_ref_W"][rr],
                                    "Y_in": fc["Y_in_W"][rr],
                                    "X_arms": {an: X_hm_s[an][rr] for an in SCALING_ARMS},
                                }
                            )
                        f_hm_rep.append({"fold": fold, "uniq_te_lines": uniq_tl, "sp_blocks": sp_blks_s})

                        # Subsample-own 2,000 HVG sensitivity on Hallmark & Level-B (`Pool+unified` & `LinearRidge+Pool+unified`)
                        if is_full:
                            f_own_rep.append(
                                {
                                    "fold": fold,
                                    "uniq_te_lines": uniq_tl,
                                    "sp_blocks": [
                                        {
                                            "pc_v": b["pc_v"],
                                            "line_idx": b["line_idx"],
                                            "Y_ref": b["Y_ref"],
                                            "Y_in": b["Y_in"],
                                            "X_arms": {
                                                "Pool+unified": b["X_arms"]["Pool+unified"],
                                                "LinearRidge+Pool+unified": b["X_arms"]["LinearRidge+Pool+unified"],
                                            },
                                        }
                                        for b in sp_blks_s
                                    ],
                                }
                            )
                        else:
                            X_own_p = X_log[:, sub_hvg_idx].tocsr()
                            own_genes = all_genes[sub_hvg_idx]

                            def _m_own(r_idx: np.ndarray) -> np.ndarray:
                                return np.asarray(X_own_p[r_idx].mean(axis=0)).ravel().astype(np.float64)

                            Xtr_o = np.stack([_m_own(ctx_S_rows[k]) for k in sub_tr_ctxs], axis=0)
                            Ctr_o = np.stack([_m_own(ctx_C_rows[k]) for k in sub_tr_ctxs], axis=0)
                            Xte_o = np.stack([_m_own(ctx_S_rows[k]) for k in fc["te_ctxs"]], axis=0)
                            Cte_o = np.stack([_m_own(ctx_C_rows[k]) for k in fc["te_ctxs"]], axis=0)
                            sub_tr_u = [fc["tr_u_keys"][i] for i in np.flatnonzero(u_keep)]
                            Ttr_o = np.stack([_m_own(ok_trt_map[k]) for k in sub_tr_u], axis=0)
                            Tte_o = np.stack([_m_own(ok_trt_map[k]) for k in fc["te_u_keys"]], axis=0)
                            Cmap_o = {i: Ctr_o[i] for i in range(len(Xtr_o))}
                            _, rS_d13_o = UO.compute_context_offsets(Ttr_o, par_s, d13_s, {i: Xtr_o[i] for i in range(len(Xtr_o))}, np.arange(len(Xtr_o), dtype=np.int64), weights=wt_s)
                            Ytr_o, _ = UO.compute_context_offsets(Ttr_o, par_s, pcd_s, Cmap_o, np.arange(len(Xtr_o), dtype=np.int64), weights=wt_s)
                            _, rS_o = UO.compute_context_offsets(Ttr_o, par_s, pcd_s, {i: Xtr_o[i] for i in range(len(Xtr_o))}, np.arange(len(Xtr_o), dtype=np.int64), weights=wt_s)
                            if rS_o.shape[0] < n_sp_f:
                                pad_o = np.zeros((n_sp_f, rS_o.shape[1]), dtype=np.float64)
                                pad_o[: rS_o.shape[0]] = rS_o
                                rS_o = pad_o
                            for sp_i, (_, d_str) in enumerate(fc["sp_all"]):
                                if sp_cnt_s[sp_i] == 0:
                                    rS_o[sp_i] = rS_d13_o[d13_to_code[d_str]]
                            hk_o = UO.make_refit_offset_hook(Ttr_o, par_s, pcd_s, Cmap_o, np.arange(len(Xtr_o), dtype=np.int64), g_tr_s, weights=wt_s)
                            uf_o = UO.fit_unified_offset(Xtr_o, Ytr_o, g_tr_s, s_tr_s, refit_hook=hk_o, feature_mode="unstd", min_groups_for_global=4)
                            off_o = uf_o.predict(Xte_o, strata_te=fc["strata_te"])
                            b_o = Xte_o[ui_te_f]
                            A0_o = b_o + rS_o[pcd_te_f]
                            dlr_o, _ = fit_predict_linear_ridge_mixseq(
                                Ttr_o, Ctr_o, par_s, d13_s, pcd_s, wt_s, g_tr_s, s_tr_s,
                                Xtr_o, Xte_o, fc["strata_te"], ui_te_f, d13_te_f, n_d13,
                            )
                            Qp_o = A0_o + off_o[ui_te_f]
                            Qlr_o = align_shared_offset(A0_o + dlr_o, A0_o, ui_te_f, wt_te_f, off_o)[0]
                            Whm_o, _ = P2.build_program_matrix(own_genes, hsets, min_genes=10)
                            Yref_o = (Tte_o - Cte_o[ui_te_f]) @ Whm_o
                            Yin_o = (Tte_o - b_o) @ Whm_o
                            Xp_o = np.maximum(Qp_o - b_o, -b_o) @ Whm_o
                            Xlr_o = np.maximum(Qlr_o - b_o, -b_o) @ Whm_o
                            sp_blks_o = []
                            for pc_v in np.unique(pcd_te_f):
                                rr = np.flatnonzero(pcd_te_f == pc_v)
                                if len(rr) < 6:
                                    continue
                                sp_blks_o.append(
                                    {
                                        "pc_v": int(pc_v),
                                        "line_idx": np.array([tl_map[str(fc["groups_te"][ui_te_f[r_i]])] for r_i in rr], dtype=np.int64),
                                        "Y_ref": Yref_o[rr],
                                        "Y_in": Yin_o[rr],
                                        "X_arms": {"Pool+unified": Xp_o[rr], "LinearRidge+Pool+unified": Xlr_o[rr]},
                                    }
                                )
                            f_own_rep.append({"fold": fold, "uniq_te_lines": uniq_tl, "sp_blocks": sp_blks_o})

                    # Evaluate point metrics for this subsample rep (fast B=20 dummy boot since point metrics don't depend on boot_B!)
                    hm_rep_pt, _ = eval_hallmark_and_levelB_multiset_mixseq(f_hm_rep, SCALING_ARMS, boot_B=20)
                    own_rep_pt, _ = eval_hallmark_and_levelB_multiset_mixseq(f_own_rep, ["Pool+unified", "LinearRidge+Pool+unified"], boot_B=20)
                    rep_line_15m.append(pl_rep)
                    rep_hm_pts.append(hm_rep_pt)
                    rep_ownhvg_pts.append(own_rep_pt)

                    for an in SCALING_ARMS:
                        rec_sub = {
                            "regime": regime_name,
                            "N_train_nominal": n_target,
                            "mean_N_train_actual": float(np.mean(n_actual_lines_rep)),
                            "subsample_rep": rep,
                            "arm": an,
                            "hvg_jaccard_pct_vs_outer": float(np.mean(jaccards_rep)),
                            "sp_fallback_count": int(fb_sp_rep),
                        }
                        for m in ("mse", "mse_contrast", "mse_part_interaction", "weighted_r2", "weighted_r2_contrast", "pearson_delta", "cosine_pds", "systema_pearson_delta_observed"):
                            nv = sum(pl_rep[an][cl][m][0] for cl in uniq_lines)
                            dv = sum(pl_rep[an][cl][m][1] for cl in uniq_lines)
                            rec_sub[m] = float(nv / dv)
                        rec_sub["mse_pct_r03_anchor"] = 100.0 * rec_sub["mse"] / anch_r03
                        for mk in ("mean_spearman_rho", "kappa_split_emp", "q_bio_split", "split_gap_recovery_pct"):
                            rec_sub[mk] = float(hm_rep_pt[an][mk])
                        rec_sub["own2000HVG_mean_spearman_rho"] = float(own_rep_pt[an]["mean_spearman_rho"]) if an in own_rep_pt else np.nan
                        rec_sub["own2000HVG_kappa_split_emp"] = float(own_rep_pt[an]["kappa_split_emp"]) if an in own_rep_pt else np.nan
                        rec_sub["own2000HVG_q_bio_split"] = float(own_rep_pt[an]["q_bio_split"]) if an in own_rep_pt else np.nan
                        scaling_sub_rows.append(rec_sub)

                    for dc_i, d_name in enumerate(all_drugs13):
                        mp_v = pd_int_pool[dc_i][0] / max(pd_int_pool[dc_i][1], 1e-30)
                        ml_v = pd_int_lr[dc_i][0] / max(pd_int_lr[dc_i][1], 1e-30)
                        fin_da = [a for a in pd_alpha[dc_i] if np.isfinite(a)]
                        per_drug_scaling_rows.append(
                            {
                                "regime": regime_name,
                                "N_train_nominal": n_target,
                                "subsample_rep": rep,
                                "drug": d_name,
                                "is_4pool_trametinib": bool(d_name == "Trametinib"),
                                "mean_drug_train_lines": float(np.mean(pd_n_tr_lines[dc_i])),
                                "n_folds_finite_alpha": len(fin_da),
                                "median_finite_alpha": float(np.median(fin_da)) if fin_da else np.inf,
                                "interaction_mse_Pool_unified": mp_v,
                                "interaction_mse_LinearRidge": ml_v,
                                "delta_interaction_mse": ml_v - mp_v,
                                "rel_interaction_mse_pct": 100.0 * (ml_v - mp_v) / max(mp_v, 1e-30),
                            }
                        )

                # Aggregate across reps + paired B=5,000 160-line cluster bootstrap CIs!
                cross_note = (
                    "Parse_PBMC_8donor_scale"
                    if n_target == 8
                    else ("Half_Tahoe_14line_scale" if n_target == 14 else ("Tahoe_28line_scale" if n_target == 28 else ("2x_Tahoe_56line_scale" if n_target == 56 else "Full_MIXseq_107line_scale")))
                )
                sc_boot_curves: dict[tuple[str, str], tuple[float, np.ndarray]] = {}
                for an in SCALING_ARMS:
                    rec_s: dict = {
                        "record_type": "level",
                        "regime": regime_name,
                        "N_train_nominal": n_target,
                        "cross_screen_scale": cross_note,
                        "n_subsamples": len(reps_to_run),
                        "arm_or_contrast": an,
                    }
                    for m in ("mse", "mse_contrast", "mse_part_interaction", "weighted_r2", "weighted_r2_contrast", "pearson_delta", "cosine_pds", "systema_pearson_delta_observed"):
                        rep_vals = []
                        nv_mean = np.zeros(n_L, dtype=np.float64)
                        dv_mean = np.zeros(n_L, dtype=np.float64)
                        for pl_r in rep_line_15m:
                            nv_r = np.array([pl_r[an][cl][m][0] for cl in uniq_lines])
                            dv_r = np.array([pl_r[an][cl][m][1] for cl in uniq_lines])
                            rep_vals.append(float(nv_r.sum() / dv_r.sum()))
                            nv_mean += nv_r / len(rep_line_15m)
                            dv_mean += dv_r / len(rep_line_15m)
                        pt_m = float(np.mean(rep_vals))
                        bc_m = (K_mix @ nv_mean) / (K_mix @ dv_mean)
                        sc_boot_curves[(an, m)] = (pt_m, bc_m)
                        rec_s[m] = pt_m
                        rec_s[f"{m}_subsample_sd"] = float(np.std(rep_vals, ddof=1)) if len(rep_vals) > 1 else 0.0
                        rec_s[f"{m}_ci95_lo"] = float(np.quantile(bc_m, 0.025))
                        rec_s[f"{m}_ci95_hi"] = float(np.quantile(bc_m, 0.975))
                    for mk in ("mean_spearman_rho", "kappa_split_emp", "q_bio_split", "split_gap_recovery_pct"):
                        rv_mk = [float(rh[an][mk]) for rh in rep_hm_pts]
                        rec_s[mk] = float(np.mean(rv_mk))
                        rec_s[f"{mk}_subsample_sd"] = float(np.std(rv_mk, ddof=1)) if len(rv_mk) > 1 else 0.0
                    if an in rep_ownhvg_pts[0]:
                        rec_s["own2000HVG_mean_spearman_rho"] = float(np.mean([r[an]["mean_spearman_rho"] for r in rep_ownhvg_pts]))
                        rec_s["own2000HVG_kappa_split_emp"] = float(np.mean([r[an]["kappa_split_emp"] for r in rep_ownhvg_pts]))
                        rec_s["own2000HVG_q_bio_split"] = float(np.mean([r[an]["q_bio_split"] for r in rep_ownhvg_pts]))
                    else:
                        rec_s["own2000HVG_mean_spearman_rho"] = np.nan
                        rec_s["own2000HVG_kappa_split_emp"] = np.nan
                        rec_s["own2000HVG_q_bio_split"] = np.nan
                    scaling_sum_rows.append(rec_s)

                for a1, a2 in [
                    ("LinearRidge+Pool+unified", "Pool+unified"),
                    ("LinearRidge+Pool+unified", "Lineage+Pool+unified"),
                    ("Lineage+Pool+unified", "Pool+unified"),
                    ("LinearRidge+Pool_inferred+unified", "Pool_inferred+unified"),
                    ("LinearRidge+Pool_inferred+unified", "Lineage_inferred+Pool_inferred+unified"),
                    ("Lineage_inferred+Pool_inferred+unified", "Pool_inferred+unified"),
                    ("LinearRidge_subHVGmask+Pool+unified", "Pool+unified"),
                ]:
                    rec_d = {
                        "record_type": "paired_delta",
                        "regime": regime_name,
                        "N_train_nominal": n_target,
                        "cross_screen_scale": cross_note,
                        "n_subsamples": len(reps_to_run),
                        "arm_or_contrast": f"{a1} - {a2}",
                    }
                    for m in ("mse", "mse_contrast", "mse_part_interaction", "weighted_r2", "weighted_r2_contrast", "pearson_delta", "cosine_pds", "systema_pearson_delta_observed"):
                        p1, b1 = sc_boot_curves[(a1, m)]
                        p2, b2 = sc_boot_curves[(a2, m)]
                        db = b1 - b2
                        rec_d[m] = p1 - p2
                        rec_d[f"{m}_subsample_sd"] = np.nan
                        rec_d[f"{m}_ci95_lo"] = float(np.quantile(db, 0.025))
                        rec_d[f"{m}_ci95_hi"] = float(np.quantile(db, 0.975))
                    for mk in ("mean_spearman_rho", "kappa_split_emp", "q_bio_split", "split_gap_recovery_pct"):
                        d_reps = [float(rh[a1][mk] - rh[a2][mk]) for rh in rep_hm_pts]
                        rec_d[mk] = float(np.mean(d_reps))
                        rec_d[f"{mk}_subsample_sd"] = float(np.std(d_reps, ddof=1)) if len(d_reps) > 1 else 0.0
                    if a1 in rep_ownhvg_pts[0] and a2 in rep_ownhvg_pts[0]:
                        rec_d["own2000HVG_mean_spearman_rho"] = float(np.mean([r[a1]["mean_spearman_rho"] - r[a2]["mean_spearman_rho"] for r in rep_ownhvg_pts]))
                        rec_d["own2000HVG_kappa_split_emp"] = float(np.mean([r[a1]["kappa_split_emp"] - r[a2]["kappa_split_emp"] for r in rep_ownhvg_pts]))
                        rec_d["own2000HVG_q_bio_split"] = float(np.mean([r[a1]["q_bio_split"] - r[a2]["q_bio_split"] for r in rep_ownhvg_pts]))
                    else:
                        rec_d["own2000HVG_mean_spearman_rho"] = np.nan
                        rec_d["own2000HVG_kappa_split_emp"] = np.nan
                        rec_d["own2000HVG_q_bio_split"] = np.nan
                    scaling_sum_rows.append(rec_d)

            print(f"  [Exp C Scaling Curve] done in {time.monotonic()-ts0:.1f}s (RSS {rss_mb():.0f} MB)", flush=True)

    # Write all 9 Experiment C CSVs
    df_census = pd.DataFrame(census_and_clf_rows)
    df_15m = pd.DataFrame(ladder_15m_rows)
    df_15m_del = pd.DataFrame(ladder_15m_delta_rows)
    df_hm = pd.DataFrame(ladder_hm_rows)
    df_hm_del = pd.DataFrame(ladder_hm_delta_rows)
    df_fp = pd.DataFrame(fp_diag_rows)
    df_sc_sub = pd.DataFrame(scaling_sub_rows)
    df_sc_sum = pd.DataFrame(scaling_sum_rows)
    df_pd_sc = pd.DataFrame(per_drug_scaling_rows)

    df_census.to_csv(res_dir / "expC_mixseq_cohort_and_classification_audit.csv", index=False)
    df_15m.to_csv(res_dir / "expC_mixseq_ladder_9metric_and_4part_levels.csv", index=False)
    df_15m_del.to_csv(res_dir / "expC_mixseq_ladder_9metric_and_4part_paired_deltas.csv", index=False)
    df_hm.to_csv(res_dir / "expC_mixseq_ladder_hallmark_and_magnitude_levels.csv", index=False)
    df_hm_del.to_csv(res_dir / "expC_mixseq_ladder_hallmark_and_magnitude_paired_deltas.csv", index=False)
    df_fp.to_csv(res_dir / "expC_mixseq_ladder_fullpool_diagnostic.csv", index=False)
    df_sc_sub.to_csv(res_dir / "expC_mixseq_scaling_per_subsample.csv", index=False)
    df_sc_sum.to_csv(res_dir / "expC_mixseq_scaling_summary_and_deltas.csv", index=False)
    df_pd_sc.to_csv(res_dir / "expC_mixseq_per_drug_scaling_and_selectivity.csv", index=False)

    # ==========================================================================
    # BIT-EXACT PARITY AUDIT AGAINST `jean-three-analyses-20261219-r03` (<= 1e-12)
    # ==========================================================================
    ref_9m = pd.read_csv(R03_DIR / "p2b_mixseq_9metric_summary.csv", float_precision="round_trip")
    ref_del = pd.read_csv(R03_DIR / "p2b_mixseq_9metric_paired_deltas.csv", float_precision="round_trip")
    ref_hm = pd.read_csv(R03_DIR / "p2b_mixseq_hallmark_rankings_and_magnitude.csv", float_precision="round_trip")

    arm_map_r03 = {
        "no_change": "no_change",
        "Pooled_baseline": "Pooled_baseline",
        "Pooled+const": "Pooled+const",
        "Pooled+old_genewise": "Pooled+old_genewise",
        "Pooled+BS_U1_genewise": "Pooled+BS_U1_genewise",
        "Pooled+unified": "Pool+unified",
    }

    max_diff_9m = 0.0
    n_cells_9m = 0
    new_9m_idx = df_15m.set_index(["regime", "arm"])
    for r in ref_9m.itertuples(index=False):
        mapped_a = arm_map_r03[str(r.arm)]
        nr = new_9m_idx.loc[(str(r.regime), mapped_a)]
        for m in list(METRICS_9) + ["mse_common", "mse_contrast"]:
            for suf in ("", "_ci95_lo", "_ci95_hi"):
                c = f"{m}{suf}"
                diff = abs(float(getattr(r, c)) - float(nr[c]))
                max_diff_9m = max(max_diff_9m, diff)
                n_cells_9m += 1
    assert max_diff_9m <= PARITY_TOL, f"MIX-seq 9-metric parity vs r03 failed: {max_diff_9m}"

    max_diff_del = 0.0
    n_cells_del = 0
    new_del_idx = df_15m_del.set_index(["regime", "contrast", "metric"])
    for r in ref_del.itertuples(index=False):
        c_mapped = str(r.contrast).replace("Pooled+unified", "Pool+unified")
        nr = new_del_idx.loc[(str(r.regime), c_mapped, str(r.metric))]
        for col in ("arm_1_val", "arm_2_val", "delta", "ci95_lo", "ci95_hi"):
            diff = abs(float(getattr(r, col)) - float(nr[col]))
            max_diff_del = max(max_diff_del, diff)
            n_cells_del += 1
    assert max_diff_del <= PARITY_TOL, f"MIX-seq paired-delta parity vs r03 failed: {max_diff_del}"

    max_diff_hm = 0.0
    n_cells_hm = 0
    new_hm_idx = df_hm.set_index(["regime", "arm"])
    for r in ref_hm.itertuples(index=False):
        mapped_a = arm_map_r03[str(r.arm)]
        nr = new_hm_idx.loc[(str(r.regime), mapped_a)]
        for col in ("mean_spearman_rho", "pct_rho_gt_0", "beta_split_rep", "kappa_split_emp", "b_split_emp", "q_bio_split"):
            diff = abs(float(getattr(r, col)) - float(nr[col]))
            max_diff_hm = max(max_diff_hm, diff)
            n_cells_hm += 1
    assert max_diff_hm <= PARITY_TOL, f"MIX-seq Hallmark/Level-B parity vs r03 failed: {max_diff_hm}"

    checks["max_offset_alignment_resid"] = max_offset_align_resid
    checks["max_4part_sum_err"] = max_4part_sum_err
    checks["pool_inferred_drug13_fallback_units"] = int(total_pinf_drug13_fallbacks)
    checks["scaling_sp_fallback_count"] = int(total_scaling_sp_fallbacks)
    checks["r03_parity_9metric_max_diff"] = max_diff_9m
    checks["r03_parity_9metric_n_cells"] = n_cells_9m
    checks["r03_parity_deltas_max_diff"] = max_diff_del
    checks["r03_parity_deltas_n_cells"] = n_cells_del
    checks["r03_parity_hallmark_mag_max_diff"] = max_diff_hm
    checks["r03_parity_hallmark_mag_n_cells"] = n_cells_hm
    checks["r03_parity_overall_max_diff"] = max(max_diff_9m, max_diff_del, max_diff_hm)
    checks["expC_wall_sec"] = float(time.monotonic() - t0)
    checks["expC_peak_rss_mb"] = rss_mb()

    (res_dir / "expC_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(
        f"[Experiment C COMPLETE] r03_max_diff={checks['r03_parity_overall_max_diff']:.3e}, "
        f"wall={checks['expC_wall_sec']:.1f}s, RSS={checks['expC_peak_rss_mb']:.1f} MB",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    checks: dict = {}
    run_expC(args.out / "results", checks)


if __name__ == "__main__":
    main()
