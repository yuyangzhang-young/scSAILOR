#!/usr/bin/env python3
"""Task 1 (Jean Follow-Up): Complete Tahoe-100M Plate-Matched Non-Neural Baseline Comparison.

Produces a complete, unified, bit-exact-verified comparison of:
  - Pooled_baseline   = [b_u + r_unit]_+
  - Plate_baseline    = [b_u + kappa_f * r_plate_unit]_+   (design-aware baseline)
  - Pooled+const      = [A0 + off_const_u]_+
  - Pooled+unified    = [A0 + off_uni_u]_+
  - Plate+unified     = [DA_raw - D.project_ctx(DA_raw - A0) + off_uni_u]_+
      (asserting pre-clip max|D.project_ctx(Q - A0) - off_uni_u| <= 1e-13: zero plate double-counting)
  - Orig:raw, Orig:const, Orig:unified, IR:raw, IR:const, IR:unified (4 models x 3 seeds = 12 fits/fold)
  - Per-architecture {Orig, IR}:unified:{m} for all 4 architectures (3 seeds/fold each)

Covers all four evaluation domains with exact r03 paired bootstrap seeds and bit-exact parity assertions
(<= 1e-12 on every shared point estimate and CI vs jean-three-analyses-20261219-r03):
  1. Gene-level 9-metric suite + mse_common + mse_contrast + 4-part orthogonal MSE
     (D.parts(Xc - T, per_line=True): common, drug, drug_plate, interaction; B=10,000, [20261102, fi]).
  2. R1 Hallmark biological response rankings across all 25 strata x {entry, drug} weighting
     (B=5,000, [20261216, fi], TIE_TOL=1e-12).
  3. Tail risk on all_2009 (B=2,000 first draws, single_fit_12 & four_model_mean; pct_lt_0, pct_lt_m02, p05),
     Test A on 81 cell-division pairs (B=5,000 14-line paired bootstrap, [20261216, fi]),
     and SW480 vs HepG2/C3A (20 Fold-1 contrasts).
  4. Level-B biological response magnitude recovery across all 14 strata x {std, nat} x
     {single_fit_mean, four_model_ensemble / three_seed_ensemble} across all 5 metrics
     (kappa_emp, b_emp, q_bio, split_gap_recovery_pct, mse_xp; B=2,000, [20261219, fi]),
     plus exact telescoping attribution decomposition and executive master comparison table.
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

R03_DIR = WORK / "scsailor-jean-three-analyses-20261219/runs/jean-three-analyses-20261219-r03/results"
T9M_R01 = WORK / "scsailor-tahoe-nine-metrics-20261217/runs/tahoe-nine-metrics-20261217-r01/results"
HRD_R03 = DELIV / "scsailor-hallmark-ranking-20261213/runs/hallmark-ranking-20261213-r03"
TR_REF = DELIV / "scsailor-tahoe-rescore-20261216/reference"
DRUG_META_PATH = WORK / "external-tahoe-drug-metadata-20261110/drug_metadata.parquet"
FIG1A_CSV = WORK / "scSAILOR_WSL_rescore_20261216/fig_preview/Fig_S_mechanism_and_fig1a_source_data_c.csv"

EXPECTED_UO_SHA256 = "48ccfb8c76a0229171cbf17ec5e66ee9239e68070f4130a19a2e8547fe5f28b1"

for _p in (
    REF_THREE_DIR,
    T9M_DIR,
    MS_DIR,
    DELIV / "supp-weighted-r2-20261023",
    DELIV / "fig2-extra-metrics-20261009",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scsailor.resolution import unified_offset as UO
import fast_metrics as FM
import rescore_tahoe_nine_metrics as T9M

FOLDS_TAHOE = ("F1", "F2", "F3")
MODELS_TAHOE = ("Summary-statistics", "DeepSets", "Attention", "State (official)")
SEEDS_STR = ("31002", "31003", "31004")

DET_ARMS = ["Pooled_baseline", "Plate_baseline", "Pooled+const", "Pooled+unified", "Plate+unified"]
MOD_SUB_ARMS = ("raw", "const", "unified")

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
    assert sha == EXPECTED_UO_SHA256, (
        f"unified_offset.py SHA-256 mismatch at {uo_path}: got {sha}, expected {EXPECTED_UO_SHA256}"
    )
    return sha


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


@njit(cache=False)
def _nanquantile_cols(mat: np.ndarray, q: float) -> np.ndarray:
    """Exact linear-interpolation nanquantile along axis=0 matching np.quantile(x[isfinite(x)], q)."""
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
    """Exact weighted between-line cross-plate covariances across all B+1 bootstrap draws (row 0 = point)."""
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
    return {
        "c_rep": c_rep,
        "v_meas": v_meas,
        "c_pred": c_pred,
        "v_pred1p": v_pred1p,
        "mse_xp": mse_xp,
    }


def split_extreme_gaps_boot(
    X: np.ndarray,
    Y: np.ndarray,
    keep: np.ndarray,
    W_boot: np.ndarray,
    k_ext: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-plate split-selected top-k vs bottom-k extreme-line gap across B+1 draws (zero winner's curse)."""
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


def make_attribution_row(
    domain: str,
    metric: str,
    direction: str,
    stratum: str,
    weighting: str,
    basis: str,
    nn_arm: str,
    p_pool: float,
    b_pool: np.ndarray,
    p_plate: float,
    b_plate: np.ndarray,
    p_nn: float,
    b_nn: np.ndarray,
) -> dict:
    """Exact additive telescoping decomposition: Delta_total = Delta_plate + Delta_NN_given_plate."""
    d_tot = float(p_nn - p_pool)
    d_pl = float(p_plate - p_pool)
    d_nn = float(p_nn - p_plate)

    d_tot_b = b_nn - b_pool
    d_pl_b = b_plate - b_pool
    d_nn_b = b_nn - b_plate

    tele_pt_err = abs((d_pl + d_nn) - d_tot)
    fin = np.isfinite(d_tot_b) & np.isfinite(d_pl_b) & np.isfinite(d_nn_b)
    tele_b_err = float(np.max(np.abs((d_pl_b[fin] + d_nn_b[fin]) - d_tot_b[fin]))) if fin.any() else 0.0
    tele_max_err = max(tele_pt_err, tele_b_err)
    assert tele_max_err <= 1e-12, f"Telescoping violation on {metric}/{stratum}/{nn_arm}: {tele_max_err}"

    dt_lo, dt_hi = ci95_from_boot(d_tot_b)
    dp_lo, dp_hi = ci95_from_boot(d_pl_b)
    dn_lo, dn_hi = ci95_from_boot(d_nn_b)

    dt_ex0 = bool(np.isfinite(dt_lo) and (dt_lo > 0.0 or dt_hi < 0.0))
    dp_ex0 = bool(np.isfinite(dp_lo) and (dp_lo > 0.0 or dp_hi < 0.0))
    dn_ex0 = bool(np.isfinite(dn_lo) and (dn_lo > 0.0 or dn_hi < 0.0))

    if abs(d_tot) > 1e-15:
        nn_sh = 100.0 * d_nn / d_tot
        pl_sh = 100.0 * d_pl / d_tot
    else:
        nn_sh = np.nan
        pl_sh = np.nan

    if fin.any() and d_tot > 0.0:
        sign_cons = 100.0 * float(np.mean(d_tot_b[fin] > 0.0))
    elif fin.any() and d_tot < 0.0:
        sign_cons = 100.0 * float(np.mean(d_tot_b[fin] < 0.0))
    else:
        sign_cons = 0.0

    denom_stable = bool(dt_ex0 and (sign_cons >= 99.5))
    suppressed = not denom_stable

    if denom_stable:
        ok_r = fin & (np.abs(d_tot_b) > 1e-15)
        nn_sh_b = 100.0 * d_nn_b[ok_r] / d_tot_b[ok_r]
        pl_sh_b = 100.0 * d_pl_b[ok_r] / d_tot_b[ok_r]
        nn_sh_lo, nn_sh_hi = ci95_from_boot(nn_sh_b)
        pl_sh_lo, pl_sh_hi = ci95_from_boot(pl_sh_b)
    else:
        nn_sh_lo = nn_sh_hi = pl_sh_lo = pl_sh_hi = np.nan

    return {
        "domain": domain,
        "metric": metric,
        "direction": direction,
        "stratum": stratum,
        "weighting": weighting,
        "basis": basis,
        "nn_arm": nn_arm,
        "pooled_val": float(p_pool),
        "plate_val": float(p_plate),
        "nn_val": float(p_nn),
        "Delta_total": d_tot,
        "Delta_total_ci95_lo": dt_lo,
        "Delta_total_ci95_hi": dt_hi,
        "Delta_total_ci95_excludes_0": dt_ex0,
        "Delta_plate": d_pl,
        "Delta_plate_ci95_lo": dp_lo,
        "Delta_plate_ci95_hi": dp_hi,
        "Delta_plate_ci95_excludes_0": dp_ex0,
        "Delta_NN_given_plate": d_nn,
        "Delta_NN_given_plate_ci95_lo": dn_lo,
        "Delta_NN_given_plate_ci95_hi": dn_hi,
        "Delta_NN_given_plate_ci95_excludes_0": dn_ex0,
        "telescoping_max_abs_err": float(tele_max_err),
        "nn_share_pct": float(nn_sh) if np.isfinite(nn_sh) else np.nan,
        "plate_share_pct": float(pl_sh) if np.isfinite(pl_sh) else np.nan,
        "denom_sign_consistency_pct": float(sign_cons),
        "ratio_ci_suppressed_denom_crosses_0": bool(suppressed),
        "nn_share_ci95_lo": nn_sh_lo,
        "nn_share_ci95_hi": nn_sh_hi,
        "plate_share_ci95_lo": pl_sh_lo,
        "plate_share_ci95_hi": pl_sh_hi,
    }


def _check_parity_frame(
    df_new: pd.DataFrame,
    df_ref: pd.DataFrame,
    key_cols: list[str],
    col_map: dict[str, str],
    bool_cols: list[str] | None = None,
    require_all_ref_rows: bool = False,
    label: str = "",
) -> dict:
    """Assert <= PARITY_TOL max absolute difference on every shared row and column vs r03."""
    merged = df_ref.merge(df_new, on=key_cols, how="inner", suffixes=("_ref", "_new"))
    if require_all_ref_rows:
        assert len(merged) == len(df_ref), (
            f"Parity [{label}] missing reference rows: matched {len(merged)} of {len(df_ref)}"
        )
    assert len(merged) > 0, f"Parity [{label}] matched 0 rows!"

    max_diff = 0.0
    worst_col = ""
    n_checked = 0
    for ref_c, new_c in col_map.items():
        c_ref = f"{ref_c}_ref" if ref_c == new_c else ref_c
        c_new = f"{new_c}_new" if ref_c == new_c else new_c
        v_ref = merged[c_ref].to_numpy(dtype=np.float64)
        v_new = merged[c_new].to_numpy(dtype=np.float64)
        fin_ref = np.isfinite(v_ref)
        if np.any(fin_ref):
            assert np.all(np.isfinite(v_new[fin_ref])), (
                f"Parity [{label}] col {ref_c}->{new_c} has NaN where r03 is finite!"
            )
            diff = float(np.max(np.abs(v_new[fin_ref] - v_ref[fin_ref])))
            n_checked += int(fin_ref.sum())
            if diff > max_diff:
                max_diff = diff
                worst_col = f"{ref_c}->{new_c}"

    if bool_cols:
        for bc in bool_cols:
            b_ref = merged[f"{bc}_ref"].astype(bool).to_numpy()
            b_new = merged[f"{bc}_new"].astype(bool).to_numpy()
            assert np.array_equal(b_ref, b_new), f"Parity [{label}] boolean mismatch on {bc}!"

    assert max_diff <= PARITY_TOL, (
        f"Parity FAILED [{label}]: max_diff={max_diff:.3e} on {worst_col} > {PARITY_TOL:.1e}"
    )
    return {
        "n_rows_matched": int(len(merged)),
        "n_rows_ref": int(len(df_ref)),
        "n_values_checked": int(n_checked),
        "max_abs_diff": float(max_diff),
        "worst_col": worst_col,
        "pass_le_1e12": True,
    }


def run_task1(res_dir: Path, checks: dict) -> None:
    t0 = time.monotonic()
    res_dir = Path(res_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== [Task 1] Complete Tahoe-100M Plate-Matched Non-Neural Baseline Comparison ===", flush=True)

    uo_sha = verify_unified_offset_sha256()
    checks["unified_offset_sha256"] = uo_sha
    assert R03_DIR.exists(), f"Missing r03 reference results directory: {R03_DIR}"

    FA, S, grids, RM = T9M.load_canonical_modules()
    import mechanism_suite as MS
    from block_all import bag_means
    from head import offsets, pool_means
    from stage0_heads import target_file
    from outcome_resolution.data import Fold

    ref_t9m = pd.read_csv(T9M_R01 / "main_108_per_fit.csv", dtype={"seed": str}, float_precision="round_trip")
    ref_t9m_idx = ref_t9m.set_index(["fold", "design", "model", "seed", "arm"])
    ref_folds = pd.read_csv(T9M_R01 / "references_per_fold.csv", float_precision="round_trip").set_index(
        ["fold", "reference"]
    )
    ref_fig1a = pd.read_csv(FIG1A_CSV, float_precision="round_trip")

    # Build Set-B (2,087) and all strata masks identically to r03
    sel02 = pd.read_csv(HRD_R03 / "02_ALL_DRUG_PROGRAM_SELECTION.csv")
    ldp = pd.read_csv(TR_REF / "locked_drug_programs.csv")
    dm = pd.read_parquet(DRUG_META_PATH)
    dm["drug_lower"] = dm["drug"].astype(str).str.lower()
    d93 = sel02[["p_code", "drug"]].drop_duplicates().sort_values("p_code").reset_index(drop=True)
    d93["drug_base"] = d93["drug"].map(strip_conc)
    d93["drug_lower"] = d93["drug_base"].str.lower()
    d93 = d93.merge(dm[["drug_lower", "moa-fine"]], on="drug_lower", how="left").rename(
        columns={"moa-fine": "moa_fine"}
    )

    setB = sel02[sel02["in_B"].astype(bool)].copy().reset_index(drop=True)
    keys_2009 = set(
        zip(
            ldp[ldp.selection == "broad"].fold,
            ldp[ldp.selection == "broad"].p_code.astype(int),
            ldp[ldp.selection == "broad"].program,
        )
    )
    keys_433 = set(
        zip(
            ldp[ldp.selection == "strict"].fold,
            ldp[ldp.selection == "strict"].p_code.astype(int),
            ldp[ldp.selection == "strict"].program,
        )
    )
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
    assert E_tot == 2087, f"Expected 2087 Set-B entries, got {E_tot}"
    in2009 = setB["in_2009"].to_numpy(bool)
    assert int(in2009.sum()) == 2009, f"Expected 2009 broad entries, got {int(in2009.sum())}"
    is_div = setB["is_div"].to_numpy(bool)
    div204 = in2009 & is_div
    rs = setB["training_control_response"].to_numpy(np.float64)
    rx = setB["training_control_response_cross_plate"].to_numpy(np.float64)
    ann = setB["moa_fine"].to_numpy(str) != "unclear"
    db = setB["drug_base"].to_numpy(str)

    # All 25 R1 strata (superset of key strata + exact r03 parity)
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

    # Exact 14 part3 magnitude strata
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

    # Arm label registries
    mod_arm_labels = [f"{d}:{a}" for d in ("Orig", "IR") for a in MOD_SUB_ARMS]
    det_rank_labels = DET_ARMS + ["sIB_shared", "sIB_xplate", "Input_bag"]
    per_mod_uni_labels = [f"{d}:unified:{m}" for d in ("Orig", "IR") for m in MODELS_TAHOE]
    boot_rank_names = mod_arm_labels + det_rank_labels + per_mod_uni_labels
    n_rb = len(boot_rank_names)
    n_ma = len(mod_arm_labels)

    # 9-metric per-line storage across F1-F3
    per_line_9m: dict[str, dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]] = {f: {} for f in FOLDS_TAHOE}

    # R1 ranking accumulators (B = 5,000)
    acc_e_sum = np.zeros((n_r1_strata, n_rb, BOOT_R1_B), dtype=np.float64)
    acc_e_cnt = np.zeros((n_r1_strata, n_rb, BOOT_R1_B), dtype=np.float64)
    acc_d_sum = np.zeros((n_r1_strata, n_rb, BOOT_R1_B), dtype=np.float64)
    acc_d_cnt = np.zeros((n_r1_strata, n_rb, BOOT_R1_B), dtype=np.float64)

    pt_rho_mod = np.full((E_tot, n_ma, 4, 3), np.nan, dtype=np.float64)
    pt_t3_mod = np.full((E_tot, n_ma, 4, 3), np.nan, dtype=np.float64)
    pt_b3_mod = np.full((E_tot, n_ma, 4, 3), np.nan, dtype=np.float64)
    pt_cf_mod = np.full((E_tot, n_ma, 4, 3), np.nan, dtype=np.float64)
    pt_det = np.full((E_tot, len(det_rank_labels), 4), np.nan, dtype=np.float64)

    # Tail-risk buffers & accumulators on all_2009 (first TAIL_B = 2,000 draws, exact p05 CIs!)
    tail_arms_sf = ["Orig:raw", "IR:raw", "Orig:unified", "IR:unified"]
    tail_arms_det = ["Pooled+unified", "Plate+unified", "sIB_shared", "sIB_xplate"]
    idx_tail_sf = [mod_arm_labels.index(a) for a in tail_arms_sf]

    tail_lt0_sf = np.zeros((len(tail_arms_sf), TAIL_B), dtype=np.float64)
    tail_lt02_sf = np.zeros((len(tail_arms_sf), TAIL_B), dtype=np.float64)
    tail_cnt_sf = np.zeros((len(tail_arms_sf), TAIL_B), dtype=np.float64)
    tail_lt0_4m = np.zeros((len(tail_arms_sf), TAIL_B), dtype=np.float64)
    tail_lt02_4m = np.zeros((len(tail_arms_sf), TAIL_B), dtype=np.float64)
    tail_cnt_4m = np.zeros((len(tail_arms_sf), TAIL_B), dtype=np.float64)
    tail_lt0_det = np.zeros((len(tail_arms_det), TAIL_B), dtype=np.float64)
    tail_lt02_det = np.zeros((len(tail_arms_det), TAIL_B), dtype=np.float64)
    tail_cnt_det = np.zeros((len(tail_arms_det), TAIL_B), dtype=np.float64)

    pos2009_map = np.full(E_tot, -1, dtype=np.int64)
    pos2009_map[in2009] = np.arange(int(in2009.sum()), dtype=np.int64)
    tail_buf_sf = np.full((len(tail_arms_sf), 2009, 12, TAIL_B), np.nan, dtype=np.float64)
    tail_buf_4m = np.full((len(tail_arms_sf), 2009, TAIL_B), np.nan, dtype=np.float64)
    tail_buf_det = np.full((len(tail_arms_det), 2009, TAIL_B), np.nan, dtype=np.float64)

    # Test A paired bootstrap storage across folds
    ta_arm_names = DET_ARMS + mod_arm_labels + per_mod_uni_labels
    ta_pt_by_fold: dict[str, dict[str, float]] = {f: {} for f in FOLDS_TAHOE}
    ta_boot_by_fold: dict[str, dict[str, np.ndarray]] = {f: {} for f in FOLDS_TAHOE}
    ta_fit_pt_rows = []
    ta_total_pairs = 0

    # SW480 vs HepG2/C3A storage (Fold 1, 20 contrasts)
    sw_diffs_by_arm: dict[str, np.ndarray] = {}
    sw_pairs_meta: list[tuple] = []
    meas_sw_gap = np.nan

    # Level-B Magnitude Recovery accumulators across all 2,087 Set-B entries (B = 2,000 + row 0 point)
    MAG_EVAL_SPECS = DET_ARMS + mod_arm_labels + per_mod_uni_labels
    Bp1 = BOOT_MAG_B + 1
    v_train_entry = np.full(E_tot, np.nan, dtype=np.float64)
    c_rep_all = np.full((E_tot, Bp1), np.nan, dtype=np.float64)
    v_meas_all = np.full((E_tot, Bp1), np.nan, dtype=np.float64)
    gm_split_all = np.full((E_tot, Bp1), np.nan, dtype=np.float64)

    c_pred_sf: dict[str, np.ndarray] = {s: np.full((E_tot, Bp1), np.nan, dtype=np.float64) for s in MAG_EVAL_SPECS}
    v_pred_sf: dict[str, np.ndarray] = {s: np.full((E_tot, Bp1), np.nan, dtype=np.float64) for s in MAG_EVAL_SPECS}
    mse_xp_sf: dict[str, np.ndarray] = {s: np.full((E_tot, Bp1), np.nan, dtype=np.float64) for s in MAG_EVAL_SPECS}
    gp_split_all: dict[str, np.ndarray] = {s: np.full((E_tot, Bp1), np.nan, dtype=np.float64) for s in MAG_EVAL_SPECS}
    v_pred_ens: dict[str, np.ndarray] = {
        s: np.full((E_tot, Bp1), np.nan, dtype=np.float64) for s in (mod_arm_labels + per_mod_uni_labels)
    }

    man_df = pd.read_csv(TR_REF / "fit_manifest.csv", dtype={"seed": str})
    man_df = man_df[man_df["design"].isin(["natural", "input-relative"])].copy()
    rc = RM.F["row_correlation"]

    plate_ridge_correct = 0
    plate_ridge_total = 0
    max_plate_ridge_pred_diff = 0.0
    max_da_proj_resid = 0.0
    max_da_uncal_proj_resid = 0.0
    max_4part_sum_err = 0.0
    uncal_mse_folds: list[float] = []
    uncal_con_folds: list[float] = []
    uncal_r1_rho_2087 = np.full(E_tot, np.nan, dtype=np.float64)
    uncal_cp_2087 = np.full(E_tot, np.nan, dtype=np.float64)
    uncal_vp_2087 = np.full(E_tot, np.nan, dtype=np.float64)
    uncal_gp_2087 = np.full(E_tot, np.nan, dtype=np.float64)
    max_parity_t9m = 0.0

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

        s_fold = S.fold_setup(fold)
        d, D, A0 = s_fold["d"], s_fold["D"], s_fold["A0"].astype(np.float64)
        u = d["u"]
        T = u["truth"].astype(np.float64)
        b_u = d["b"].astype(np.float64)
        C_u = d["C"].astype(np.float64)
        DA_raw = b_u + float(d["kappa"]) * d["r_plate_unit"].astype(np.float64)

        held_keys = sorted(set(u["context"]))
        unit_ctx = pd.Series(np.arange(len(held_keys)), index=held_keys)[u["context"]].to_numpy()
        X_te = np.stack([bags[("heldout", k)] for k in held_keys], axis=0)
        plates_te = np.array([k.split("|")[1] for k in held_keys])

        # Zero-leakage untreated-expression ridge plate inference verification (28/28 per fold -> 84/84)
        pred_pl_ridge = UO.infer_stratum_ridge(X_tr, plates_tr, X_te, penalty=1.0)
        n_ok_pl = int(np.sum(pred_pl_ridge == plates_te))
        plate_ridge_correct += n_ok_pl
        plate_ridge_total += len(plates_te)
        assert n_ok_pl == len(plates_te), f"Plate ridge inference failed on {fold}: {n_ok_pl}/{len(plates_te)}"

        # Fit canonical frozen unified offset estimator (feature_mode="unstd", min_groups_for_global=4)
        refit_hook = UO.make_refit_offset_hook(tgt, par, pcd, pool, order, lines_tr, weights=wt)
        ufit = UO.fit_unified_offset(
            X_tr, Y_tr, lines_tr, plates_tr,
            refit_hook=refit_hook, feature_mode="unstd", min_groups_for_global=4,
        )
        off_uni_ctx = ufit.predict(X_te, strata_te=plates_te)
        off_uni_ctx_inferred = ufit.predict(X_te, infer_stratum="ridge")
        max_plate_ridge_pred_diff = max(
            max_plate_ridge_pred_diff, float(np.max(np.abs(off_uni_ctx_inferred - off_uni_ctx)))
        )
        assert max_plate_ridge_pred_diff == 0.0, f"Inferred plate offset differed: {max_plate_ridge_pred_diff}"
        off_const_ctx = np.stack([ufit.y_means[s] for s in plates_te], axis=0)
        off_uni_u = off_uni_ctx[unit_ctx]
        off_const_u = off_const_ctx[unit_ctx]

        # Program matrices & training cross-plate biological variance v_train_entry across all Set-B entries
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
        gc.collect()

        # Construct deterministic non-neural arms + assert zero plate double-counting on Plate+unified
        DA_rem = DA_raw - D.project_ctx(DA_raw - A0)
        Q_det = {
            "Pooled_baseline": A0,
            "Plate_baseline": DA_raw,
            "Pooled+const": A0 + off_const_u,
            "Pooled+unified": A0 + off_uni_u,
            "Plate+unified": DA_rem + off_uni_u,
        }
        da_proj_resid = float(np.max(np.abs(D.project_ctx(Q_det["Plate+unified"] - A0) - off_uni_u)))
        max_da_proj_resid = max(max_da_proj_resid, da_proj_resid)
        assert da_proj_resid <= 1e-13, f"Plate+unified double-counting guard failed on {fold}: {da_proj_resid}"

        # 9-metric references & truth cache
        r_bar = RM.training_mean_response(fold)
        ref = T9M.build_references(RM, u, C_u, r_bar)
        tcache = FM.prepare_truth_cache(T, ref, u=u)
        mse_da = float(ref_folds.loc[(fold, "design_aware_baseline"), "mse"])

        uv_da_chk = FM.fast_unit_values(DA_raw, u, ref, tcache, rc, RM.A, RM.pds_rows)
        pl_da_chk = RM.per_line(uv_da_chk, u, ref)
        assert abs(RM.point(pl_da_chk["mse"]) - mse_da) <= 1e-12, f"DA_raw mismatch vs references_per_fold on {fold}"

        # Held-out scatter indices & Test A setup
        line_u, plate_u, code_u = d["line"], d["plate"], d["code"]
        lines_all = np.array(sorted(set(line_u)))
        lp = np.searchsorted(lines_all, line_u) * 2 + (plate_u == "plate14")
        rows_of = {int(q): np.flatnonzero(code_u == q) for q in np.unique(code_u)}

        g_cls = S.CLASSES[(S.CLASSES.fold == fold) & (S.CLASSES["class"] == "gating") & S.CLASSES.proliferation]
        covered = MS.NC.calibration_drugs(fold)
        pairs = [
            (int(q), orig_names.index(p))
            for q, p in zip(g_cls.p_code, g_cls.program)
            if p in orig_names and int(q) in covered
        ]
        ta_total_pairs += len(pairs)
        p_rr = np.concatenate([rows_of[q] for q, _ in pairs])
        p_cc = np.concatenate([np.full(len(rows_of[q]), j) for q, j in pairs])
        p_idx = lp[p_rr]
        p_cnt = np.bincount(p_idx, minlength=2 * len(lines_all)).reshape(-1, 2)
        assert np.all(p_cnt > 0), f"Test A zero count on {fold}"
        M_pool = (
            np.bincount(p_idx, weights=((T - C_u) @ W0)[p_rr, p_cc], minlength=2 * len(lines_all)).reshape(-1, 2)
            / p_cnt
        )

        def test_a_line_means(R_W0: np.ndarray) -> np.ndarray:
            return (
                np.bincount(p_idx, weights=R_W0[p_rr, p_cc], minlength=2 * len(lines_all)).reshape(-1, 2) / p_cnt
            )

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

        # Level-B bootstrap weights for this fold (row 0 = ones(14) point, rows 1..2000 = bootstrap)
        C_mag = MS.make_boot_counts(14, BOOT_MAG_B, [BOOT_MAG_SEED, fi])
        W_boot = np.vstack([np.ones((1, 14), dtype=np.float64), C_mag])

        # Measured Level-B moments & split-selected extreme gaps (computed once per fold)
        base_m = entry_moments_boot(np.zeros_like(M_f), M_f, keep_f, W_boot)
        c_rep_all[eids] = base_m["c_rep"]
        v_meas_all[eids] = base_m["v_meas"]
        gm_sp_f, _ = split_extreme_gaps_boot(np.zeros_like(M_f), M_f, keep_f, W_boot)
        gm_split_all[eids] = gm_sp_f

        # SW480 vs HepG2/C3A setup on Fold 1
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
            sw_diffs_by_arm["Measured"] = meas_diffs
            meas_sw_gap = float(np.mean(meas_diffs))

        def eval_sw_diffs(rw0: np.ndarray) -> np.ndarray:
            diffs = np.empty(len(sw_pairs_meta), dtype=np.float64)
            for si_p, (_, _, q_pc, _, j_w0, _) in enumerate(sw_pairs_meta):
                rr = rows_of[q_pc]
                idx = lp[rr]
                with np.errstate(invalid="ignore", divide="ignore"):
                    val = (np.bincount(idx, weights=rw0[rr, j_w0], minlength=28) / np.bincount(idx, minlength=28)).reshape(
                        14, 2
                    )
                diffs[si_p] = 0.5 * (float(val[idx_sw, 0] + val[idx_sw, 1]) - float(val[idx_hg, 0] + val[idx_hg, 1]))
            return diffs

        # Exact per-line common, contrast, and 4-part orthogonal MSE via D.parts(Xc - T, per_line=True)
        w_unit = u["weight"].astype(np.float64)
        idx_l = ref["index"]
        n_l = ref["n"]
        assert np.array_equal(D.line_codes, idx_l), f"D.line_codes != ref['index'] on {fold}"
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
            tot_err = abs(float(part_sum_line.sum()) - float(dp_line["total"].sum()))
            com_err = abs(float(out_p["mse_common"][0].sum() / den_u.sum()) - float(dp_line["common"].sum()))
            con_err = abs(
                float(out_p["mse_contrast"][0].sum() / den_u.sum())
                - float((dp_line["drug"] + dp_line["drug_plate"] + dp_line["interaction"]).sum())
            )
            max_4part_sum_err = max(max_4part_sum_err, sum_err, tot_err, com_err, con_err)
            assert max_4part_sum_err <= 1e-12, f"4-part MSE sum assertion failed: {max_4part_sum_err}"

            out_p["mse_part_common"] = (dp_line["common"].astype(np.float64), den_d)
            out_p["mse_part_drug"] = (dp_line["drug"].astype(np.float64), den_d)
            out_p["mse_part_drug_plate"] = (dp_line["drug_plate"].astype(np.float64), den_d)
            out_p["mse_part_interaction"] = (dp_line["interaction"].astype(np.float64), den_d)
            return out_p

        # ------------------------------------------------------------------
        # 1) Score deterministic non-neural arms
        # ------------------------------------------------------------------
        det_sc_r1 = np.full((Ef, len(DET_ARMS), 14, 2), np.nan, dtype=np.float64)
        ta_pm_det = np.empty((len(DET_ARMS), 14, 2), dtype=np.float64)

        for di_a, aname in enumerate(DET_ARMS):
            Q = Q_det[aname]
            uv = FM.fast_unit_values(Q, u, ref, tcache, rc, RM.A, RM.pds_rows)
            pl = RM.per_line(uv, u, ref)
            Xc = np.maximum(Q, 0.0)
            pl.update(record_mse_parts_per_line(Xc))
            per_line_9m[fold][aname] = pl

            # Cancellation-free program delta (bit-exact with r03 part1 & part3)
            delta_cf = np.maximum(Q - b_u, -b_u)
            rw0 = delta_cf @ W0
            pm_ta = test_a_line_means(rw0)
            ta_pm_det[di_a] = pm_ta
            rho_ta = test_a_rho_from_pm(pm_ta)
            ta_pt_by_fold[fold][aname] = rho_ta
            ta_fit_pt_rows.append({"fold": fold, "design": "non_neural", "model": "None", "seed": "det", "arm": aname, "rho": rho_ta})

            if fold == "F1":
                sw_diffs_by_arm[aname] = eval_sw_diffs(rw0)

            sc_raw = scatter(delta_cf @ Wf)
            # Level-B magnitude moments use UNSNAPPED sc_raw (exact parity with part3_magnitude_recovery.py)
            mom = entry_moments_boot(sc_raw, M_f, keep_f, W_boot)
            c_pred_sf[aname][eids] = mom["c_pred"]
            v_pred_sf[aname][eids] = mom["v_pred1p"]
            mse_xp_sf[aname][eids] = mom["mse_xp"]
            _, gp_sp = split_extreme_gaps_boot(sc_raw, M_f, keep_f, W_boot)
            gp_split_all[aname][eids] = gp_sp

            # R1 rankings use tie-snapped copy (exact parity with part1_nn_incremental.py)
            sc_r1 = sc_raw.copy()
            for p_side in (0, 1):
                for ei in range(Ef):
                    kp = keep_f[ei]
                    v_s = sc_r1[ei, kp, p_side]
                    if len(v_s) > 0 and np.ptp(v_s) <= TIE_TOL * max(1.0, float(np.max(np.abs(v_s)))):
                        sc_r1[ei, kp, p_side] = v_s[0]
            det_sc_r1[:, di_a] = sc_r1
            r_v, t3_v, b3_v, cf_v = FM.r1_point_metrics_batch(sc_r1, M_f, keep_f, 3)
            pt_det[eids, di_a, 0] = r_v
            pt_det[eids, di_a, 1] = t3_v
            pt_det[eids, di_a, 2] = b3_v
            pt_det[eids, di_a, 3] = cf_v

        # Risk R1 diagnostic: uncalibrated kappa = 1.0 Plate_uncal+unified (zero RNG use, zero CSV schema change)
        DA_uncal_raw = b_u + d["r_plate_unit"].astype(np.float64)
        DA_uncal_rem = DA_uncal_raw - D.project_ctx(DA_uncal_raw - A0)
        Q_uncal_uni = DA_uncal_rem + off_uni_u
        da_uncal_resid = float(np.max(np.abs(D.project_ctx(Q_uncal_uni - A0) - off_uni_u)))
        max_da_uncal_proj_resid = max(max_da_uncal_proj_resid, da_uncal_resid)
        assert da_uncal_resid <= 1e-13, f"Plate_uncal+unified double-counting guard failed on {fold}: {da_uncal_resid}"
        Xc_uncal = np.maximum(Q_uncal_uni, 0.0)
        dp_uncal = D.parts(Xc_uncal - T, per_line=False)
        uncal_mse_folds.append(float(dp_uncal["total"]))
        uncal_con_folds.append(float(dp_uncal["total"] - dp_uncal["common"]))
        sc_uncal = scatter(np.maximum(Q_uncal_uni - b_u, -b_u) @ Wf)
        W_pt1 = np.ones((1, 14), dtype=np.float64)
        mom_uncal = entry_moments_boot(sc_uncal, M_f, keep_f, W_pt1)
        uncal_cp_2087[eids] = mom_uncal["c_pred"][:, 0]
        uncal_vp_2087[eids] = mom_uncal["v_pred1p"][:, 0]
        _, gp_uncal = split_extreme_gaps_boot(sc_uncal, M_f, keep_f, W_pt1)
        uncal_gp_2087[eids] = gp_uncal[:, 0]
        sc_uncal_r1 = sc_uncal.copy()
        for p_side in (0, 1):
            for ei in range(Ef):
                kp = keep_f[ei]
                v_s = sc_uncal_r1[ei, kp, p_side]
                if len(v_s) > 0 and np.ptp(v_s) <= TIE_TOL * max(1.0, float(np.max(np.abs(v_s)))):
                    sc_uncal_r1[ei, kp, p_side] = v_s[0]
        r_uncal_v, _, _, _ = FM.r1_point_metrics_batch(sc_uncal_r1, M_f, keep_f, 3)
        uncal_r1_rho_2087[eids] = r_uncal_v
        del DA_uncal_raw, DA_uncal_rem, Q_uncal_uni, Xc_uncal, sc_uncal, sc_uncal_r1

        # sIB_shared, sIB_xplate, Input_bag point metrics
        for ei in range(Ef):
            kp = keep_f[ei]
            eg = int(eids[ei])
            m6, m14 = M_f[ei, kp, 0], M_f[ei, kp, 1]
            m_avg = 0.5 * (m6 + m14)
            ib6, ib14 = P_inp_f[ei, kp, 0], P_inp_f[ei, kp, 1]
            for extra_i, (p6, p14) in enumerate(
                [
                    (sgn_s_f[ei] * ib6, sgn_s_f[ei] * ib14),
                    (sgn_x_f[ei] * ib6, sgn_x_f[ei] * ib14),
                    (ib6, ib14),
                ]
            ):
                pos_d = len(DET_ARMS) + extra_i
                pt_det[eg, pos_d, 0] = 0.5 * (MS.spearman_1d_safe(p6, m14) + MS.spearman_1d_safe(p14, m6))
                pt_det[eg, pos_d, 1] = 0.5 * (
                    MS.topk_precision_tie_safe(p6, m_avg, 3, False)[0]
                    + MS.topk_precision_tie_safe(p14, m_avg, 3, False)[0]
                )
                pt_det[eg, pos_d, 2] = 0.5 * (
                    MS.topk_precision_tie_safe(p6, m_avg, 3, True)[0]
                    + MS.topk_precision_tie_safe(p14, m_avg, 3, True)[0]
                )
                pt_det[eg, pos_d, 3] = MS.concordant_fraction_pair(m6, m14, p6, p14)["concordant_frac"]

        # ------------------------------------------------------------------
        # 2) Score all 24 neural network fits (2 designs x 4 models x 3 seeds)
        # ------------------------------------------------------------------
        P_mod_f = np.full((Ef, n_ma, 4, 3, 14, 2), np.nan, dtype=np.float64)
        ta_pm_mod = np.empty((n_ma, 4, 3, 14, 2), dtype=np.float64)
        ta_pt_mod = np.empty((n_ma, 4, 3), dtype=np.float64)

        grp_cp = {g: np.zeros((Ef, Bp1), dtype=np.float64) for g in mod_arm_labels}
        grp_vp = {g: np.zeros((Ef, Bp1), dtype=np.float64) for g in mod_arm_labels}
        grp_ms = {g: np.zeros((Ef, Bp1), dtype=np.float64) for g in mod_arm_labels}
        grp_sc_sum = {g: np.zeros((Ef, 14, 2), dtype=np.float64) for g in mod_arm_labels}

        pm_cp = {p: np.zeros((Ef, Bp1), dtype=np.float64) for p in per_mod_uni_labels}
        pm_vp = {p: np.zeros((Ef, Bp1), dtype=np.float64) for p in per_mod_uni_labels}
        pm_ms = {p: np.zeros((Ef, Bp1), dtype=np.float64) for p in per_mod_uni_labels}
        pm_sc_sum = {p: np.zeros((Ef, 14, 2), dtype=np.float64) for p in per_mod_uni_labels}

        sw_mod_store: dict[tuple[str, str, str], list[np.ndarray]] = {}

        f_man = man_df[man_df["fold"] == fold].sort_values(["design", "model", "seed"])
        for r in f_man.itertuples(index=False):
            design, model, seed = str(r.design), str(r.model), str(r.seed)
            d_short = "Orig" if design == "natural" else "IR"
            mi = MODELS_TAHOE.index(model)
            si = SEEDS_STR.index(seed)
            P = grids.load(str(WORK / str(r.file_under_scsailor_work)), "outer", u).astype(np.float64)
            base_rem = P - D.project_ctx(P - A0)

            for sub_a in MOD_SUB_ARMS:
                if sub_a == "raw":
                    Q = P
                elif sub_a == "const":
                    Q = base_rem + off_const_u
                else:
                    Q = base_rem + off_uni_u

                uv = FM.fast_unit_values(Q, u, ref, tcache, rc, RM.A, RM.pds_rows)
                pl = RM.per_line(uv, u, ref)
                Xc = np.maximum(Q, 0.0)
                pl.update(record_mse_parts_per_line(Xc))
                per_line_9m[fold][f"{d_short}:{sub_a}:{model}:{seed}"] = pl

                if sub_a == "raw":
                    rrow = ref_t9m_idx.loc[(fold, design, model, seed, "raw_model")]
                    pts_chk = {m: RM.point(pl[m]) for m in T9M.METRICS}
                    max_parity_t9m = max(max_parity_t9m, max(abs(pts_chk[m] - float(rrow[m])) for m in T9M.METRICS))
                    assert max_parity_t9m <= 1e-6, f"Raw fit parity mismatch vs T9M: {max_parity_t9m}"

                delta_b = Xc - b_u
                rw0 = delta_b @ W0
                g_key = f"{d_short}:{sub_a}"
                ma_idx = mod_arm_labels.index(g_key)

                pm_ta = test_a_line_means(rw0)
                ta_pm_mod[ma_idx, mi, si] = pm_ta
                rho_ta = test_a_rho_from_pm(pm_ta)
                ta_pt_mod[ma_idx, mi, si] = rho_ta
                ta_fit_pt_rows.append({"fold": fold, "design": design, "model": model, "seed": seed, "arm": sub_a, "rho": rho_ta})

                if fold == "F1":
                    sw_mod_store.setdefault((d_short, model, sub_a), []).append(eval_sw_diffs(rw0))

                sc_mat = scatter(delta_b @ Wf)
                P_mod_f[:, ma_idx, mi, si] = sc_mat

                r_v, t3_v, b3_v, cf_v = FM.r1_point_metrics_batch(sc_mat, M_f, keep_f, 3)
                pt_rho_mod[eids, ma_idx, mi, si] = r_v
                pt_t3_mod[eids, ma_idx, mi, si] = t3_v
                pt_b3_mod[eids, ma_idx, mi, si] = b3_v
                pt_cf_mod[eids, ma_idx, mi, si] = cf_v

                mom = entry_moments_boot(sc_mat, M_f, keep_f, W_boot)
                grp_cp[g_key] += mom["c_pred"] / 12.0
                grp_vp[g_key] += mom["v_pred1p"] / 12.0
                grp_ms[g_key] += mom["mse_xp"] / 12.0
                grp_sc_sum[g_key] += sc_mat / 12.0

                if sub_a == "unified":
                    p_key = f"{d_short}:unified:{model}"
                    pm_cp[p_key] += mom["c_pred"] / 3.0
                    pm_vp[p_key] += mom["v_pred1p"] / 3.0
                    pm_ms[p_key] += mom["mse_xp"] / 3.0
                    pm_sc_sum[p_key] += sc_mat / 3.0

                del Xc, delta_b
            del P, base_rem

        # Finalize fold Level-B single-fit & ensemble accumulators
        for g_key in mod_arm_labels:
            c_pred_sf[g_key][eids] = grp_cp[g_key]
            v_pred_sf[g_key][eids] = grp_vp[g_key]
            mse_xp_sf[g_key][eids] = grp_ms[g_key]
            sc_ens = grp_sc_sum[g_key]
            mom_ens = entry_moments_boot(sc_ens, M_f, keep_f, W_boot)
            v_pred_ens[g_key][eids] = mom_ens["v_pred1p"]
            _, gp_sp = split_extreme_gaps_boot(sc_ens, M_f, keep_f, W_boot)
            gp_split_all[g_key][eids] = gp_sp

        for p_key in per_mod_uni_labels:
            c_pred_sf[p_key][eids] = pm_cp[p_key]
            v_pred_sf[p_key][eids] = pm_vp[p_key]
            mse_xp_sf[p_key][eids] = pm_ms[p_key]
            sc_pm_ens = pm_sc_sum[p_key]
            mom_pm_ens = entry_moments_boot(sc_pm_ens, M_f, keep_f, W_boot)
            v_pred_ens[p_key][eids] = mom_pm_ens["v_pred1p"]
            _, gp_sp = split_extreme_gaps_boot(sc_pm_ens, M_f, keep_f, W_boot)
            gp_split_all[p_key][eids] = gp_sp

        # Finalize SW480 Fold-1 arm contrast vectors
        if fold == "F1":
            for d_s in ("Orig", "IR"):
                for sub_a in MOD_SUB_ARMS:
                    per_m_diffs = []
                    for m in MODELS_TAHOE:
                        md = np.mean(sw_mod_store[(d_s, m, sub_a)], axis=0)
                        per_m_diffs.append(md)
                        if sub_a == "unified":
                            sw_diffs_by_arm[f"{d_s}:unified:{m}"] = md
                    sw_diffs_by_arm[f"{d_s}:{sub_a}"] = np.mean(per_m_diffs, axis=0)

        # ------------------------------------------------------------------
        # 3) R1 Rankings + Tail-Risk + Test A Paired 14-Line Bootstrap (B=5,000)
        # ------------------------------------------------------------------
        Cf = MS.make_boot_counts(14, BOOT_R1_B, [BOOT_R1_SEED, fi])

        # 3a) Test A paired 14-line bootstrap (B = 5,000)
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

        n_mod_rows = n_ma * 12
        X6_ta = np.vstack([ta_pm_mod[:, :, :, :, 0].reshape(n_mod_rows, 14), ta_pm_det[:, :, 0]])
        X14_ta = np.vstack([ta_pm_mod[:, :, :, :, 1].reshape(n_mod_rows, 14), ta_pm_det[:, :, 1]])
        r6_ta = fast_spearman_vs_y_tol(X6_ta, dy14_ta, vy14_ta, keep_ta, Cf, w1_ta, tot_ta, vx_nt_ta)
        r14_ta = fast_spearman_vs_y_tol(X14_ta, dy6_ta, vy6_ta, keep_ta, Cf, w1_ta, tot_ta, vx_nt_ta)
        rxp_ta = 0.5 * (r6_ta + r14_ta)

        mod_ta_b = rxp_ta[:, :n_mod_rows].reshape(BOOT_R1_B, n_ma, 4, 3)
        for ma_i, g_key in enumerate(mod_arm_labels):
            ta_pt_by_fold[fold][g_key] = float(np.mean(ta_pt_mod[ma_i]))
            m12_ta = mod_ta_b[:, ma_i].reshape(BOOT_R1_B, 12)
            fm = np.isfinite(m12_ta)
            cnt = fm.sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                ta_boot_by_fold[fold][g_key] = np.where(cnt > 0, np.where(fm, m12_ta, 0.0).sum(axis=1) / cnt, np.nan)
        for d_s in ("Orig", "IR"):
            ma_i = mod_arm_labels.index(f"{d_s}:unified")
            for mi, m in enumerate(MODELS_TAHOE):
                p_key = f"{d_s}:unified:{m}"
                ta_pt_by_fold[fold][p_key] = float(np.mean(ta_pt_mod[ma_i, mi]))
                m3_ta = mod_ta_b[:, ma_i, mi, :]
                fm = np.isfinite(m3_ta)
                cnt = fm.sum(axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    ta_boot_by_fold[fold][p_key] = np.where(cnt > 0, np.where(fm, m3_ta, 0.0).sum(axis=1) / cnt, np.nan)
        for di_a, aname in enumerate(DET_ARMS):
            ta_boot_by_fold[fold][aname] = rxp_ta[:, n_mod_rows + di_a]

        # 3b) R1 Hallmark rankings + Tail-risk paired 14-line bootstrap
        We_f = w_entry_gl[:, eids]
        Wd_f = w_drug_gl[:, eids]
        in2009_f = in2009[eids]
        idx_ou = mod_arm_labels.index("Orig:unified")
        idx_iu = mod_arm_labels.index("IR:unified")
        idx_puni_det = DET_ARMS.index("Pooled+unified")
        idx_pluni_det = DET_ARMS.index("Plate+unified")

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
                dy6 = Cf @ Sm6
                dy14 = Cf @ Sm14
                vy6 = np.sum(w1 * dy6 * dy6, axis=1)
                vy14 = np.sum(w1 * dy14 * dy14, axis=1)

                X6 = np.vstack(
                    [
                        P_mod_f[ei, :, :, :, :, 0].reshape(n_mod_rows, 14),
                        det_sc_r1[ei, :, :, 0],
                        P_inp_f[ei, :, 0][None, :],
                        -P_inp_f[ei, :, 0][None, :],
                    ]
                )
                X14 = np.vstack(
                    [
                        P_mod_f[ei, :, :, :, :, 1].reshape(n_mod_rows, 14),
                        det_sc_r1[ei, :, :, 1],
                        P_inp_f[ei, :, 1][None, :],
                        -P_inp_f[ei, :, 1][None, :],
                    ]
                )
                r6 = fast_spearman_vs_y_tol(X6, dy14, vy14, kp, Cf, w1, tot, vx_nt)
                r14 = fast_spearman_vs_y_tol(X14, dy6, vy6, kp, Cf, w1, tot, vx_nt)
                rxp = 0.5 * (r6 + r14)

                mod_all = rxp[:, :n_mod_rows].reshape(BOOT_R1_B, n_ma, 4, 3)
                mod_12 = mod_all.reshape(BOOT_R1_B, n_ma, 12)
                fm12 = np.isfinite(mod_12)
                c12 = fm12.sum(axis=2)
                with np.errstate(invalid="ignore", divide="ignore"):
                    mm12 = np.where(c12 > 0, np.where(fm12, mod_12, 0.0).sum(axis=2) / c12, np.nan)

                pm_sub = np.concatenate([mod_all[:, idx_ou], mod_all[:, idx_iu]], axis=1)
                fm3 = np.isfinite(pm_sub)
                c3 = fm3.sum(axis=2)
                with np.errstate(invalid="ignore", divide="ignore"):
                    mm_pm = np.where(c3 > 0, np.where(fm3, pm_sub, 0.0).sum(axis=2) / c3, np.nan)

                det_part = rxp[:, n_mod_rows : n_mod_rows + len(DET_ARMS)]
                pos_ib = n_mod_rows + len(DET_ARMS)
                neg_ib = pos_ib + 1
                col_s = pos_ib if sgn_s_f[ei] > 0 else neg_ib
                col_x = pos_ib if sgn_x_f[ei] > 0 else neg_ib
                all_m = np.column_stack([mm12, det_part, rxp[:, col_s], rxp[:, col_x], rxp[:, pos_ib], mm_pm]).T
                ok = np.isfinite(all_m)
                bv[loc] = np.where(ok, all_m, 0.0)
                bf[loc] = ok.astype(np.float64)

                if in2009_f[ei]:
                    p2k = int(pos2009_map[eids[ei]])
                    sf_sub = mod_12[:TAIL_B, idx_tail_sf, :]  # (TAIL_B, 4, 12)
                    f_sf = np.isfinite(sf_sub)
                    tail_lt0_sf += np.sum(f_sf & (sf_sub < 0.0), axis=2).T
                    tail_lt02_sf += np.sum(f_sf & (sf_sub < -0.2), axis=2).T
                    tail_cnt_sf += np.sum(f_sf, axis=2).T
                    tail_buf_sf[:, p2k, :, :] = sf_sub.transpose(1, 2, 0)

                    m4_sub = mm12[:TAIL_B, idx_tail_sf]  # (TAIL_B, 4)
                    f_m4 = np.isfinite(m4_sub)
                    tail_lt0_4m += (f_m4 & (m4_sub < 0.0)).T.astype(np.float64)
                    tail_lt02_4m += (f_m4 & (m4_sub < -0.2)).T.astype(np.float64)
                    tail_cnt_4m += f_m4.T.astype(np.float64)
                    tail_buf_4m[:, p2k, :] = m4_sub.T

                    det_t = np.column_stack(
                        [
                            det_part[:TAIL_B, idx_puni_det],
                            det_part[:TAIL_B, idx_pluni_det],
                            rxp[:TAIL_B, col_s],
                            rxp[:TAIL_B, col_x],
                        ]
                    )
                    f_dt = np.isfinite(det_t)
                    tail_lt0_det += (f_dt & (det_t < 0.0)).T.astype(np.float64)
                    tail_lt02_det += (f_dt & (det_t < -0.2)).T.astype(np.float64)
                    tail_cnt_det += f_dt.T.astype(np.float64)
                    tail_buf_det[:, p2k, :] = det_t.T

            acc_e_sum += np.einsum("se,eab->sab", We_f[:, c0:c1], bv)
            acc_e_cnt += np.einsum("se,eab->sab", We_f[:, c0:c1], bf)
            acc_d_sum += np.einsum("se,eab->sab", Wd_f[:, c0:c1], bv)
            acc_d_cnt += np.einsum("se,eab->sab", Wd_f[:, c0:c1], bf)

        print(f"  [Task 1 Tahoe {fold}] done in {time.monotonic()-tf:.1f}s (RSS {rss_mb():.0f} MB)", flush=True)
        del P_mod_f, det_sc_r1, grp_cp, grp_vp, grp_ms, grp_sc_sum, pm_cp, pm_vp, pm_ms, pm_sc_sum
        trim_mem()

    assert plate_ridge_correct == 84 and plate_ridge_total == 84, (
        f"Expected 84/84 ridge plate accuracy, got {plate_ridge_correct}/{plate_ridge_total}"
    )
    assert ta_total_pairs == 81, f"Expected 81 Test A cell-division pairs across F1-F3, got {ta_total_pairs}"

    # ==========================================================================
    # DOMAIN 1: 9-METRICS + COMMON/CONTRAST + 4-PART ORTHOGONAL MSE (B = 10,000)
    # ==========================================================================
    K_f = {
        fold: np.stack(
            [
                np.bincount(p, minlength=14)
                for p in np.random.default_rng(np.random.SeedSequence([BOOT_9M_SEED, fi])).integers(
                    0, 14, size=(BOOT_9M_B, 14)
                )
            ]
        ).astype(np.float64)
        for fi, fold in enumerate(FOLDS_TAHOE)
    }

    FOUR_PART_COLS = ["mse_part_common", "mse_part_drug", "mse_part_drug_plate", "mse_part_interaction"]
    ALL_M9_COLS = list(T9M.METRICS) + ["mse_common", "mse_contrast"] + FOUR_PART_COLS
    MSE_METRIC_SET = {"mse", "mse_common", "mse_contrast"} | set(FOUR_PART_COLS)

    def boot_curve_9m(fold: str, arm_spec: str, metric: str) -> tuple[float, np.ndarray]:
        Kf = K_f[fold]
        if arm_spec in DET_ARMS:
            num, den = per_line_9m[fold][arm_spec][metric]
            return float(num.sum() / den.sum()), (Kf @ num) / (Kf @ den)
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

    mse_da_3f = float(np.mean([float(ref_folds.loc[(f, "design_aware_baseline"), "mse"]) for f in FOLDS_TAHOE]))
    mse_pl_3f = float(np.mean([float(ref_folds.loc[(f, "plain_baseline"), "mse"]) for f in FOLDS_TAHOE]))

    eval_specs_9m = DET_ARMS + mod_arm_labels + per_mod_uni_labels
    level_9m_rows = []
    curves_9m: dict[tuple[str, str], tuple[float, np.ndarray]] = {}
    for spec in eval_specs_9m:
        row = {"arm_spec": spec}
        for m in ALL_M9_COLS:
            f_pts, f_bs = zip(*(boot_curve_9m(f, spec, m) for f in FOLDS_TAHOE))
            pt_3f = float(np.mean(f_pts))
            b_3f = np.mean(f_bs, axis=0)
            curves_9m[(spec, m)] = (pt_3f, b_3f)
            row[m] = pt_3f
            row[f"{m}_ci95_lo"] = float(np.quantile(b_3f, 0.025))
            row[f"{m}_ci95_hi"] = float(np.quantile(b_3f, 0.975))
        # Verify exact 3-fold 4-part orthogonal sum
        s4 = row["mse_part_common"] + row["mse_part_drug"] + row["mse_part_drug_plate"] + row["mse_part_interaction"]
        err_3f = abs(s4 - row["mse"])
        max_4part_sum_err = max(max_4part_sum_err, err_3f)
        assert err_3f <= 1e-12, f"3-fold 4-part MSE sum error on {spec}: {err_3f}"

        row["mse_pct_da"] = 100.0 * row["mse"] / mse_da_3f
        row["mse_pct_plain"] = 100.0 * row["mse"] / mse_pl_3f
        row["common_pct_da"] = 100.0 * row["mse_common"] / mse_da_3f
        row["contrast_pct_da"] = 100.0 * row["mse_contrast"] / mse_da_3f
        row["part_drug_pct_da"] = 100.0 * row["mse_part_drug"] / mse_da_3f
        row["part_drug_plate_pct_da"] = 100.0 * row["mse_part_drug_plate"] / mse_da_3f
        row["part_interaction_pct_da"] = 100.0 * row["mse_part_interaction"] / mse_da_3f
        level_9m_rows.append(row)

    df_9m_levels = pd.DataFrame(level_9m_rows)
    df_9m_levels.to_csv(res_dir / "t1_tahoe_9metric_levels.csv", index=False)

    contrast_pairs_9m = (
        [
            ("Plate+unified", "Pooled+unified"),
            ("Orig:unified", "Pooled+unified"),
            ("IR:unified", "Pooled+unified"),
            ("Orig:unified", "Plate+unified"),
            ("IR:unified", "Plate+unified"),
            ("IR:unified", "Orig:unified"),
            ("Plate_baseline", "Pooled_baseline"),
            ("Orig:const", "Pooled+const"),
            ("IR:const", "Pooled+const"),
        ]
        + [(f"Orig:unified:{m}", "Pooled+unified") for m in MODELS_TAHOE]
        + [(f"Orig:unified:{m}", "Plate+unified") for m in MODELS_TAHOE]
        + [(f"IR:unified:{m}", "Pooled+unified") for m in MODELS_TAHOE]
        + [(f"IR:unified:{m}", "Plate+unified") for m in MODELS_TAHOE]
    )

    delta_9m_rows = []
    for a1, a2 in contrast_pairs_9m:
        for m in ALL_M9_COLS:
            p1, b1 = curves_9m[(a1, m)]
            p2, b2 = curves_9m[(a2, m)]
            d_pt = p1 - p2
            d_b = b1 - b2
            lo = float(np.quantile(d_b, 0.025))
            hi = float(np.quantile(d_b, 0.975))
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
                "delta_pp_of_plate_base": np.nan,
                "ci95_lo_pp_of_plate_base": np.nan,
                "ci95_hi_pp_of_plate_base": np.nan,
                "delta_pp_of_plain": np.nan,
                "direct_pct_vs_arm2": np.nan,
                "direct_pct_ci95_lo": np.nan,
                "direct_pct_ci95_hi": np.nan,
                "ci95_excludes_0": bool(lo > 0.0 or hi < 0.0),
            }
            if m in MSE_METRIC_SET:
                rec["delta_pp_of_plate_base"] = 100.0 * d_pt / mse_da_3f
                rec["ci95_lo_pp_of_plate_base"] = float(np.quantile(100.0 * d_b / mse_da_3f, 0.025))
                rec["ci95_hi_pp_of_plate_base"] = float(np.quantile(100.0 * d_b / mse_da_3f, 0.975))
                rec["delta_pp_of_plain"] = 100.0 * d_pt / mse_pl_3f
                if m == "mse" or (p2 > 1e-12 and bool(np.all(b2 > 1e-12))):
                    dr_b = 100.0 * (b1 - b2) / b2
                    rec["direct_pct_vs_arm2"] = 100.0 * d_pt / p2
                    rec["direct_pct_ci95_lo"] = float(np.quantile(dr_b, 0.025))
                    rec["direct_pct_ci95_hi"] = float(np.quantile(dr_b, 0.975))
            delta_9m_rows.append(rec)

    df_9m_deltas = pd.DataFrame(delta_9m_rows)
    df_9m_deltas.to_csv(res_dir / "t1_tahoe_9metric_paired_deltas.csv", index=False)

    # ==========================================================================
    # DOMAIN 2: R1 HALLMARK RANKINGS (25 STRATA x {ENTRY, DRUG}, B = 5,000)
    # ==========================================================================
    with np.errstate(invalid="ignore", divide="ignore"):
        boot_e = np.where(acc_e_cnt > 0, acc_e_sum / acc_e_cnt, np.nan)
        boot_d = np.where(acc_d_cnt > 0, acc_d_sum / acc_d_cnt, np.nan)

    pt_rho_all = np.full((E_tot, n_rb), np.nan, dtype=np.float64)
    pt_t3_all = np.full((E_tot, n_rb), np.nan, dtype=np.float64)
    pt_b3_all = np.full((E_tot, n_rb), np.nan, dtype=np.float64)
    pt_cf_all = np.full((E_tot, n_rb), np.nan, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pt_rho_all[:, :n_ma] = np.nanmean(pt_rho_mod.reshape(E_tot, n_ma, 12), axis=2)
        pt_t3_all[:, :n_ma] = np.nanmean(pt_t3_mod.reshape(E_tot, n_ma, 12), axis=2)
        pt_b3_all[:, :n_ma] = np.nanmean(pt_b3_mod.reshape(E_tot, n_ma, 12), axis=2)
        pt_cf_all[:, :n_ma] = np.nanmean(pt_cf_mod.reshape(E_tot, n_ma, 12), axis=2)
        off_d = n_ma
        nd = len(det_rank_labels)
        pt_rho_all[:, off_d : off_d + nd] = pt_det[:, :, 0]
        pt_t3_all[:, off_d : off_d + nd] = pt_det[:, :, 1]
        pt_b3_all[:, off_d : off_d + nd] = pt_det[:, :, 2]
        pt_cf_all[:, off_d : off_d + nd] = pt_det[:, :, 3]
        off_pm = off_d + nd
        for di_u, d_s in enumerate(("Orig", "IR")):
            ma_i = mod_arm_labels.index(f"{d_s}:unified")
            for mi in range(4):
                col = off_pm + di_u * 4 + mi
                pt_rho_all[:, col] = np.nanmean(pt_rho_mod[:, ma_i, mi, :], axis=1)
                pt_t3_all[:, col] = np.nanmean(pt_t3_mod[:, ma_i, mi, :], axis=1)
                pt_b3_all[:, col] = np.nanmean(pt_b3_mod[:, ma_i, mi, :], axis=1)
                pt_cf_all[:, col] = np.nanmean(pt_cf_mod[:, ma_i, mi, :], axis=1)

    nan_counts = {
        a: int(np.sum(~np.isfinite(pt_rho_all[in2009, boot_rank_names.index(a)])))
        for a in ("Pooled_baseline", "Plate_baseline", "Pooled+unified", "Plate+unified", "Orig:unified", "IR:unified")
    }
    assert nan_counts["Pooled+unified"] == 0 and nan_counts["Plate+unified"] == 0
    assert nan_counts["Orig:unified"] == 0 and nan_counts["IR:unified"] == 0

    r1_pairs = (
        [
            ("Plate+unified", "Pooled+unified"),
            ("IR:unified", "Plate+unified"),
            ("Orig:unified", "Plate+unified"),
            ("IR:unified", "Pooled+unified"),
            ("Orig:unified", "Pooled+unified"),
            ("IR:unified", "Orig:unified"),
            ("Pooled+unified", "sIB_shared"),
            ("Pooled+unified", "sIB_xplate"),
            ("Plate+unified", "sIB_shared"),
            ("Plate+unified", "sIB_xplate"),
            ("IR:raw", "Pooled+unified"),
            ("IR:raw", "Plate+unified"),
        ]
        + [(f"Orig:unified:{m}", "Pooled+unified") for m in MODELS_TAHOE]
        + [(f"Orig:unified:{m}", "Plate+unified") for m in MODELS_TAHOE]
        + [(f"IR:unified:{m}", "Pooled+unified") for m in MODELS_TAHOE]
        + [(f"IR:unified:{m}", "Plate+unified") for m in MODELS_TAHOE]
    )

    r1_level_rows = []
    r1_delta_rows = []
    r1_curves: dict[tuple[str, str, str], tuple[float, np.ndarray]] = {}

    for si, (sname, mk) in enumerate(r1_strata):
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
                r1_curves[(sname, wt_name, aname)] = (rho_pt, bv_a)
                r1_level_rows.append(
                    {
                        "stratum": sname,
                        "n_entries": n_ent,
                        "weighting": wt_name,
                        "arm": aname,
                        "n_finite": int(ok.sum()),
                        "rho": rho_pt,
                        "rho_ci95_lo": float(np.quantile(fb, 0.025)) if len(fb) else np.nan,
                        "rho_ci95_hi": float(np.quantile(fb, 0.975)) if len(fb) else np.nan,
                        "top3": t3_pt,
                        "bot3": b3_pt,
                        "concordant": cf_pt,
                    }
                )
            for a1, a2 in r1_pairs:
                i1, i2 = boot_rank_names.index(a1), boot_rank_names.index(a2)
                pok = mk & np.isfinite(pt_rho_all[:, i1]) & np.isfinite(pt_rho_all[:, i2])
                ws = float(w_vec[pok].sum())
                p1_j = float((w_vec[pok] @ pt_rho_all[pok, i1]) / ws) if ws > 0 else np.nan
                p2_j = float((w_vec[pok] @ pt_rho_all[pok, i2]) / ws) if ws > 0 else np.nan
                d_pt = float((w_vec[pok] @ (pt_rho_all[pok, i1] - pt_rho_all[pok, i2])) / ws) if ws > 0 else np.nan
                db_v = boot_arr[i1] - boot_arr[i2]
                fdb = db_v[np.isfinite(db_v)]
                lo = float(np.quantile(fdb, 0.025)) if len(fdb) else np.nan
                hi = float(np.quantile(fdb, 0.975)) if len(fdb) else np.nan
                r1_delta_rows.append(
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

    df_r1_levels = pd.DataFrame(r1_level_rows)
    df_r1_deltas = pd.DataFrame(r1_delta_rows)
    df_r1_levels.to_csv(res_dir / "t1_tahoe_rankings_levels.csv", index=False)
    df_r1_deltas.to_csv(res_dir / "t1_tahoe_rankings_paired_deltas.csv", index=False)

    # ==========================================================================
    # DOMAIN 3: TAIL RISK (B=2,000), TEST A (B=5,000), SW480 vs HepG2/C3A
    # ==========================================================================
    b_lt0_sf_pct = 100.0 * tail_lt0_sf / np.maximum(tail_cnt_sf, 1.0)
    b_lt02_sf_pct = 100.0 * tail_lt02_sf / np.maximum(tail_cnt_sf, 1.0)
    b_lt0_4m_pct = 100.0 * tail_lt0_4m / np.maximum(tail_cnt_4m, 1.0)
    b_lt02_4m_pct = 100.0 * tail_lt02_4m / np.maximum(tail_cnt_4m, 1.0)
    b_lt0_dt_pct = 100.0 * tail_lt0_det / np.maximum(tail_cnt_det, 1.0)
    b_lt02_dt_pct = 100.0 * tail_lt02_det / np.maximum(tail_cnt_det, 1.0)

    b_p05_sf = np.empty((len(tail_arms_sf), TAIL_B), dtype=np.float64)
    b_p05_4m = np.empty((len(tail_arms_sf), TAIL_B), dtype=np.float64)
    b_p05_dt = np.empty((len(tail_arms_det), TAIL_B), dtype=np.float64)
    for k in range(len(tail_arms_sf)):
        b_p05_sf[k] = _nanquantile_cols(tail_buf_sf[k].reshape(2009 * 12, TAIL_B), 0.05)
        b_p05_4m[k] = _nanquantile_cols(tail_buf_4m[k], 0.05)
    for k in range(len(tail_arms_det)):
        b_p05_dt[k] = _nanquantile_cols(tail_buf_det[k], 0.05)
    del tail_buf_sf, tail_buf_4m, tail_buf_det
    trim_mem()

    # Build tail point & bootstrap curves dict: tail_curves[(level_tag, arm, metric)] = (pt, boot_2000, n_obs)
    tail_curves: dict[tuple[str, str, str], tuple[float, np.ndarray, int]] = {}
    for k, aname in enumerate(tail_arms_sf):
        mi_a = mod_arm_labels.index(aname)
        sf_vals = pt_rho_mod[in2009, mi_a].reshape(-1)
        sf_fin = sf_vals[np.isfinite(sf_vals)]
        m4_vals = pt_rho_all[in2009, boot_rank_names.index(aname)]
        m4_fin = m4_vals[np.isfinite(m4_vals)]
        tail_curves[("single_fit_12", aname, "pct_lt_0")] = (100.0 * float(np.mean(sf_fin < 0.0)), b_lt0_sf_pct[k], len(sf_fin))
        tail_curves[("single_fit_12", aname, "pct_lt_m02")] = (100.0 * float(np.mean(sf_fin < -0.2)), b_lt02_sf_pct[k], len(sf_fin))
        tail_curves[("single_fit_12", aname, "p05")] = (float(np.quantile(sf_fin, 0.05)), b_p05_sf[k], len(sf_fin))
        tail_curves[("four_model_mean", aname, "pct_lt_0")] = (100.0 * float(np.mean(m4_fin < 0.0)), b_lt0_4m_pct[k], len(m4_fin))
        tail_curves[("four_model_mean", aname, "pct_lt_m02")] = (100.0 * float(np.mean(m4_fin < -0.2)), b_lt02_4m_pct[k], len(m4_fin))
        tail_curves[("four_model_mean", aname, "p05")] = (float(np.quantile(m4_fin, 0.05)), b_p05_4m[k], len(m4_fin))

    for k, aname in enumerate(tail_arms_det):
        dt_vals = pt_rho_all[in2009, boot_rank_names.index(aname)]
        dt_fin = dt_vals[np.isfinite(dt_vals)]
        tail_curves[("deterministic_1", aname, "pct_lt_0")] = (100.0 * float(np.mean(dt_fin < 0.0)), b_lt0_dt_pct[k], len(dt_fin))
        tail_curves[("deterministic_1", aname, "pct_lt_m02")] = (100.0 * float(np.mean(dt_fin < -0.2)), b_lt02_dt_pct[k], len(dt_fin))
        tail_curves[("deterministic_1", aname, "p05")] = (float(np.quantile(dt_fin, 0.05)), b_p05_dt[k], len(dt_fin))

    tail_ta_sw_rows = []
    # 3.1 Tail-risk levels
    for lvl_tag, arms_list in (
        ("deterministic_1", tail_arms_det),
        ("single_fit_12", tail_arms_sf),
        ("four_model_mean", tail_arms_sf),
    ):
        for aname in arms_list:
            for met in ("pct_lt_0", "pct_lt_m02", "p05"):
                pt_v, b_v, n_ob = tail_curves[(lvl_tag, aname, met)]
                lo, hi = ci95_from_boot(b_v)
                tail_ta_sw_rows.append(
                    {
                        "section": "tail_risk",
                        "record_type": "level",
                        "level": lvl_tag,
                        "arm_or_contrast": aname,
                        "arm_1": aname,
                        "arm_2": "",
                        "metric": met,
                        "n_obs": n_ob,
                        "value": pt_v,
                        "ci95_lo": lo,
                        "ci95_hi": hi,
                        "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                        "arm_1_val": pt_v,
                        "arm_2_val": np.nan,
                        "notes": "all_2009_B2000",
                    }
                )

    # 3.2 Tail-risk paired deltas
    tail_paired_specs = [
        ("deterministic_1", "Plate+unified", "deterministic_1", "Pooled+unified", "deterministic_1"),
        ("single_fit_12", "IR:unified", "deterministic_1", "Plate+unified", "single_fit_12"),
        ("four_model_mean", "IR:unified", "deterministic_1", "Plate+unified", "four_model_mean"),
        ("single_fit_12", "Orig:unified", "deterministic_1", "Plate+unified", "single_fit_12"),
        ("four_model_mean", "Orig:unified", "deterministic_1", "Plate+unified", "four_model_mean"),
        ("single_fit_12", "IR:unified", "deterministic_1", "Pooled+unified", "single_fit_12"),
        ("four_model_mean", "IR:unified", "deterministic_1", "Pooled+unified", "four_model_mean"),
        ("single_fit_12", "Orig:unified", "deterministic_1", "Pooled+unified", "single_fit_12"),
        ("four_model_mean", "Orig:unified", "deterministic_1", "Pooled+unified", "four_model_mean"),
        ("single_fit_12", "IR:raw", "deterministic_1", "Pooled+unified", "single_fit_12"),
        ("four_model_mean", "IR:raw", "deterministic_1", "Pooled+unified", "four_model_mean"),
        ("single_fit_12", "Orig:raw", "deterministic_1", "Pooled+unified", "single_fit_12"),
        ("four_model_mean", "Orig:raw", "deterministic_1", "Pooled+unified", "four_model_mean"),
        ("single_fit_12", "IR:raw", "deterministic_1", "Plate+unified", "single_fit_12"),
        ("four_model_mean", "IR:raw", "deterministic_1", "Plate+unified", "four_model_mean"),
        ("single_fit_12", "Orig:raw", "deterministic_1", "Plate+unified", "single_fit_12"),
        ("four_model_mean", "Orig:raw", "deterministic_1", "Plate+unified", "four_model_mean"),
    ]
    for l1, a1, l2, a2, out_lvl in tail_paired_specs:
        for met in ("pct_lt_0", "pct_lt_m02", "p05"):
            p1, b1, _ = tail_curves[(l1, a1, met)]
            p2, b2, _ = tail_curves[(l2, a2, met)]
            d_pt = p1 - p2
            d_b = b1 - b2
            lo, hi = ci95_from_boot(d_b)
            tail_ta_sw_rows.append(
                {
                    "section": "tail_risk",
                    "record_type": "paired_delta",
                    "level": out_lvl,
                    "arm_or_contrast": f"{a1} - {a2}",
                    "arm_1": a1,
                    "arm_2": a2,
                    "metric": met,
                    "n_obs": 2009,
                    "value": d_pt,
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                    "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                    "arm_1_val": p1,
                    "arm_2_val": p2,
                    "notes": "all_2009_B2000",
                }
            )

    # 3.3 Test A (81 cell-division pairs, B=5,000 14-line paired bootstrap)
    ta_curves_3f: dict[str, tuple[float, np.ndarray]] = {}
    for aname in ta_arm_names:
        pt_3f = float(np.mean([ta_pt_by_fold[f][aname] for f in FOLDS_TAHOE]))
        b_3f = np.mean([ta_boot_by_fold[f][aname] for f in FOLDS_TAHOE], axis=0)
        ta_curves_3f[aname] = (pt_3f, b_3f)
        lo, hi = ci95_from_boot(b_3f)
        tail_ta_sw_rows.append(
            {
                "section": "testA",
                "record_type": "level",
                "level": "3fold_mean_81pairs",
                "arm_or_contrast": aname,
                "arm_1": aname,
                "arm_2": "",
                "metric": "spearman_rho",
                "n_obs": 81,
                "value": pt_3f,
                "ci95_lo": lo,
                "ci95_hi": hi,
                "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                "arm_1_val": pt_3f,
                "arm_2_val": np.nan,
                "notes": (
                    f"F1={ta_pt_by_fold['F1'][aname]:.6f};"
                    f"F2={ta_pt_by_fold['F2'][aname]:.6f};"
                    f"F3={ta_pt_by_fold['F3'][aname]:.6f}"
                ),
            }
        )

    ta_contrasts = (
        [
            ("Plate+unified", "Pooled+unified"),
            ("IR:unified", "Plate+unified"),
            ("Orig:unified", "Plate+unified"),
            ("IR:unified", "Pooled+unified"),
            ("Orig:unified", "Pooled+unified"),
            ("IR:unified", "Orig:unified"),
        ]
        + [(f"Orig:unified:{m}", "Plate+unified") for m in MODELS_TAHOE]
        + [(f"Orig:unified:{m}", "Pooled+unified") for m in MODELS_TAHOE]
        + [(f"IR:unified:{m}", "Plate+unified") for m in MODELS_TAHOE]
        + [(f"IR:unified:{m}", "Pooled+unified") for m in MODELS_TAHOE]
    )
    for a1, a2 in ta_contrasts:
        p1, b1 = ta_curves_3f[a1]
        p2, b2 = ta_curves_3f[a2]
        d_pt = p1 - p2
        d_b = b1 - b2
        lo, hi = ci95_from_boot(d_b)
        tail_ta_sw_rows.append(
            {
                "section": "testA",
                "record_type": "paired_delta",
                "level": "3fold_mean_81pairs",
                "arm_or_contrast": f"{a1} - {a2}",
                "arm_1": a1,
                "arm_2": a2,
                "metric": "spearman_rho",
                "n_obs": 81,
                "value": d_pt,
                "ci95_lo": lo,
                "ci95_hi": hi,
                "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                "arm_1_val": p1,
                "arm_2_val": p2,
                "notes": "B5000_14line_paired_bootstrap",
            }
        )

    # 3.4 SW480 vs HepG2/C3A (20 Fold-1 contrasts) point levels & contrast-level diffs
    idx_dar_e2f = [i for i, sp in enumerate(sw_pairs_meta) if sp[1] == "HALLMARK_E2F_TARGETS" and sp[2] == 28][0]
    idx_dar_g2m = [i for i, sp in enumerate(sw_pairs_meta) if sp[1] == "HALLMARK_G2M_CHECKPOINT" and sp[2] == 28][0]
    sw_arm_order = ["Measured"] + DET_ARMS + mod_arm_labels + per_mod_uni_labels

    for aname in sw_arm_order:
        dv = sw_diffs_by_arm[aname]
        tol_conc = TIE_TOL if aname in DET_ARMS else 0.0
        conc = int(np.sum(dv > tol_conc))
        for met, val in (
            ("concordant_of_20", float(conc)),
            ("mean_gap", float(np.mean(dv))),
            ("median_gap", float(np.median(dv))),
            ("min_gap", float(np.min(dv))),
            ("pct_of_measured_mean_gap", 100.0 * float(np.mean(dv)) / meas_sw_gap),
            ("darinaparsin_E2F_gap", float(dv[idx_dar_e2f])),
            ("darinaparsin_G2M_gap", float(dv[idx_dar_g2m])),
        ):
            tail_ta_sw_rows.append(
                {
                    "section": "sw480_hepg2",
                    "record_type": "level",
                    "level": "F1_20contrasts",
                    "arm_or_contrast": aname,
                    "arm_1": aname,
                    "arm_2": "",
                    "metric": met,
                    "n_obs": 20,
                    "value": val,
                    "ci95_lo": np.nan,
                    "ci95_hi": np.nan,
                    "ci95_excludes_0": False,
                    "arm_1_val": val,
                    "arm_2_val": np.nan,
                    "notes": "Fold1_20_contrasts_SW480_minus_HepG2C3A",
                }
            )

    sw_contrasts = (
        [
            ("Plate+unified", "Pooled+unified"),
            ("IR:unified", "Plate+unified"),
            ("Orig:unified", "Plate+unified"),
            ("IR:unified", "Pooled+unified"),
            ("Orig:unified", "Pooled+unified"),
            ("IR:unified", "Orig:unified"),
        ]
        + [(f"Orig:unified:{m}", "Plate+unified") for m in MODELS_TAHOE]
        + [(f"Orig:unified:{m}", "Pooled+unified") for m in MODELS_TAHOE]
        + [(f"IR:unified:{m}", "Plate+unified") for m in MODELS_TAHOE]
        + [(f"IR:unified:{m}", "Pooled+unified") for m in MODELS_TAHOE]
    )
    for a1, a2 in sw_contrasts:
        d1 = sw_diffs_by_arm[a1]
        d2 = sw_diffs_by_arm[a2]
        dd = d1 - d2
        c1 = int(np.sum(d1 > (TIE_TOL if a1 in DET_ARMS else 0.0)))
        c2 = int(np.sum(d2 > (TIE_TOL if a2 in DET_ARMS else 0.0)))
        for met, val, v1, v2 in (
            ("diff_mean_gap", float(np.mean(dd)), float(np.mean(d1)), float(np.mean(d2))),
            ("diff_median_gap", float(np.median(dd)), float(np.median(d1)), float(np.median(d2))),
            ("diff_min_gap", float(np.min(dd)), float(np.min(d1)), float(np.min(d2))),
            ("diff_max_gap", float(np.max(dd)), float(np.max(d1)), float(np.max(d2))),
            ("diff_concordant_of_20", float(c1 - c2), float(c1), float(c2)),
            (
                "pct_of_measured_diff",
                100.0 * float(np.mean(dd)) / meas_sw_gap,
                100.0 * float(np.mean(d1)) / meas_sw_gap,
                100.0 * float(np.mean(d2)) / meas_sw_gap,
            ),
            ("n_contrasts_improved_of_20", float(np.sum(dd > 0.0)), np.nan, np.nan),
            ("darinaparsin_E2F_diff", float(dd[idx_dar_e2f]), float(d1[idx_dar_e2f]), float(d2[idx_dar_e2f])),
            ("darinaparsin_G2M_diff", float(dd[idx_dar_g2m]), float(d1[idx_dar_g2m]), float(d2[idx_dar_g2m])),
        ):
            tail_ta_sw_rows.append(
                {
                    "section": "sw480_hepg2",
                    "record_type": "contrast_diff",
                    "level": "F1_20contrasts",
                    "arm_or_contrast": f"{a1} - {a2}",
                    "arm_1": a1,
                    "arm_2": a2,
                    "metric": met,
                    "n_obs": 20,
                    "value": val,
                    "ci95_lo": np.nan,
                    "ci95_hi": np.nan,
                    "ci95_excludes_0": False,
                    "arm_1_val": v1,
                    "arm_2_val": v2,
                    "notes": "Fold1_20_contrast_level_diff",
                }
            )

    df_tail_ta_sw = pd.DataFrame(tail_ta_sw_rows)
    df_tail_ta_sw.to_csv(res_dir / "t1_tahoe_tail_risk_and_testA.csv", index=False)

    # ==========================================================================
    # DOMAIN 4: LEVEL-B MAGNITUDE RECOVERY (14 STRATA x {std, nat}, B = 2,000)
    # ==========================================================================
    pos_vt = v_train_entry[np.isfinite(v_train_entry) & (v_train_entry > 0)]
    vt_floor = float(np.quantile(pos_vt, 0.10))
    w_std_gl = 1.0 / np.maximum(np.where(np.isfinite(v_train_entry), v_train_entry, vt_floor), vt_floor)
    w_std_gl /= np.mean(w_std_gl[in2009])
    w_nat_gl = np.ones(E_tot, dtype=np.float64)
    checks["vt_floor_p10_all2087"] = vt_floor

    def summarize_stratum_moments(
        mk: np.ndarray,
        w_e: np.ndarray,
        w_tag: str,
        spec: str,
        basis_name: str,
        use_ens_var: bool = False,
    ) -> dict:
        idx = np.flatnonzero(mk)
        wv = w_e[idx]
        cr = c_rep_all[idx]
        vm = v_meas_all[idx]
        cp = c_pred_sf[spec][idx]
        vp = v_pred_ens[spec][idx] if (use_ens_var and spec in v_pred_ens) else v_pred_sf[spec][idx]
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
        Wg = np.where(ok_g, 1.0, 0.0)
        cnt_g = np.maximum(np.sum(Wg, axis=0), 1.0)
        gm_b = np.sum(np.where(ok_g, gm, 0.0), axis=0) / cnt_g
        gp_b = np.sum(np.where(ok_g, gp, 0.0), axis=0) / cnt_g
        with np.errstate(invalid="ignore", divide="ignore"):
            gr_b = np.where(gm_b > 1e-9, 100.0 * gp_b / gm_b, np.nan)
        pos_gp_frac = float(np.mean(gp[ok_g[:, 0], 0] > 1e-12)) if np.any(ok_g[:, 0]) else np.nan

        def ci(arr_b: np.ndarray) -> tuple[float, float, float]:
            pt = float(arr_b[0])
            lo, hi = ci95_from_boot(arr_b[1:])
            return pt, lo, hi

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

    mag_level_rows = []
    mag_delta_rows = []
    mag_cache: dict[tuple[str, str, str, str], dict] = {}

    for sname, mk in mag_strata:
        for w_tag, w_vec in (("std", w_std_gl), ("nat", w_nat_gl)):
            # 1) single_fit_mean for all 19 specs
            for spec in MAG_EVAL_SPECS:
                rec = summarize_stratum_moments(mk, w_vec, w_tag, spec, "single_fit_mean", use_ens_var=False)
                mag_cache[(sname, w_tag, "single_fit_mean", spec)] = rec
                mag_level_rows.append({"stratum": sname, **{k: v for k, v in rec.items() if not k.startswith("_")}})

            # 2) four_model_ensemble for all 6 neural group arms across ALL 14 strata
            for gspec in mod_arm_labels:
                rec_e = summarize_stratum_moments(mk, w_vec, w_tag, gspec, "four_model_ensemble", use_ens_var=True)
                mag_cache[(sname, w_tag, "four_model_ensemble", gspec)] = rec_e
                mag_level_rows.append({"stratum": sname, **{k: v for k, v in rec_e.items() if not k.startswith("_")}})

            # 3) three_seed_ensemble for all 8 per-model arms across ALL 14 strata
            for pspec in per_mod_uni_labels:
                rec_pe = summarize_stratum_moments(mk, w_vec, w_tag, pspec, "three_seed_ensemble", use_ens_var=True)
                mag_cache[(sname, w_tag, "three_seed_ensemble", pspec)] = rec_pe
                mag_level_rows.append({"stratum": sname, **{k: v for k, v in rec_pe.items() if not k.startswith("_")}})

            # Paired deltas helper
            def add_mag_delta(a1: str, b1_tag: str, a2: str, b2_tag: str, out_basis: str) -> None:
                r1 = mag_cache[(sname, w_tag, b1_tag, a1)]
                r2 = mag_cache[(sname, w_tag, b2_tag, a2)]
                for mkey, bkey in MAG_METRIC_KEYS:
                    db = r1[bkey] - r2[bkey]
                    pt_d = float(db[0])
                    lo, hi = ci95_from_boot(db[1:])
                    mag_delta_rows.append(
                        {
                            "stratum": sname,
                            "weighting": w_tag,
                            "basis": out_basis,
                            "contrast": f"{a1} - {a2}",
                            "arm_1": a1,
                            "arm_2": a2,
                            "metric": mkey,
                            "arm_1_val": float(r1[bkey][0]),
                            "arm_2_val": float(r2[bkey][0]),
                            "delta": pt_d,
                            "ci95_lo": lo,
                            "ci95_hi": hi,
                            "ci95_excludes_0": bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0)),
                        }
                    )

            # Deterministic contrasts
            add_mag_delta("Plate+unified", "single_fit_mean", "Pooled+unified", "single_fit_mean", "single_fit_mean")
            add_mag_delta("Pooled+unified", "single_fit_mean", "Pooled_baseline", "single_fit_mean", "single_fit_mean")
            add_mag_delta("Plate_baseline", "single_fit_mean", "Pooled_baseline", "single_fit_mean", "single_fit_mean")
            add_mag_delta("IR:const", "single_fit_mean", "Pooled_baseline", "single_fit_mean", "single_fit_mean")

            # 4-model group contrasts (both single_fit_mean and four_model_ensemble!)
            for b_mod in ("single_fit_mean", "four_model_ensemble"):
                add_mag_delta("IR:unified", b_mod, "Plate+unified", "single_fit_mean", b_mod)
                add_mag_delta("Orig:unified", b_mod, "Plate+unified", "single_fit_mean", b_mod)
                add_mag_delta("IR:unified", b_mod, "Pooled+unified", "single_fit_mean", b_mod)
                add_mag_delta("Orig:unified", b_mod, "Pooled+unified", "single_fit_mean", b_mod)
                add_mag_delta("IR:unified", b_mod, "Orig:unified", b_mod, b_mod)
                add_mag_delta("Orig:unified", b_mod, "Orig:raw", b_mod, b_mod)
                add_mag_delta("IR:unified", b_mod, "IR:raw", b_mod, b_mod)

            # Per-model contrasts vs BOTH Plate+unified and Pooled+unified (both single_fit_mean and three_seed_ensemble!)
            for pspec in per_mod_uni_labels:
                for b_pm in ("single_fit_mean", "three_seed_ensemble"):
                    add_mag_delta(pspec, b_pm, "Plate+unified", "single_fit_mean", b_pm)
                    add_mag_delta(pspec, b_pm, "Pooled+unified", "single_fit_mean", b_pm)

    df_mag_levels = pd.DataFrame(mag_level_rows)
    df_mag_deltas = pd.DataFrame(mag_delta_rows)
    df_mag_levels.to_csv(res_dir / "t1_tahoe_magnitude_levels.csv", index=False)
    df_mag_deltas.to_csv(res_dir / "t1_tahoe_magnitude_paired_deltas.csv", index=False)

    # ==========================================================================
    # EXACT TELESCOPING ATTRIBUTION TABLE (t1_tahoe_magnitude_attribution.csv)
    # ==========================================================================
    attr_rows = []
    attr_nn_arms = ["IR:unified", "Orig:unified"] + per_mod_uni_labels

    # 1) Gene-level 9-metrics & 4-part MSE
    m9_attr_specs = [
        ("mse", "lower_is_better"),
        ("mse_common", "lower_is_better"),
        ("mse_contrast", "lower_is_better"),
        ("mse_part_drug", "lower_is_better"),
        ("mse_part_drug_plate", "lower_is_better"),
        ("mse_part_interaction", "lower_is_better"),
        ("weighted_r2", "higher_is_better"),
        ("weighted_r2_contrast", "higher_is_better"),
    ]
    for m_name, m_dir in m9_attr_specs:
        p_po, b_po = curves_9m[("Pooled+unified", m_name)]
        p_pl, b_pl = curves_9m[("Plate+unified", m_name)]
        for nn_a in attr_nn_arms:
            p_nn, b_nn = curves_9m[(nn_a, m_name)]
            attr_rows.append(
                make_attribution_row(
                    "gene_9metrics", m_name, m_dir, "all_units_3fold", "unit_weighted", "single_fit_mean",
                    nn_a, p_po, b_po, p_pl, b_pl, p_nn, b_nn,
                )
            )

    # 2) R1 Hallmark rankings (all_2009, strict_433, strong_both_826, div_204, nondiv_1805, growth_81)
    for sname in ("all_2009", "strict_433", "strong_both_826", "div_204", "nondiv_1805", "growth_81"):
        for wt_name in ("entry", "drug"):
            if wt_name == "drug" and sname not in ("all_2009", "strict_433"):
                continue
            p_po, b_po = r1_curves[(sname, wt_name, "Pooled+unified")]
            p_pl, b_pl = r1_curves[(sname, wt_name, "Plate+unified")]
            for nn_a in attr_nn_arms:
                p_nn, b_nn = r1_curves[(sname, wt_name, nn_a)]
                attr_rows.append(
                    make_attribution_row(
                        "r1_hallmark_rankings", "r1_rho", "higher_is_better", sname, wt_name, "single_fit_mean",
                        nn_a, p_po, b_po, p_pl, b_pl, p_nn, b_nn,
                    )
                )

    # 3) Level-B Magnitude Recovery: kappa_emp, split_gap_recovery_pct, q_bio, -mse_xp
    attr_mag_strata = ("all_2009", "strict_433", "strong_both_826", "div_204", "nondiv_1805")
    for sname in attr_mag_strata:
        for w_tag in ("std", "nat"):
            r_po = mag_cache[(sname, w_tag, "single_fit_mean", "Pooled+unified")]
            r_pl = mag_cache[(sname, w_tag, "single_fit_mean", "Plate+unified")]

            for nn_a in attr_nn_arms:
                ens_basis = "four_model_ensemble" if nn_a in ("IR:unified", "Orig:unified") else "three_seed_ensemble"
                r_nn_sf = mag_cache[(sname, w_tag, "single_fit_mean", nn_a)]
                r_nn_en = mag_cache[(sname, w_tag, ens_basis, nn_a)]

                # kappa_emp (identical across single_fit and ensemble)
                attr_rows.append(
                    make_attribution_row(
                        "levelB_magnitude", "kappa_emp", "higher_is_better", sname, w_tag, "single_fit_mean",
                        nn_a,
                        float(r_po["_k_boot"][0]), r_po["_k_boot"][1:],
                        float(r_pl["_k_boot"][0]), r_pl["_k_boot"][1:],
                        float(r_nn_sf["_k_boot"][0]), r_nn_sf["_k_boot"][1:],
                    )
                )

                # split_gap_recovery_pct (natural units, emitted once at w_tag == "nat")
                if w_tag == "nat":
                    attr_rows.append(
                        make_attribution_row(
                            "levelB_magnitude", "split_gap_recovery_pct", "higher_is_better", sname, "nat",
                            "single_fit_mean", nn_a,
                            float(r_po["_gr_boot"][0]), r_po["_gr_boot"][1:],
                            float(r_pl["_gr_boot"][0]), r_pl["_gr_boot"][1:],
                            float(r_nn_sf["_gr_boot"][0]), r_nn_sf["_gr_boot"][1:],
                        )
                    )

                # q_bio & -mse_xp (BOTH single_fit_mean AND ensemble!)
                for b_lbl, r_nn_cur in (("single_fit_mean", r_nn_sf), (ens_basis, r_nn_en)):
                    attr_rows.append(
                        make_attribution_row(
                            "levelB_magnitude", "q_bio", "higher_is_better", sname, w_tag, b_lbl, nn_a,
                            float(r_po["_q_boot"][0]), r_po["_q_boot"][1:],
                            float(r_pl["_q_boot"][0]), r_pl["_q_boot"][1:],
                            float(r_nn_cur["_q_boot"][0]), r_nn_cur["_q_boot"][1:],
                        )
                    )
                    attr_rows.append(
                        make_attribution_row(
                            "levelB_magnitude", "-mse_xp", "higher_is_better", sname, w_tag, b_lbl, nn_a,
                            float(-r_po["_ms_boot"][0]), -r_po["_ms_boot"][1:],
                            float(-r_pl["_ms_boot"][0]), -r_pl["_ms_boot"][1:],
                            float(-r_nn_cur["_ms_boot"][0]), -r_nn_cur["_ms_boot"][1:],
                        )
                    )

    df_attr = pd.DataFrame(attr_rows)
    df_attr.to_csv(res_dir / "t1_tahoe_magnitude_attribution.csv", index=False)
    checks["t1_attribution_telescoping_max_err"] = float(df_attr["telescoping_max_abs_err"].max())

    # ==========================================================================
    # EXECUTIVE MASTER COMPARISON TABLE (t1_tahoe_master_comparison.csv)
    # ==========================================================================
    master_rows = []

    def add_master_row(
        domain: str,
        metric: str,
        stratum: str,
        spec_detail: str,
        p_po: float,
        b_po: np.ndarray | None,
        p_pl: float,
        b_pl: np.ndarray | None,
        p_or: float,
        b_or: np.ndarray | None,
        p_ir: float,
        b_ir: np.ndarray | None,
    ) -> None:
        def _ci(b_arr: np.ndarray | None) -> tuple[float, float]:
            return ci95_from_boot(b_arr) if b_arr is not None else (np.nan, np.nan)

        def _delta(pa: float, ba: np.ndarray | None, pb: float, bb: np.ndarray | None) -> tuple[float, float, float, bool]:
            d_pt = float(pa - pb)
            if ba is not None and bb is not None:
                lo, hi = ci95_from_boot(ba - bb)
                ex0 = bool(np.isfinite(lo) and (lo > 0.0 or hi < 0.0))
                return d_pt, lo, hi, ex0
            return d_pt, np.nan, np.nan, False

        po_lo, po_hi = _ci(b_po)
        pl_lo, pl_hi = _ci(b_pl)
        or_lo, or_hi = _ci(b_or)
        ir_lo, ir_hi = _ci(b_ir)

        d_pl_po, d_pl_po_lo, d_pl_po_hi, d_pl_po_ex0 = _delta(p_pl, b_pl, p_po, b_po)
        d_ir_pl, d_ir_pl_lo, d_ir_pl_hi, d_ir_pl_ex0 = _delta(p_ir, b_ir, p_pl, b_pl)
        d_or_pl, d_or_pl_lo, d_or_pl_hi, d_or_pl_ex0 = _delta(p_or, b_or, p_pl, b_pl)
        d_ir_po, d_ir_po_lo, d_ir_po_hi, d_ir_po_ex0 = _delta(p_ir, b_ir, p_po, b_po)

        nn_sh = 100.0 * d_ir_pl / d_ir_po if abs(d_ir_po) > 1e-15 else np.nan
        pl_sh = 100.0 * d_pl_po / d_ir_po if abs(d_ir_po) > 1e-15 else np.nan

        master_rows.append(
            {
                "domain": domain,
                "metric": metric,
                "stratum": stratum,
                "spec_detail": spec_detail,
                "Pooled_unified": float(p_po),
                "Pooled_unified_ci95_lo": po_lo,
                "Pooled_unified_ci95_hi": po_hi,
                "Plate_unified": float(p_pl),
                "Plate_unified_ci95_lo": pl_lo,
                "Plate_unified_ci95_hi": pl_hi,
                "Orig_unified": float(p_or),
                "Orig_unified_ci95_lo": or_lo,
                "Orig_unified_ci95_hi": or_hi,
                "IR_unified": float(p_ir),
                "IR_unified_ci95_lo": ir_lo,
                "IR_unified_ci95_hi": ir_hi,
                "delta_Plate_minus_Pooled": d_pl_po,
                "delta_Plate_minus_Pooled_ci95_lo": d_pl_po_lo,
                "delta_Plate_minus_Pooled_ci95_hi": d_pl_po_hi,
                "delta_Plate_minus_Pooled_excl0": d_pl_po_ex0,
                "delta_IR_minus_Plate": d_ir_pl,
                "delta_IR_minus_Plate_ci95_lo": d_ir_pl_lo,
                "delta_IR_minus_Plate_ci95_hi": d_ir_pl_hi,
                "delta_IR_minus_Plate_excl0": d_ir_pl_ex0,
                "delta_Orig_minus_Plate": d_or_pl,
                "delta_Orig_minus_Plate_ci95_lo": d_or_pl_lo,
                "delta_Orig_minus_Plate_ci95_hi": d_or_pl_hi,
                "delta_Orig_minus_Plate_excl0": d_or_pl_ex0,
                "delta_IR_minus_Pooled": d_ir_po,
                "delta_IR_minus_Pooled_ci95_lo": d_ir_po_lo,
                "delta_IR_minus_Pooled_ci95_hi": d_ir_po_hi,
                "delta_IR_minus_Pooled_excl0": d_ir_po_ex0,
                "nn_share_of_IR_total_pct": float(nn_sh) if np.isfinite(nn_sh) else np.nan,
                "plate_share_of_IR_total_pct": float(pl_sh) if np.isfinite(pl_sh) else np.nan,
            }
        )

    # Master Domain 1: Gene-level 9-metrics + 4-part MSE
    for m in ALL_M9_COLS:
        add_master_row(
            "gene_9metrics", m, "all_units_3fold", "unit_weighted_B10000",
            *curves_9m[("Pooled+unified", m)],
            *curves_9m[("Plate+unified", m)],
            *curves_9m[("Orig:unified", m)],
            *curves_9m[("IR:unified", m)],
        )

    # Master Domain 2: R1 Hallmark rankings
    for sname, wt_name in (
        ("all_2009", "entry"),
        ("all_2009", "drug"),
        ("all_2009_ann", "entry"),
        ("weak_mod_1183", "entry"),
        ("strong_both_826", "entry"),
        ("strict_433", "entry"),
        ("strict_433", "drug"),
        ("div_204", "entry"),
        ("nondiv_1805", "entry"),
        ("growth_81", "entry"),
    ):
        add_master_row(
            "r1_hallmark_rankings", "r1_rho", sname, f"{wt_name}_weighted_B5000",
            *r1_curves[(sname, wt_name, "Pooled+unified")],
            *r1_curves[(sname, wt_name, "Plate+unified")],
            *r1_curves[(sname, wt_name, "Orig:unified")],
            *r1_curves[(sname, wt_name, "IR:unified")],
        )

    # Master Domain 3: Tail Risk, Test A, SW480 vs HepG2/C3A
    for lvl_nn in ("single_fit_12", "four_model_mean"):
        for met in ("pct_lt_0", "pct_lt_m02", "p05"):
            p_po, b_po, _ = tail_curves[("deterministic_1", "Pooled+unified", met)]
            p_pl, b_pl, _ = tail_curves[("deterministic_1", "Plate+unified", met)]
            p_or, b_or, _ = tail_curves[(lvl_nn, "Orig:unified", met)]
            p_ir, b_ir, _ = tail_curves[(lvl_nn, "IR:unified", met)]
            add_master_row(
                "tail_risk_testA_sw480", f"tail_{met}", "all_2009", f"{lvl_nn}_B2000",
                p_po, b_po, p_pl, b_pl, p_or, b_or, p_ir, b_ir,
            )

    add_master_row(
        "tail_risk_testA_sw480", "testA_spearman_rho", "growth_81_pairs_3fold", "3fold_mean_B5000",
        *ta_curves_3f["Pooled+unified"],
        *ta_curves_3f["Plate+unified"],
        *ta_curves_3f["Orig:unified"],
        *ta_curves_3f["IR:unified"],
    )

    for met_label, fn_sw in (
        ("sw480_mean_gap", lambda d: float(np.mean(d))),
        ("sw480_pct_of_measured_gap", lambda d: 100.0 * float(np.mean(d)) / meas_sw_gap),
        ("sw480_concordant_of_20", lambda d: float(np.sum(d > 0.0))),
    ):
        d_po = sw_diffs_by_arm["Pooled+unified"]
        d_pl = sw_diffs_by_arm["Plate+unified"]
        d_or = sw_diffs_by_arm["Orig:unified"]
        d_ir = sw_diffs_by_arm["IR:unified"]
        if met_label == "sw480_concordant_of_20":
            v_po = float(np.sum(d_po > TIE_TOL))
            v_pl = float(np.sum(d_pl > TIE_TOL))
            v_or = float(np.sum(d_or > 0.0))
            v_ir = float(np.sum(d_ir > 0.0))
        else:
            v_po, v_pl, v_or, v_ir = fn_sw(d_po), fn_sw(d_pl), fn_sw(d_or), fn_sw(d_ir)
        add_master_row(
            "tail_risk_testA_sw480", met_label, "F1_20contrasts", "Fold1_point_only",
            v_po, None, v_pl, None, v_or, None, v_ir, None,
        )

    # Master Domain 4: Level-B Magnitude Recovery
    for sname in ("all_2009", "strict_433", "strong_both_826", "div_204", "nondiv_1805"):
        w_list = ("std", "nat") if sname in ("all_2009", "strict_433") else ("std",)
        for w_tag in w_list:
            for b_mod in ("single_fit_mean", "four_model_ensemble"):
                r_po = mag_cache[(sname, w_tag, "single_fit_mean", "Pooled+unified")]
                r_pl = mag_cache[(sname, w_tag, "single_fit_mean", "Plate+unified")]
                r_or = mag_cache[(sname, w_tag, b_mod, "Orig:unified")]
                r_ir = mag_cache[(sname, w_tag, b_mod, "IR:unified")]
                for mkey, bkey in MAG_METRIC_KEYS:
                    if b_mod == "four_model_ensemble" and mkey in ("kappa_emp", "split_gap_recovery_pct"):
                        continue
                    if mkey == "split_gap_recovery_pct" and w_tag == "std" and sname in ("all_2009", "strict_433"):
                        continue
                    det_str = f"nat_{b_mod}_B2000" if mkey == "split_gap_recovery_pct" else f"{w_tag}_{b_mod}_B2000"
                    add_master_row(
                        "levelB_magnitude", mkey, sname, det_str,
                        float(r_po[bkey][0]), r_po[bkey][1:],
                        float(r_pl[bkey][0]), r_pl[bkey][1:],
                        float(r_or[bkey][0]), r_or[bkey][1:],
                        float(r_ir[bkey][0]), r_ir[bkey][1:],
                    )

    df_master = pd.DataFrame(master_rows)
    df_master.to_csv(res_dir / "t1_tahoe_master_comparison.csv", index=False)

    # ==========================================================================
    # BIT-EXACT PARITY ASSERTIONS AGAINST r03 (<= 1e-12 ON EVERY SHARED METRIC & CI)
    # ==========================================================================
    parity: dict[str, dict] = {}

    # 1) p1_tahoe_9metric_levels.csv (all 19 shared specs)
    r03_9m_lvl = pd.read_csv(R03_DIR / "p1_tahoe_9metric_levels.csv", float_precision="round_trip")
    shared_9m_cols = [c for c in r03_9m_lvl.columns if c != "arm_spec" and c in df_9m_levels.columns]
    parity["p1_tahoe_9metric_levels.csv"] = _check_parity_frame(
        df_9m_levels, r03_9m_lvl, ["arm_spec"], {c: c for c in shared_9m_cols},
        require_all_ref_rows=False, label="p1_tahoe_9metric_levels",
    )
    assert parity["p1_tahoe_9metric_levels.csv"]["n_rows_matched"] == 19

    # 2) p1_tahoe_9metric_paired_deltas.csv (all 220 rows of r03 must match!)
    r03_9m_del = pd.read_csv(R03_DIR / "p1_tahoe_9metric_paired_deltas.csv", float_precision="round_trip")
    parity["p1_tahoe_9metric_paired_deltas.csv"] = _check_parity_frame(
        df_9m_deltas,
        r03_9m_del,
        ["contrast", "metric"],
        {
            "arm_1_val": "arm_1_val",
            "arm_2_val": "arm_2_val",
            "delta": "delta",
            "ci95_lo": "ci95_lo",
            "ci95_hi": "ci95_hi",
            "delta_pp_of_da": "delta_pp_of_plate_base",
            "ci95_lo_pp_of_da": "ci95_lo_pp_of_plate_base",
            "ci95_hi_pp_of_da": "ci95_hi_pp_of_plate_base",
            "delta_pp_of_plain": "delta_pp_of_plain",
            "direct_pct_vs_arm2": "direct_pct_vs_arm2",
            "direct_pct_ci95_lo": "direct_pct_ci95_lo",
            "direct_pct_ci95_hi": "direct_pct_ci95_hi",
        },
        bool_cols=["ci95_excludes_0"],
        require_all_ref_rows=True,
        label="p1_tahoe_9metric_paired_deltas",
    )

    # 3) p1_tahoe_r1_rankings.csv (1,100 shared rows) & p1_tahoe_r1_paired_deltas.csv (all 600 rows)
    r03_r1_lvl = pd.read_csv(R03_DIR / "p1_tahoe_r1_rankings.csv", float_precision="round_trip")
    parity["p1_tahoe_r1_rankings.csv"] = _check_parity_frame(
        df_r1_levels,
        r03_r1_lvl,
        ["stratum", "weighting", "arm"],
        {c: c for c in ("n_entries", "n_finite", "rho", "rho_ci95_lo", "rho_ci95_hi", "top3", "bot3", "concordant")},
        require_all_ref_rows=False,
        label="p1_tahoe_r1_rankings",
    )
    assert parity["p1_tahoe_r1_rankings.csv"]["n_rows_matched"] == 1100
    r03_r1_del = pd.read_csv(R03_DIR / "p1_tahoe_r1_paired_deltas.csv", float_precision="round_trip")
    parity["p1_tahoe_r1_paired_deltas.csv"] = _check_parity_frame(
        df_r1_deltas,
        r03_r1_del,
        ["stratum", "weighting", "contrast"],
        {"delta_rho": "delta_rho", "ci95_lo": "ci95_lo", "ci95_hi": "ci95_hi"},
        bool_cols=["ci95_excludes_0"],
        require_all_ref_rows=True,
        label="p1_tahoe_r1_paired_deltas",
    )

    # 4) p1_tahoe_tail_risk.csv, p1_tahoe_testA.csv, p1_tahoe_sw480_all_models.csv
    r03_tail = pd.read_csv(R03_DIR / "p1_tahoe_tail_risk.csv", float_precision="round_trip")
    tail_max_d = 0.0
    tail_n_chk = 0
    sub_tail_df = df_tail_ta_sw[df_tail_ta_sw["section"] == "tail_risk"]
    for rr in r03_tail.itertuples(index=False):
        arm_s, lvl_s = str(rr.arm), str(rr.level)
        if lvl_s in ("deterministic_1", "single_fit_12", "four_model_mean"):
            rtype, match_lvl = "level", lvl_s
        elif lvl_s == "single_fit_vs_Pooled+unified":
            rtype, match_lvl = "paired_delta", "single_fit_12"
        elif lvl_s == "four_model_mean_vs_Pooled+unified":
            rtype, match_lvl = "paired_delta", "four_model_mean"
        else:
            continue
        for met, r_val, r_lo, r_hi in (
            ("pct_lt_0", rr.pct_lt_0, rr.pct_lt_0_ci95_lo, rr.pct_lt_0_ci95_hi),
            ("pct_lt_m02", rr.pct_lt_m02, rr.pct_lt_m02_ci95_lo, rr.pct_lt_m02_ci95_hi),
            ("p05", rr.p05, np.nan, np.nan),
        ):
            m_row = sub_tail_df[
                (sub_tail_df["record_type"] == rtype)
                & (sub_tail_df["level"] == match_lvl)
                & (sub_tail_df["arm_or_contrast"] == arm_s)
                & (sub_tail_df["metric"] == met)
            ]
            assert len(m_row) == 1, f"Tail parity missing row: {rtype}/{match_lvl}/{arm_s}/{met}"
            new_r = m_row.iloc[0]
            tail_max_d = max(tail_max_d, abs(float(new_r["value"]) - float(r_val)))
            tail_n_chk += 1
            if np.isfinite(r_lo):
                tail_max_d = max(tail_max_d, abs(float(new_r["ci95_lo"]) - float(r_lo)))
                tail_max_d = max(tail_max_d, abs(float(new_r["ci95_hi"]) - float(r_hi)))
                tail_n_chk += 2
    assert tail_max_d <= PARITY_TOL, f"Tail risk parity failed: {tail_max_d}"
    parity["p1_tahoe_tail_risk.csv"] = {
        "n_values_checked": int(tail_n_chk),
        "max_abs_diff": float(tail_max_d),
        "pass_le_1e12": True,
    }

    r03_ta = pd.read_csv(
        R03_DIR / "p1_tahoe_testA.csv",
        dtype={"seed": str, "model": str},
        na_values=[""],
        keep_default_na=False,
        float_precision="round_trip",
    )
    df_ta_fit = pd.DataFrame(ta_fit_pt_rows)
    parity["p1_tahoe_testA.csv"] = _check_parity_frame(
        df_ta_fit, r03_ta, ["fold", "design", "model", "seed", "arm"], {"rho": "rho"},
        require_all_ref_rows=False, label="p1_tahoe_testA",
    )
    assert parity["p1_tahoe_testA.csv"]["n_rows_matched"] == 231

    r03_sw = pd.read_csv(R03_DIR / "p1_tahoe_sw480_all_models.csv", float_precision="round_trip")
    sw_max_d = 0.0
    sw_n_chk = 0
    for rr in r03_sw.itertuples(index=False):
        if str(rr.design) == "non_neural":
            akey = str(rr.arm)
        elif str(rr.arm) == "unified":
            d_s = "Orig" if str(rr.design) == "natural" else "IR"
            akey = f"{d_s}:unified:{rr.model}"
        else:
            continue
        if akey not in sw_diffs_by_arm:
            continue
        dv = sw_diffs_by_arm[akey]
        sw_max_d = max(
            sw_max_d,
            abs(float(np.mean(dv)) - float(rr.mean_gap)),
            abs(float(np.min(dv)) - float(rr.min_gap)),
            abs(float(dv[idx_dar_e2f]) - float(rr.darinaparsin_E2F_gap)),
            abs(float(dv[idx_dar_g2m]) - float(rr.darinaparsin_G2M_gap)),
        )
        sw_n_chk += 4
    assert sw_max_d <= PARITY_TOL, f"SW480 parity failed: {sw_max_d}"
    parity["p1_tahoe_sw480_all_models.csv"] = {
        "n_values_checked": int(sw_n_chk),
        "max_abs_diff": float(sw_max_d),
        "pass_le_1e12": True,
    }

    # 5) p3_tahoe_levelB_strata_magnitude.csv (580 shared rows) & p3_tahoe_levelB_paired_deltas.csv (all 784 rows)
    r03_mag_lvl = pd.read_csv(R03_DIR / "p3_tahoe_levelB_strata_magnitude.csv", float_precision="round_trip")
    shared_mag_cols = [
        c for c in r03_mag_lvl.columns if c not in ("stratum", "weighting", "basis", "arm") and c in df_mag_levels.columns
    ]
    parity["p3_tahoe_levelB_strata_magnitude.csv"] = _check_parity_frame(
        df_mag_levels,
        r03_mag_lvl,
        ["stratum", "weighting", "basis", "arm"],
        {c: c for c in shared_mag_cols},
        require_all_ref_rows=False,
        label="p3_tahoe_levelB_strata_magnitude",
    )
    assert parity["p3_tahoe_levelB_strata_magnitude.csv"]["n_rows_matched"] == 580

    r03_mag_del = pd.read_csv(R03_DIR / "p3_tahoe_levelB_paired_deltas.csv", float_precision="round_trip")
    df_mag_del_sf = df_mag_deltas[df_mag_deltas["basis"] == "single_fit_mean"].copy()
    parity["p3_tahoe_levelB_paired_deltas.csv"] = _check_parity_frame(
        df_mag_del_sf,
        r03_mag_del,
        ["stratum", "weighting", "contrast", "metric"],
        {"delta": "delta", "ci95_lo": "ci95_lo", "ci95_hi": "ci95_hi"},
        bool_cols=["ci95_excludes_0"],
        require_all_ref_rows=True,
        label="p3_tahoe_levelB_paired_deltas",
    )

    idx2009 = np.flatnonzero(in2009)
    wv_std_2009 = w_std_gl[idx2009]
    ok_u = (
        np.isfinite(c_rep_all[idx2009, 0])
        & np.isfinite(v_meas_all[idx2009, 0])
        & np.isfinite(uncal_cp_2087[idx2009])
        & np.isfinite(uncal_vp_2087[idx2009])
    )
    S_cr_u = float(np.sum(wv_std_2009[ok_u] * c_rep_all[idx2009, 0][ok_u]))
    S_cp_u = float(np.sum(wv_std_2009[ok_u] * uncal_cp_2087[idx2009][ok_u]))
    S_vp_u = float(np.sum(wv_std_2009[ok_u] * uncal_vp_2087[idx2009][ok_u]))
    ok_gu = np.isfinite(gm_split_all[idx2009, 0]) & np.isfinite(uncal_gp_2087[idx2009])
    gm_u_pt = float(np.mean(gm_split_all[idx2009, 0][ok_gu]))
    gp_u_pt = float(np.mean(uncal_gp_2087[idx2009][ok_gu]))
    ok_ru = np.isfinite(uncal_r1_rho_2087[idx2009])
    checks["plate_uncal_kappa1_diagnostic"] = {
        "da_uncal_proj_max_resid": float(max_da_uncal_proj_resid),
        "mse_3fold_mean": float(np.mean(uncal_mse_folds)),
        "mse_contrast_3fold_mean": float(np.mean(uncal_con_folds)),
        "all_2009_entry_r1_rho": float(np.mean(uncal_r1_rho_2087[idx2009][ok_ru])),
        "all_2009_std_kappa_emp": float(S_cp_u / S_cr_u),
        "all_2009_std_b_emp": float(np.sqrt(max(S_vp_u, 0.0) / S_cr_u)),
        "all_2009_std_q_bio": float((2.0 * S_cp_u - S_vp_u) / S_cr_u),
        "all_2009_nat_split_gap_recovery_pct": float(100.0 * gp_u_pt / gm_u_pt),
        "plate_cal_std_kappa_emp_ref": float(
            mag_cache[("all_2009", "std", "single_fit_mean", "Plate+unified")]["kappa_emp"]
        ),
        "pooled_uni_std_kappa_emp_ref": float(
            mag_cache[("all_2009", "std", "single_fit_mean", "Pooled+unified")]["kappa_emp"]
        ),
        "ir_uni_std_kappa_emp_ref": float(
            mag_cache[("all_2009", "std", "single_fit_mean", "IR:unified")]["kappa_emp"]
        ),
    }

    checks["plate_ridge_acc_84"] = int(plate_ridge_correct)
    checks["plate_ridge_total"] = int(plate_ridge_total)
    checks["plate_ridge_predict_max_diff"] = float(max_plate_ridge_pred_diff)
    checks["da_proj_max_resid"] = float(max_da_proj_resid)
    checks["t1_4part_mse_sum_max_err"] = float(max_4part_sum_err)
    checks["tahoe_t9m_max_parity_diff"] = float(max_parity_t9m)
    checks["tahoe_r1_nan_counts_all2009"] = nan_counts
    checks["testA_total_pairs_3fold"] = int(ta_total_pairs)
    checks["parity_r03"] = parity
    checks["parity_r03_overall_max_diff"] = float(max(v["max_abs_diff"] for v in parity.values()))
    checks["task1_wall_sec"] = float(time.monotonic() - t0)
    checks["task1_peak_rss_mb"] = float(rss_mb())

    (res_dir / "t1_checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(
        f"[Task 1 Complete] wall={checks['task1_wall_sec']:.1f}s | peak_rss={checks['task1_peak_rss_mb']:.0f} MB | "
        f"plate_ridge={plate_ridge_correct}/{plate_ridge_total} | da_resid={max_da_proj_resid:.2e} | "
        f"4part_err={max_4part_sum_err:.2e} | max_r03_parity_diff={checks['parity_r03_overall_max_diff']:.2e}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Task 1: Complete Tahoe-100M Plate-Matched Baseline Comparison")
    ap.add_argument("--out", type=Path, required=True, help="Output run directory (writes into <out>/results/)")
    args = ap.parse_args()
    res_dir = args.out / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    checks: dict = {}
    run_task1(res_dir, checks)


if __name__ == "__main__":
    main()
