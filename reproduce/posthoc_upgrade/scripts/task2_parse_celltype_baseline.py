#!/usr/bin/env python3
"""Task 2 (Jean Follow-Up): Parse PBMC Cell-Type-Matched Non-Neural Baseline.

Constructs a strict zero-donor-leakage within-cell-type cytokine-response baseline on
Parse PBMC (G1, G2, G3; 8 training donors / 4 held-out donors per fold) under BOTH
weighting conventions:
  - Primary (`CellType_baseline` / `CellType+unified`):
      `tu["weight"]`-weighted mean of `truth - C_pool` within each `(cell_type, p_code)`
      (exact weighting parity with `r_input` and Tahoe plate baseline).
  - Co-primary equal-donor sensitivity (`CellType_eq_baseline` / `CellType_eq+unified`):
      equal-donor unweighted mean within each `(cell_type, p_code)` (guards against the
      43.5x weight of sparse training contexts in G2/G3).

Fallback to pooled training `r_input[p]` is enforced whenever `(cell_type, p_code)` has
zero training units (verified: G1 `CD4 Naive` p_code=61 = 1 unit; 0 in G2/G3).

Shared-offset replacement uses the exact non-double-counting construction:
  CT_rem = CT_raw - ctx_mean(CT_raw - A_)[ui]
  CT_uni = CT_rem + off_uni[ui]
asserting pre-clip `max|ctx_mean(CT_uni - A_) - off_uni| <= 1e-14`, alongside zero-leakage
untreated-expression cell-type inference verification via frozen `unified_offset.py`
(`SHA-256: 48ccfb8c76a0229171cbf17ec5e66ee9239e68070f4130a19a2e8547fe5f28b1`) and a
diagnostic refit `CellType+unified_ct_refit` on cell-type-matched residual offsets `o_ct`
with an inner leave-one-donor-out `r_{p,ct}` refit hook.

Evaluates all 4 domains with exact `r03` bootstrap seeds & draws (asserting `<= 1e-12`
parity against `r03` on every shared point estimate and CI):
  1. Exact 36-NPZ 9-metrics + `mse_common` + `mse_contrast` (`B=10,000`, `K12_strat`).
  2. All 5 architectures from `VERIFY_R5_ARMS_DONORS.csv` vs `Pooled+unified`,
     `CellType+unified`, and `CellType_eq+unified` (matched unclipped-projection Total MSE
     and exact clipped Contrast MSE + 12-donor paired 95% CIs + % explained).
  3. Hallmark biological rankings (`pooled_across_celltypes` 10,701 &
     `within_celltype_4donor` 19,066 across all filters and `rho_train` bins; `B=5,000`,
     exact 35-multiset donor bootstrap, `TIE_TOL=1e-12`, cancellation-free deterministic
     responses, `len(fdb)` CI guard fixed).
  4. Parse PBMC Level-B magnitude recovery across all 3 scopes with exact 12-donor
     stratified cluster bootstrap 95% CIs (`B=5,000`, `C_don_u` / `C_don_inv`) for levels
     and paired deltas, plus Level-A cohort cytokine magnitude recovery.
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
CPD = DELIV / "context-pullback-parse-20261110"
PARSE_HIST = WORK / "context-pullback-parse-20261110/runs"
PARSE_SUPP = WORK / "scsailor-nc-supplemental-20261212/runs/parse"
R03_RESULTS = WORK / "scsailor-jean-three-analyses-20261219/runs/jean-three-analyses-20261219-r03/results"

EXPECTED_UO_SHA256 = "48ccfb8c76a0229171cbf17ec5e66ee9239e68070f4130a19a2e8547fe5f28b1"

for _p in (
    THREE_ANALYSES_DIR,
    CPD,
    DELIV / "supp-weighted-r2-20261023",
    DELIV / "fig2-extra-metrics-20261009",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import fast_metrics as FM
from scsailor.resolution import unified_offset as UO

GROUPS = ("G1", "G2", "G3")
BOOT_9M_B = 10000
BOOT_9M_SEED = 20261102
HM_B = 5000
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


def verify_unified_offset_sha256() -> str:
    uo_path = (THREE_ANALYSES_DIR / "unified_offset.py").resolve()
    imported_path = Path(UO.__file__).resolve()
    assert imported_path == uo_path, f"unified_offset imported from {imported_path}, expected {uo_path}"
    digest = hashlib.sha256(uo_path.read_bytes()).hexdigest()
    assert digest == EXPECTED_UO_SHA256, (
        f"unified_offset.py SHA-256 mismatch: {digest} != {EXPECTED_UO_SHA256}"
    )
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


def vec_spearman(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    rx_m = rankdata(X, axis=0)
    ry_m = rankdata(Y, axis=0)
    dx = rx_m - rx_m.mean(axis=0, keepdims=True)
    dy = ry_m - ry_m.mean(axis=0, keepdims=True)
    den = np.sqrt((dx * dx).sum(axis=0) * (dy * dy).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0.0, (dx * dy).sum(axis=0) / den, np.nan)


def ratio_attribution_with_guard(
    num_pt: float,
    num_b: np.ndarray,
    den_pt: float,
    den_b: np.ndarray,
) -> dict[str, float | str]:
    """Compute signed share S_explained = 100 * num / den and S_beyond = 100 - S_explained
    with denominator-stability guard (suppresses CI if den 95% CI crosses 0 or sign consistency < 99.5%).
    """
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
        "ratio_ci_status": "ok",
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
    """Compute within-(cell_type, p_code) training response table with mandatory fallback to r_input[p]."""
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
    """Build an inner leave-one-donor-out refit callback for UO.fit_unified_offset on cell-type residual offsets.

    Inside each inner fold holding out training donor `d`, recomputes both pooled 7-donor `r_p_in`
    and within-cell-type 7-donor `r_ct_in` strictly on the 7 retained training donors, falling back
    to `r_p_in` whenever a `(ct, p)` pair has zero units in the 7 retained donors.
    """
    n_ctx = len(t_donors)
    n_g = change_tr.shape[1]
    t_u_don = t_donors[t_ui]
    ctx_rows = [np.flatnonzero(t_ui == ci) for ci in range(n_ctx)]
    wt_r = t_w if weighted else np.ones_like(t_w)
    stats = {"inner_lodo_ct_fallbacks": 0, "inner_lodo_pooled_missing": 0}

    def refit(held_donor: object) -> tuple[np.ndarray, np.ndarray]:
        in_m = t_u_don != held_donor
        # Pooled 7-donor r_p (always weighted by t_w for exact parity with r_input fallback)
        w_p_in = np.bincount(t_pc[in_m], weights=t_w[in_m], minlength=n_p)
        ok_p = w_p_in > 0.0
        wc_p_in = np.zeros((n_p, n_g), dtype=np.float64)
        np.add.at(wc_p_in, t_pc[in_m], change_tr[in_m] * t_w[in_m, None])
        r_p_in = np.zeros((n_p, n_g), dtype=np.float64)
        r_p_in[ok_p] = wc_p_in[ok_p] / w_p_in[ok_p, None]

        # Cell-type 7-donor r_ct_in with fallback to r_p_in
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
            if not np.any(keep):
                raise ValueError(
                    f"Context {ci} has no perturbations represented outside donor {held_donor!r}"
                )
            val = np.average(
                change_tr[rows[keep]] - r_ct_in[cti, pc[keep]],
                axis=0,
                weights=t_w[rows[keep]],
            )
            if t_donors[ci] == held_donor:
                y_va.append(val)
            else:
                y_in.append(val)
        return np.stack(y_in, axis=0), np.stack(y_va, axis=0)

    return refit, stats


def _snap_centered_3d(arr: np.ndarray, raw_ref: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Zero out near-constant columns (ptp <= TIE_TOL * scale) along the context axis (axis=1)
    to eliminate IEEE-754 mantissa noise in deterministic baselines without affecting real signals."""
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


def verify_r03_parity(
    df_9m_lvl: pd.DataFrame,
    df_9m_del: pd.DataFrame,
    df_s5: pd.DataFrame,
    df_hm_rk: pd.DataFrame,
    df_mag: pd.DataFrame,
    df_la: pd.DataFrame,
    checks: dict,
) -> None:
    """Assert exact <= 1e-12 parity against historical r03 outputs on every shared cell."""
    if not R03_RESULTS.exists():
        raise FileNotFoundError(f"Missing r03 reference results directory: {R03_RESULTS}")

    def check_table_parity(
        cur: pd.DataFrame,
        ref_file: str,
        key_cols: list[str],
        val_cols: list[str] | None = None,
        ref_filter=None,
    ) -> tuple[float, int]:
        ref = pd.read_csv(R03_RESULTS / ref_file, float_precision="round_trip")
        if ref_filter is not None:
            ref = ref_filter(ref).copy()
        if val_cols is None:
            val_cols = [
                c for c in ref.columns
                if c not in key_cols and c in cur.columns and pd.api.types.is_numeric_dtype(ref[c])
            ]
        m = ref[key_cols + val_cols].merge(
            cur[key_cols + val_cols], on=key_cols, how="inner", suffixes=("_ref", "_cur")
        )
        assert len(m) == len(ref), (
            f"Parity key mismatch on {ref_file}: matched {len(m)} of {len(ref)} reference rows"
        )
        max_diff = 0.0
        n_cells = 0
        worst = ""
        for col in val_cols:
            a = m[f"{col}_ref"].to_numpy(np.float64)
            b = m[f"{col}_cur"].to_numpy(np.float64)
            fin_a = np.isfinite(a)
            fin_b = np.isfinite(b)
            assert np.array_equal(fin_a, fin_b), f"NaN mismatch on {ref_file} col {col}"
            if np.any(fin_a):
                d = float(np.max(np.abs(a[fin_a] - b[fin_a])))
                n_cells += int(fin_a.sum())
                if d > max_diff:
                    max_diff = d
                    worst = col
        assert max_diff <= PARITY_TOL, (
            f"Parity failed on {ref_file} (worst col={worst}): max_abs_diff={max_diff:.3e} > {PARITY_TOL:.1e}"
        )
        return max_diff, n_cells

    d_9l, n_9l = check_table_parity(df_9m_lvl, "p1_parse_9metric_levels.csv", ["arm_spec"])
    d_9d, n_9d = check_table_parity(
        df_9m_del,
        "p1_parse_9metric_paired_deltas.csv",
        ["contrast", "metric"],
        val_cols=[
            "arm_1_val", "arm_2_val", "delta",
            "ci95_lo", "ci95_hi", "ci90_lo", "ci90_hi",
            "delta_pp_of_anchor", "ci95_lo_pp_of_anchor", "ci95_hi_pp_of_anchor",
            "direct_pct_vs_arm2", "direct_pct_ci95_lo", "direct_pct_ci95_hi",
        ],
    )
    d_s5, n_s5 = check_table_parity(df_s5, "p1_parse_sec5_5models_vs_non_neural.csv", ["model"])
    d_hm, n_hm = check_table_parity(
        df_hm_rk,
        "p1_parse_hallmark_rankings.csv",
        ["scope", "filter", "bin", "arm"],
    )
    d_mg, n_mg = check_table_parity(
        df_mag,
        "p3_parse_magnitude_recovery.csv",
        ["scope", "arm"],
        val_cols=[
            "n_entries", "beta_split_rep", "beta_raw_vs_ref", "kappa_split_emp",
            "b_split_emp", "q_bio_split", "mean_mse_contrast",
            "split_gap_meas", "split_gap_pred", "split_gap_recovery_pct",
        ],
    )
    d_la, n_la = check_table_parity(
        df_la,
        "p3_levelA_cohort_drug_magnitude.csv",
        ["dataset", "fold", "space", "arm"],
        val_cols=["cohort_drug_mean_slope", "cohort_drug_mean_rms_ratio", "cohort_drug_mean_r2"],
        ref_filter=lambda df: df[df["dataset"] == "Parse_PBMC"],
    )

    checks["r03_parity_9metric_levels_max_diff"] = d_9l
    checks["r03_parity_9metric_levels_n_cells"] = n_9l
    checks["r03_parity_9metric_deltas_max_diff"] = d_9d
    checks["r03_parity_9metric_deltas_n_cells"] = n_9d
    checks["r03_parity_sec5_5models_max_diff"] = d_s5
    checks["r03_parity_sec5_5models_n_cells"] = n_s5
    checks["r03_parity_hallmark_rankings_max_diff"] = d_hm
    checks["r03_parity_hallmark_rankings_n_cells"] = n_hm
    checks["r03_parity_magnitude_recovery_max_diff"] = d_mg
    checks["r03_parity_magnitude_recovery_n_cells"] = n_mg
    checks["r03_parity_levelA_parse_max_diff"] = d_la
    checks["r03_parity_levelA_parse_n_cells"] = n_la
    print(
        f"  [Parity vs r03] PASS (<= {PARITY_TOL:.0e}): "
        f"9m_lvl={d_9l:.2e} ({n_9l}), 9m_del={d_9d:.2e} ({n_9d}), "
        f"sec5={d_s5:.2e} ({n_s5}), hm={d_hm:.2e} ({n_hm}), "
        f"mag={d_mg:.2e} ({n_mg}), lvlA={d_la:.2e} ({n_la})",
        flush=True,
    )


def run_task2(res_dir: Path, checks: dict) -> None:
    t0 = time.monotonic()
    res_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== [Task 2] Parse PBMC Cell-Type-Matched Non-Neural Baseline ===", flush=True)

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
        assert len(iones_arr) == 1, f"Expected unique all-ones multiset in {grp}, got {iones_arr}"
        C_don_u[grp] = uc
        C_don_inv[grp] = inv
        C_don_iones[grp] = int(iones_arr[0])

    # Arm catalogs
    PARSE_DET = [
        "Pooled_baseline",
        "Pooled+const",
        "Pooled+unified",
        "CellType_baseline",
        "CellType+unified",
        "CellType_eq_baseline",
        "CellType_eq+unified",
        "CellType+unified_ct_refit",
        "CellType_eq+unified_ct_refit",
    ]
    PARSE_MOD_SUB = ["raw", "zero", "const", "unified", "old_genewise"]
    PER_MOD_HM_SUB = ["raw", "unified"]  # Clean per-model Hallmark rows (Summary-statistics, DeepSets)
    hm_mod_group_names = [f"{d}:{a}" for d in ("replay", "ir") for a in PARSE_MOD_SUB]
    hm_per_mod_names = [
        f"{d}:{a}:{m}"
        for d in ("replay", "ir")
        for a in PER_MOD_HM_SUB
        for m in ("Summary-statistics", "DeepSets")
    ]
    hm_arm_names = PARSE_DET + hm_mod_group_names + hm_per_mod_names + ["Input_bag", "sIB"]
    n_hm_arms = len(hm_arm_names)
    hm_per_mod_specs = [
        (hm_mod_group_names.index(f"{d}:{a}"), 0 if m == "Summary-statistics" else 1)
        for d in ("replay", "ir")
        for a in PER_MOD_HM_SUB
        for m in ("Summary-statistics", "DeepSets")
    ]

    # Magnitude arms: 7 deterministic + 6 neural 6-fit means + 4 neural per-model 3-fit means
    MAG_MOD_SUB = ["raw", "const", "unified"]
    MAG_MOD_GROUP_ARMS = [f"{d}:{a}" for d in ("replay", "ir") for a in MAG_MOD_SUB]
    MAG_PER_MOD_ARMS = [
        f"{d}:unified:{m}"
        for d in ("replay", "ir")
        for m in ("Summary-statistics", "DeepSets")
    ]
    MAG_ARMS = PARSE_DET + MAG_MOD_GROUP_ARMS + MAG_PER_MOD_ARMS
    MAG_SCOPES = (
        "pooled_12ctx_all50_hallmark",
        "pure_donor_ct_centered_all50_hallmark",
        "pure_donor_ct_centered_IFN_programs",
    )

    acc_hm: dict[tuple, dict] = {}
    all_hm_keys: set[tuple] = set()

    def get_hm_acc(grp: str, key: tuple, U_g: int) -> dict:
        all_hm_keys.add(key)
        gk = (grp, *key)
        a = acc_hm.get(gk)
        if a is None:
            a = {"s": np.zeros((n_hm_arms, U_g)), "c": np.zeros((n_hm_arms, U_g)), "n": 0}
            acc_hm[gk] = a
        return a

    # Magnitude bootstrap accumulators across G1, G2, G3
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

    mag_pt_arm = {
        (sc, a): {"cp": 0.0, "vp": 0.0, "ms": 0.0, "gp": 0.0}
        for sc in MAG_SCOPES
        for a in MAG_ARMS
    }
    mag_b_arm = {
        (sc, a): {
            "cp": np.zeros(HM_B, dtype=np.float64),
            "vp": np.zeros(HM_B, dtype=np.float64),
            "ms": np.zeros(HM_B, dtype=np.float64),
            "gp": np.zeros(HM_B, dtype=np.float64),
        }
        for sc in MAG_SCOPES
        for a in MAG_ARMS
    }

    tables_9m: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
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
        )
    }
    group_donors: dict[str, list[str]] = {}
    diag_rows: list[dict] = []
    levelA_rows: list[dict] = []
    fallback_units_all: list[dict] = []
    fallback_counts: dict[str, int] = {}

    max_rp_rebuilt_diff = 0.0
    max_ct_proj_resid = 0.0
    max_ct_eq_proj_resid = 0.0
    max_ct_inf_diff = 0.0
    max_ct_eq_inf_diff = 0.0
    tot_ridge_ok = 0
    tot_ridge_den = 0
    tot_cent_ok = 0
    tot_cent_den = 0
    tot_loo_ok = 0
    tot_loo_den = 0

    rc = CM.F["row_correlation"]

    for group in GROUPS:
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

        # ------------------------------------------------------------------
        # 1. Strict zero-donor-leakage cell-type-matched cytokine responses
        # ------------------------------------------------------------------
        with np.load(PP.ROOT / f"parse-pbmc-inputs/inputs/{group}/training_constants.npz") as zc:
            r_input = zc["r_input"].astype(np.float64)
        n_p, n_g = r_input.shape

        tu = tr["units"]
        t_ci_map = {c: i for i, c in enumerate(t_labels)}
        t_ui = np.array([t_ci_map[str(c)] for c in tu["context"]], dtype=np.int64)
        t_pc = tu["p_code"].astype(np.int64)
        t_w = tu["weight"].astype(np.float64)
        change_tr = tu["truth"].astype(np.float64) - tr["C"].astype(np.float64)[t_ui]

        # Verify zero-leakage pooled r_p_rebuilt matches r_input <= 1e-6
        w_p_tr = np.bincount(t_pc, weights=t_w, minlength=n_p)
        ok_p_tr = w_p_tr > 0.0
        wc_p_tr = np.zeros((n_p, n_g), dtype=np.float64)
        np.add.at(wc_p_tr, t_pc, change_tr * t_w[:, None])
        r_p_rebuilt = np.zeros_like(r_input)
        r_p_rebuilt[ok_p_tr] = wc_p_tr[ok_p_tr] / w_p_tr[ok_p_tr, None]
        rp_diff = float(np.max(np.abs(r_p_rebuilt - r_input)))
        assert rp_diff <= 1e-6, f"[{group}] r_p_rebuilt mismatch vs r_input: {rp_diff:.3e}"
        max_rp_rebuilt_diff = max(max_rp_rebuilt_diff, rp_diff)

        uniq_ct = sorted(set(t_ctypes.tolist()))
        assert uniq_ct == sorted(set(h_ctypes.tolist()))
        ct_to_i = {ct: i for i, ct in enumerate(uniq_ct)}
        n_ct = len(uniq_ct)
        t_ctypes_idx = np.array([ct_to_i[ct] for ct in t_ctypes], dtype=np.int64)
        t_u_ct_idx = t_ctypes_idx[t_ui]
        h_ctypes_idx = np.array([ct_to_i[ct] for ct in h_ctypes], dtype=np.int64)
        h_u_ct_idx = h_ctypes_idx[ui]
        h_pc = u["p_code"].astype(np.int64)

        r_ct, has_tr_ct = build_celltype_responses(
            change_tr, t_u_ct_idx, t_pc, t_w, r_input, n_ct, weighted=True
        )
        r_ct_eq, has_tr_ct_eq = build_celltype_responses(
            change_tr, t_u_ct_idx, t_pc, t_w, r_input, n_ct, weighted=False
        )
        assert np.array_equal(has_tr_ct, has_tr_ct_eq)

        # Log exact fallback units on held-out contexts
        fb_mask = ~has_tr_ct[h_u_ct_idx, h_pc]
        fb_rows = np.flatnonzero(fb_mask)
        fb_list_g = []
        for idx_fb in fb_rows:
            rec_fb = {
                "group": group,
                "context": str(ctx[idx_fb]),
                "cell_type": str(h_ctypes[ui[idx_fb]]),
                "p_code": int(h_pc[idx_fb]),
            }
            fallback_units_all.append(rec_fb)
            fb_list_g.append(f"{rec_fb['context']}:p{rec_fb['p_code']}")
        fallback_counts[group] = len(fb_rows)
        if group == "G1":
            assert len(fb_rows) == 1 and fallback_units_all[-1]["cell_type"] == "CD4 Naive" and fallback_units_all[-1]["p_code"] == 61, (
                f"Unexpected G1 fallback units: {fb_list_g}"
            )
        else:
            assert len(fb_rows) == 0, f"Unexpected {group} fallback units: {fb_list_g}"

        CT_raw = b_u + r_ct[h_u_ct_idx, h_pc]
        CT_eq_raw = b_u + r_ct_eq[h_u_ct_idx, h_pc]
        assert np.all(np.isfinite(CT_raw)), f"[{group}] Non-finite values in CT_raw"
        assert np.all(np.isfinite(CT_eq_raw)), f"[{group}] Non-finite values in CT_eq_raw"

        # ------------------------------------------------------------------
        # 2. Frozen unified offset + zero-leakage cell-type inference verification
        # ------------------------------------------------------------------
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
        off_const = g["K"].astype(np.float64)
        off_old = g["H"].astype(np.float64)
        offs = {
            "zero": np.zeros_like(off_uni),
            "const": off_const,
            "unified": off_uni,
            "old_genewise": off_old,
        }

        # Exact non-double-counting shared correction for CellType and CellType_eq
        cm_keys, cm_vals = PI.ctx_mean(CT_raw - A_, ctx, w)
        assert cm_keys == h_labels, f"[{group}] ctx_mean key order mismatch for CT_raw"
        CT_rem = CT_raw - cm_vals[ui]
        CT_uni = CT_rem + off_uni[ui]
        ct_proj_resid = float(np.max(np.abs(PI.ctx_mean(CT_uni - A_, ctx, w)[1] - off_uni)))
        assert ct_proj_resid <= 1e-14, f"[{group}] CT_uni projection residual {ct_proj_resid:.3e} > 1e-14"
        max_ct_proj_resid = max(max_ct_proj_resid, ct_proj_resid)

        cm_eq_keys, cm_eq_vals = PI.ctx_mean(CT_eq_raw - A_, ctx, w)
        assert cm_eq_keys == h_labels, f"[{group}] ctx_mean key order mismatch for CT_eq_raw"
        CT_eq_rem = CT_eq_raw - cm_eq_vals[ui]
        CT_eq_uni = CT_eq_rem + off_uni[ui]
        ct_eq_proj_resid = float(np.max(np.abs(PI.ctx_mean(CT_eq_uni - A_, ctx, w)[1] - off_uni)))
        assert ct_eq_proj_resid <= 1e-14, f"[{group}] CT_eq_uni projection residual {ct_eq_proj_resid:.3e} > 1e-14"
        max_ct_eq_proj_resid = max(max_ct_eq_proj_resid, ct_eq_proj_resid)

        # Untreated cell-type classifier verification (zero held-out label dependence)
        pred_ct_ridge = UO.infer_stratum_ridge(X_tr, t_ctypes, X_te, penalty=1.0)
        pred_ct_cent = UO.infer_stratum_centroid(X_tr, t_ctypes, X_te)
        ridge_ok = int(np.sum(pred_ct_ridge == h_ctypes))
        cent_ok = int(np.sum(pred_ct_cent == h_ctypes))
        assert ridge_ok == len(h_ctypes), f"[{group}] Ridge cell-type accuracy {ridge_ok}/{len(h_ctypes)}"
        tot_ridge_ok += ridge_ok
        tot_ridge_den += len(h_ctypes)
        tot_cent_ok += cent_ok
        tot_cent_den += len(h_ctypes)

        # LOO-donor training accuracy of ridge classifier (24/24 per fold = 72/72)
        loo_ok = 0
        for don in np.unique(t_donors):
            m_out = t_donors == don
            pr_loo = UO.infer_stratum_ridge(X_tr[~m_out], t_ctypes[~m_out], X_tr[m_out], penalty=1.0)
            loo_ok += int(np.sum(pr_loo == t_ctypes[m_out]))
        assert loo_ok == len(t_labels), f"[{group}] LOO-donor ridge accuracy {loo_ok}/{len(t_labels)}"
        tot_loo_ok += loo_ok
        tot_loo_den += len(t_labels)

        off_uni_inf = ufit.predict(X_te, strata_te=None, infer_stratum="ridge")
        off_inf_diff = float(np.max(np.abs(off_uni_inf - off_uni)))
        assert off_inf_diff == 0.0, f"[{group}] off_uni_inf != off_uni: {off_inf_diff:.3e}"

        inf_h_ct_idx = np.array([ct_to_i[str(ct)] for ct in pred_ct_ridge], dtype=np.int64)[ui]
        CT_inf_raw = b_u + r_ct[inf_h_ct_idx, h_pc]
        CT_inf_uni = CT_inf_raw - PI.ctx_mean(CT_inf_raw - A_, ctx, w)[1][ui] + off_uni_inf[ui]
        ct_inf_diff = float(np.max(np.abs(CT_inf_uni - CT_uni)))
        assert ct_inf_diff == 0.0, f"[{group}] CellType_inferred+unified != CellType+unified: {ct_inf_diff:.3e}"
        max_ct_inf_diff = max(max_ct_inf_diff, max(off_inf_diff, ct_inf_diff))

        CT_eq_inf_raw = b_u + r_ct_eq[inf_h_ct_idx, h_pc]
        CT_eq_inf_uni = CT_eq_inf_raw - PI.ctx_mean(CT_eq_inf_raw - A_, ctx, w)[1][ui] + off_uni_inf[ui]
        ct_eq_inf_diff = float(np.max(np.abs(CT_eq_inf_uni - CT_eq_uni)))
        assert ct_eq_inf_diff == 0.0, f"[{group}] CellType_eq_inferred+unified != CellType_eq+unified: {ct_eq_inf_diff:.3e}"
        max_ct_eq_inf_diff = max(max_ct_eq_inf_diff, ct_eq_inf_diff)

        # ------------------------------------------------------------------
        # 3. Diagnostic appendix check: CellType+unified_ct_refit (& eq variant)
        # ------------------------------------------------------------------
        o_ct_keys, o_ct = PI.ctx_mean(change_tr - r_ct[t_u_ct_idx, t_pc], tu["context"], t_w)
        assert o_ct_keys == t_labels
        ct_refit_hook, ct_lodo_stats = make_ct_lodo_refit_hook(
            change_tr, t_ui, t_u_ct_idx, t_pc, t_w, t_donors, t_ctypes_idx, n_ct, n_p, weighted=True
        )
        ufit_ct = UO.fit_unified_offset(
            X_tr, o_ct, t_donors, t_ctypes,
            refit_hook=ct_refit_hook, feature_mode="unstd", min_groups_for_global=4,
        )
        off_ct_refit = ufit_ct.predict(X_te, strata_te=h_ctypes)
        CT_uni_refit = CT_raw + off_ct_refit[ui]

        o_ct_eq_keys, o_ct_eq = PI.ctx_mean(change_tr - r_ct_eq[t_u_ct_idx, t_pc], tu["context"], t_w)
        assert o_ct_eq_keys == t_labels
        ct_eq_refit_hook, ct_eq_lodo_stats = make_ct_lodo_refit_hook(
            change_tr, t_ui, t_u_ct_idx, t_pc, t_w, t_donors, t_ctypes_idx, n_ct, n_p, weighted=False
        )
        ufit_ct_eq = UO.fit_unified_offset(
            X_tr, o_ct_eq, t_donors, t_ctypes,
            refit_hook=ct_eq_refit_hook, feature_mode="unstd", min_groups_for_global=4,
        )
        off_ct_eq_refit = ufit_ct_eq.predict(X_te, strata_te=h_ctypes)
        CT_eq_uni_refit = CT_eq_raw + off_ct_eq_refit[ui]

        def group_mse_parts(Q_mat: np.ndarray) -> tuple[float, float, float]:
            Xc_m = np.maximum(Q_mat, 0.0)
            err = Xc_m - T
            c_err = PI.ctx_mean(err, ctx, w)[1][ui]
            s_err = err - c_err
            tot = float(np.average(np.mean(err * err, axis=1), weights=w))
            com = float(np.average(np.mean(c_err * c_err, axis=1), weights=w))
            spc = float(np.average(np.mean(s_err * s_err, axis=1), weights=w))
            return tot, com, spc

        puni_tot_g, _, _ = group_mse_parts(A_ + off_uni[ui])
        ct_raw_tot_g, _, _ = group_mse_parts(CT_raw)
        ct_uni_tot_g, _, _ = group_mse_parts(CT_uni)
        ct_ref_tot_g, ct_ref_com_g, ct_ref_spc_g = group_mse_parts(CT_uni_refit)
        ct_eq_raw_tot_g, _, _ = group_mse_parts(CT_eq_raw)
        ct_eq_uni_tot_g, _, _ = group_mse_parts(CT_eq_uni)
        ct_eq_ref_tot_g, ct_eq_ref_com_g, ct_eq_ref_spc_g = group_mse_parts(CT_eq_uni_refit)

        diag_rows.append({
            "group": group,
            "n_train_ctx": len(t_labels),
            "n_heldout_ctx": len(h_labels),
            "n_train_units": int(len(t_pc)),
            "n_heldout_units": int(len(h_pc)),
            "r_p_rebuilt_max_abs_diff": rp_diff,
            "n_fallback_units": len(fb_rows),
            "fallback_details": ";".join(fb_list_g),
            "ridge_ct_acc_heldout_num": ridge_ok,
            "ridge_ct_acc_heldout_den": len(h_ctypes),
            "ridge_ct_acc_heldout": ridge_ok / len(h_ctypes),
            "centroid_ct_acc_heldout_num": cent_ok,
            "centroid_ct_acc_heldout_den": len(h_ctypes),
            "centroid_ct_acc_heldout": cent_ok / len(h_ctypes),
            "ridge_ct_loo_train_num": loo_ok,
            "ridge_ct_loo_train_den": len(t_labels),
            "ridge_ct_loo_train": loo_ok / len(t_labels),
            "ct_proj_max_resid": ct_proj_resid,
            "ct_eq_proj_max_resid": ct_eq_proj_resid,
            "off_uni_inferred_max_diff": off_inf_diff,
            "ct_inferred_max_diff": ct_inf_diff,
            "ct_eq_inferred_max_diff": ct_eq_inf_diff,
            "clip_frac_pooled_base": float((A_ < 0.0).mean()),
            "clip_frac_pooled_uni": float(((A_ + off_uni[ui]) < 0.0).mean()),
            "clip_frac_ct_raw": float((CT_raw < 0.0).mean()),
            "clip_frac_ct_rem": float((CT_rem < 0.0).mean()),
            "clip_frac_ct_uni": float((CT_uni < 0.0).mean()),
            "clip_frac_ct_eq_raw": float((CT_eq_raw < 0.0).mean()),
            "clip_frac_ct_eq_rem": float((CT_eq_rem < 0.0).mean()),
            "clip_frac_ct_eq_uni": float((CT_eq_uni < 0.0).mean()),
            "ufit_w0": float(ufit.weights[0]),
            "ufit_w1": float(ufit.weights[1]),
            "ufit_w2": float(ufit.weights[2]),
            "ufit_lam_gene": float(ufit.lam_gene),
            "ufit_lam_global": float(ufit.lam_global),
            "ufit_oof_mse": float(ufit.oof_mse),
            "ct_refit_w0": float(ufit_ct.weights[0]),
            "ct_refit_w1": float(ufit_ct.weights[1]),
            "ct_refit_w2": float(ufit_ct.weights[2]),
            "ct_refit_lam_gene": float(ufit_ct.lam_gene),
            "ct_refit_lam_global": float(ufit_ct.lam_global),
            "ct_refit_oof_mse": float(ufit_ct.oof_mse),
            "ct_refit_inner_lodo_fallbacks": int(ct_lodo_stats["inner_lodo_ct_fallbacks"]),
            "ct_refit_heldout_mse": ct_ref_tot_g,
            "ct_refit_heldout_mse_common": ct_ref_com_g,
            "ct_refit_heldout_mse_contrast": ct_ref_spc_g,
            "ct_uni_heldout_mse": ct_uni_tot_g,
            "ct_raw_heldout_mse": ct_raw_tot_g,
            "pooled_uni_heldout_mse": puni_tot_g,
            "ct_eq_refit_w0": float(ufit_ct_eq.weights[0]),
            "ct_eq_refit_w1": float(ufit_ct_eq.weights[1]),
            "ct_eq_refit_w2": float(ufit_ct_eq.weights[2]),
            "ct_eq_refit_lam_gene": float(ufit_ct_eq.lam_gene),
            "ct_eq_refit_lam_global": float(ufit_ct_eq.lam_global),
            "ct_eq_refit_oof_mse": float(ufit_ct_eq.oof_mse),
            "ct_eq_refit_inner_lodo_fallbacks": int(ct_eq_lodo_stats["inner_lodo_ct_fallbacks"]),
            "ct_eq_refit_heldout_mse": ct_eq_ref_tot_g,
            "ct_eq_refit_heldout_mse_common": ct_eq_ref_com_g,
            "ct_eq_refit_heldout_mse_contrast": ct_eq_ref_spc_g,
            "ct_eq_uni_heldout_mse": ct_eq_uni_tot_g,
            "ct_eq_raw_heldout_mse": ct_eq_raw_tot_g,
        })

        # ------------------------------------------------------------------
        # 4. Per-donor offset MSE & 9-metric + common/contrast MSE scoring
        # ------------------------------------------------------------------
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

        # Record exact clipped per-donor (total, common, contrast) for CellType_rem / CellType_eq_rem
        record_donor_mse_tuple("CellType_rem", np.maximum(CT_rem, 0.0))
        record_donor_mse_tuple("CellType_eq_rem", np.maximum(CT_eq_rem, 0.0))

        # Reference split controls & Hallmark program matrix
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

        # Level-A helper (exact parity with p3_levelA_cohort_drug_magnitude.csv on 2000_genes + Hallmark programs)
        u_pcs_he = np.unique(h_pc)
        y_resp_ref_g = T - C_ref_u
        y_resp_ref_p = y_resp_ref_g @ W_mat
        my_g_lvA = np.stack([w[h_pc == pc] @ y_resp_ref_g[h_pc == pc] / w[h_pc == pc].sum() for pc in u_pcs_he])
        my_p_lvA = np.stack([w[h_pc == pc] @ y_resp_ref_p[h_pc == pc] / w[h_pc == pc].sum() for pc in u_pcs_he])
        yc_g_lvA = my_g_lvA.ravel() - my_g_lvA.mean()
        yc_p_lvA = my_p_lvA.ravel() - my_p_lvA.mean()
        ynorm_g_u = float(np.sqrt(np.sum(w[:, None] * (y_resp_ref_g ** 2))))
        ynorm_p_u = float(np.sqrt(np.sum(w[:, None] * (y_resp_ref_p ** 2))))

        def record_levelA(arm_label: str, dg: np.ndarray, dp: np.ndarray) -> None:
            for space_s, P_m, my_m, yc_m, ynorm_u in (
                ("2000_genes", dg, my_g_lvA, yc_g_lvA, ynorm_g_u),
                ("hallmark_programs", dp, my_p_lvA, yc_p_lvA, ynorm_p_u),
            ):
                mp_m = np.stack([w[h_pc == pc] @ P_m[h_pc == pc] / w[h_pc == pc].sum() for pc in u_pcs_he])
                xc_m = mp_m.ravel() - mp_m.mean()
                rms_u = float(np.sqrt(np.sum(w[:, None] * (P_m ** 2)))) / max(ynorm_u, 1e-30)
                levelA_rows.append({
                    "dataset": "Parse_PBMC",
                    "fold": group,
                    "space": space_s,
                    "arm": arm_label,
                    "cohort_drug_mean_slope": float((xc_m @ yc_m) / max(float(yc_m @ yc_m), 1e-30)),
                    "cohort_drug_mean_rms_ratio": float(np.linalg.norm(mp_m) / max(float(np.linalg.norm(my_m)), 1e-30)),
                    "cohort_drug_mean_r2": float(1.0 - np.sum((mp_m - my_m) ** 2) / max(float(np.sum(yc_m ** 2)), 1e-30)),
                    "within_unit_total_rms_ratio": rms_u,
                })

        det_Q_map = {
            "Pooled_baseline": A_,
            "Pooled+const": A_ + off_const[ui],
            "Pooled+unified": A_ + off_uni[ui],
            "CellType_baseline": CT_raw,
            "CellType+unified": CT_uni,
            "CellType_eq_baseline": CT_eq_raw,
            "CellType_eq+unified": CT_eq_uni,
            "CellType+unified_ct_refit": CT_uni_refit,
            "CellType_eq+unified_ct_refit": CT_eq_uni_refit,
        }
        det_W = np.empty((len(PARSE_DET), len(T), n_hm), dtype=np.float64)
        for di_a, dname_a in enumerate(PARSE_DET):
            Q_d = det_Q_map[dname_a]
            uv = FM.fast_unit_values(Q_d, u, g["ref"], tcache, rc, WA, CM.pds_rows)
            pdon = PM.per_donor(uv, u, g["index"])
            Xc_d = np.maximum(Q_d, 0.0)
            pdon.update(parse_per_donor_mse_parts(Xc_d))
            PM.add(tables_9m.setdefault(dname_a, {}), pdon)
            # Cancellation-free response in gene and Hallmark program space
            dg_d = np.maximum(Q_d - b_u, -b_u)
            dp_d = dg_d @ W_mat
            det_W[di_a] = dp_d
            record_levelA(dname_a, dg_d, dp_d)
            if dname_a in donor_exact_mse:
                for dn in sorted(set(h_donors)):
                    id_d = PM.DONORS.index(dn)
                    donor_exact_mse[dname_a][dn] = (
                        float(pdon["mse"][0][id_d] / pdon["mse"][1][id_d]),
                        float(pdon["mse_common"][0][id_d] / pdon["mse_common"][1][id_d]),
                        float(pdon["mse_contrast"][0][id_d] / pdon["mse_contrast"][1][id_d]),
                    )

        # Score 12 neural NPZ fits for this group (2 models x 3 seeds x 2 designs)
        mod_W = np.empty((2, len(PARSE_MOD_SUB), 2, 3, len(T), n_hm), dtype=np.float64)
        mod_dg_sum = {f"{d}:{a}": np.zeros_like(T) for d in ("replay", "ir") for a in MAG_MOD_SUB}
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
                        dg_m = Xc - b_u
                        dp_m = dg_m @ W_mat
                        mod_W[di, sa_i, mi, si] = dp_m
                        if sub_a in MAG_MOD_SUB:
                            mod_dg_sum[f"{dname}:{sub_a}"] += dg_m / 6.0

        for d_idx, dname in enumerate(("replay", "ir")):
            for sub_a in MAG_MOD_SUB:
                sa_i = PARSE_MOD_SUB.index(sub_a)
                key_m = f"{dname}:{sub_a}"
                dp_ens = mod_W[d_idx, sa_i].reshape(6, len(T), n_hm).mean(axis=0)
                record_levelA(key_m, mod_dg_sum[key_m], dp_ens)
        del mod_dg_sum

        # ------------------------------------------------------------------
        # 5. Parse Hallmark cross-donor rankings (CA_input_vs_TminusCB_ref)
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

        n_mod_tot = 2 * len(PARSE_MOD_SUB)
        h_pred_flat = mod_W.reshape(n_mod_tot, 6, len(T), n_hm)

        def accum_hm(scope_m: str, rt_v: float, rb: np.ndarray, fnames: list[str]) -> None:
            bname = bin_rho_train(rt_v)
            n_det_c = len(PARSE_DET)
            det_r = rb[:, :n_det_c].T  # (n_det_c, U_g)
            mod = rb[:, n_det_c:n_det_c + n_mod_tot * 6].reshape(U_g, n_mod_tot, 6)
            fm = np.isfinite(mod)
            cm = fm.sum(axis=2)
            with np.errstate(invalid="ignore", divide="ignore"):
                mm = np.where(cm > 0, np.where(fm, mod, 0.0).sum(axis=2) / cm, np.nan).T
            # Per-model (Summary-statistics = 0:3, DeepSets = 3:6)
            pm_rows = []
            for m_grp_idx, m_half in hm_per_mod_specs:
                sl = mod[:, m_grp_idx, (0 if m_half == 0 else 3):(3 if m_half == 0 else 6)]
                f_sl = np.isfinite(sl)
                c_sl = f_sl.sum(axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    pm_rows.append(np.where(c_sl > 0, np.where(f_sl, sl, 0.0).sum(axis=1) / c_sl, np.nan))
            pm_mat = np.stack(pm_rows, axis=0)
            pos_ib = n_det_c + n_mod_tot * 6
            sgn_col = pos_ib if rt_v >= 0.0 else (pos_ib + 1)
            v_all = np.vstack([det_r, mm, pm_mat, rb[:, pos_ib][None, :], rb[:, sgn_col][None, :]])
            fa = np.isfinite(v_all)
            vz = np.where(fa, v_all, 0.0)
            ff = fa.astype(np.float64)
            for fn in fnames:
                for bl in (bname, "all"):
                    ac = get_hm_acc(group, (scope_m, fn, bl), U_g)
                    ac["s"] += vz
                    ac["c"] += ff
                    ac["n"] += 1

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
            X_det12 = np.zeros((len(PARSE_DET), 12, n_hm))
            X_det12[:, h_cis, :] = det_W[:, h_rows, :]
            X_mod12 = np.zeros((n_mod_tot * 6, 12, n_hm))
            X_mod12[:, h_cis, :] = h_pred_flat[:, :, h_rows, :].reshape(n_mod_tot * 6, len(h_rows), n_hm)

            w1 = C_ctx * keep12[None, :]
            tot = w1.sum(axis=1)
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
                X_all = np.vstack([
                    X_det12[:, :, hi],
                    X_mod12[:, :, hi],
                    h_b_W[:, hi][None, :],
                    -h_b_W[:, hi][None, :],
                ])
                yk = np.where(keep12, Y_ref[:, hi], 0.0)
                Sy = np.where(pok, np.sign(yk[None, :] - yk[:, None]), 0.0)
                dy = C_ctx @ Sy
                vy = np.sum(w1 * dy * dy, axis=1)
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
                    X_all4 = np.vstack([
                        X_det12[:, c_idx_h, hi],
                        X_mod12[:, c_idx_h, hi],
                        h_b_W[c_idx_h, hi][None, :],
                        -h_b_W[c_idx_h, hi][None, :],
                    ])
                    yk4 = Y_ref[c_idx_h, hi]
                    Sy4 = np.sign(yk4[None, :] - yk4[:, None])
                    dy4 = C4 @ Sy4
                    vy4 = np.sum(C4 * dy4 * dy4, axis=1)
                    rb4 = fast_spearman_vs_y_tol(X_all4, dy4, vy4, k4, C4, C4, tot4, vx4)
                    accum_hm("within_celltype_4donor", float(rt_ct[hi]), rb4, fnames)

        # ------------------------------------------------------------------
        # 6. Parse Level-B Magnitude Recovery (exact 35-multiset donor bootstrap)
        # ------------------------------------------------------------------
        Y_ref_W = y_resp_ref_p
        Y_in_W = (T - C_in_u) @ W_mat
        ifn_idx_arr = np.array([idx_ifna, idx_ifng], dtype=np.int64)

        # Collect arm fit arrays for magnitude recovery:
        #   deterministic arms: list of 1 array (len(T), n_hm), snap_const=True
        #   neural 6-fit arms:  list of 6 arrays (2 models x 3 seeds), snap_const=False
        #   neural per-model:   list of 3 arrays (3 seeds), snap_const=False
        mag_fit_bank: dict[str, tuple[list[np.ndarray], bool]] = {}
        for di_a, dname_a in enumerate(PARSE_DET):
            mag_fit_bank[dname_a] = ([det_W[di_a]], True)
        for d_i, dname in enumerate(("replay", "ir")):
            for sub_a in MAG_MOD_SUB:
                sa_i = PARSE_MOD_SUB.index(sub_a)
                fits6 = [mod_W[d_i, sa_i, mi, si] for mi in range(2) for si in range(3)]
                mag_fit_bank[f"{dname}:{sub_a}"] = (fits6, False)
                if sub_a == "unified":
                    mag_fit_bank[f"{dname}:unified:Summary-statistics"] = (fits6[:3], False)
                    mag_fit_bank[f"{dname}:unified:DeepSets"] = (fits6[3:], False)

        # Group-level multiset accumulators for all 3 scopes -> mapped once via inv_g at end of group!
        g_vr = {sc: np.zeros(U_g, dtype=np.float64) for sc in MAG_SCOPES}
        g_cs = {sc: np.zeros(U_g, dtype=np.float64) for sc in MAG_SCOPES}
        g_gm = {sc: np.zeros(U_g, dtype=np.float64) for sc in MAG_SCOPES}
        g_cnt = {sc: np.zeros(U_g, dtype=np.float64) for sc in MAG_SCOPES}
        g_cnt_g = {sc: np.zeros(U_g, dtype=np.float64) for sc in MAG_SCOPES}
        g_arm = {
            (sc, a): {
                "cp": np.zeros(U_g, dtype=np.float64),
                "vp": np.zeros(U_g, dtype=np.float64),
                "ms": np.zeros(U_g, dtype=np.float64),
                "gp": np.zeros(U_g, dtype=np.float64),
            }
            for sc in MAG_SCOPES
            for a in MAG_ARMS
        }

        for pc_v in sorted(set(h_pc.tolist())):
            h_rows = np.flatnonzero(h_pc == pc_v)
            n_c = len(h_rows)
            if n_c < 8:
                continue
            cis = ui[h_rows]
            cts = h_ctypes[cis]
            W_u = C_ctx[:, cis]  # (U_g, n_c)
            sw = W_u.sum(axis=1)
            sw2 = (W_u * W_u).sum(axis=1)
            yr_p = Y_ref_W[h_rows]  # (n_c, n_hm)
            yi_p = Y_in_W[h_rows]

            # Build both centering contexts: pooled (ct_center=False) and within-ct (ct_center=True)
            ct_masks = [cts == ct_u for ct_u in uniq_ct if np.any(cts == ct_u)]

            # --- Mode A: pooled_12ctx_all50_hallmark (ct_center=False) ---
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

            # --- Mode B: within-ct centered (all50_hallmark & IFN_programs simultaneously) ---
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

            # Exact unbiased within-ct effective-df denominator, matching n_c - 1 identically on i_ones!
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

            vr_ct_j = np.sum(W_u[:, :, None] * dyr_ct * dyr_ct, axis=1)  # (U_g, n_hm)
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

            # Accumulate every arm (averaging single-fit moments BEFORE summing across entries!)
            for aname in MAG_ARMS:
                fits_list, snap_flag = mag_fit_bank[aname]
                inv_nf = 1.0 / len(fits_list)
                acc_pl = g_arm[(sc_pl, aname)]
                acc_50 = g_arm[(sc_ct50, aname)]
                acc_ifn = g_arm[(sc_ctifn, aname)]
                for fit_mat in fits_list:
                    xp = fit_mat[h_rows]  # (n_c, n_hm)
                    # Pooled
                    dxp_pl = xp[None, :, :] - ((W_u @ xp) / sw_s)[:, None, :]
                    if snap_flag:
                        dxp_pl = _snap_centered_3d(dxp_pl, xp, None)
                    xp_o_pl = np.take_along_axis(dxp_pl, ord_pl, axis=1)
                    acc_pl["cp"] += inv_nf * np.where(valid_pl, np.sum(W_u[:, :, None] * dxp_pl * dyr_pl, axis=(1, 2)) / d_pl_safe, 0.0)
                    acc_pl["vp"] += inv_nf * np.where(valid_pl, np.sum(W_u[:, :, None] * dxp_pl * dxp_pl, axis=(1, 2)) / d_pl_safe, 0.0)
                    acc_pl["ms"] += inv_nf * np.where(valid_pl, np.sum(W_u[:, :, None] * ((dxp_pl - dyr_pl) ** 2), axis=(1, 2)) / d_pl_safe, 0.0)
                    acc_pl["gp"] += inv_nf * np.where(ok_g_pl, np.sum(wdiff_pl * xp_o_pl, axis=(1, 2)), 0.0)

                    # Within-ct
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

        # Map this group's 35-multiset accumulators onto the 5,000 bootstrap draws & exact i_ones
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
            for aname in MAG_ARMS:
                src_a = g_arm[(sc, aname)]
                dst_pt = mag_pt_arm[(sc, aname)]
                dst_b = mag_b_arm[(sc, aname)]
                for k_m in ("cp", "vp", "ms", "gp"):
                    dst_pt[k_m] += float(src_a[k_m][i_ones])
                    dst_b[k_m] += src_a[k_m][inv_g]

        print(f"  [Task 2 Parse {group}] done in {time.monotonic()-tg:.1f}s (RSS {rss_mb():.0f} MB)", flush=True)
        del g, sd, tr, he, mod_W, det_W, mag_fit_bank
        trim_mem()

    # ======================================================================
    # SAVE DIAGNOSTICS CSV
    # ======================================================================
    assert tot_ridge_ok == 36 and tot_ridge_den == 36, f"Expected 36/36 ridge accuracy, got {tot_ridge_ok}/{tot_ridge_den}"
    assert tot_loo_ok == 72 and tot_loo_den == 72, f"Expected 72/72 LOO accuracy, got {tot_loo_ok}/{tot_loo_den}"
    df_diag = pd.DataFrame(diag_rows)
    sum_row = {
        "group": "all_3_groups",
        "n_train_ctx": int(df_diag["n_train_ctx"].sum()),
        "n_heldout_ctx": int(df_diag["n_heldout_ctx"].sum()),
        "n_train_units": int(df_diag["n_train_units"].sum()),
        "n_heldout_units": int(df_diag["n_heldout_units"].sum()),
        "r_p_rebuilt_max_abs_diff": max_rp_rebuilt_diff,
        "n_fallback_units": int(df_diag["n_fallback_units"].sum()),
        "fallback_details": ";".join(x for x in df_diag["fallback_details"] if x),
        "ridge_ct_acc_heldout_num": tot_ridge_ok,
        "ridge_ct_acc_heldout_den": tot_ridge_den,
        "ridge_ct_acc_heldout": tot_ridge_ok / tot_ridge_den,
        "centroid_ct_acc_heldout_num": tot_cent_ok,
        "centroid_ct_acc_heldout_den": tot_cent_den,
        "centroid_ct_acc_heldout": tot_cent_ok / tot_cent_den,
        "ridge_ct_loo_train_num": tot_loo_ok,
        "ridge_ct_loo_train_den": tot_loo_den,
        "ridge_ct_loo_train": tot_loo_ok / tot_loo_den,
        "ct_proj_max_resid": max_ct_proj_resid,
        "ct_eq_proj_max_resid": max_ct_eq_proj_resid,
        "off_uni_inferred_max_diff": float(df_diag["off_uni_inferred_max_diff"].max()),
        "ct_inferred_max_diff": max_ct_inf_diff,
        "ct_eq_inferred_max_diff": max_ct_eq_inf_diff,
    }
    for c_avg in (
        "clip_frac_pooled_base", "clip_frac_pooled_uni",
        "clip_frac_ct_raw", "clip_frac_ct_rem", "clip_frac_ct_uni",
        "clip_frac_ct_eq_raw", "clip_frac_ct_eq_rem", "clip_frac_ct_eq_uni",
        "ufit_w0", "ufit_w1", "ufit_w2", "ufit_oof_mse",
        "ct_refit_w0", "ct_refit_w1", "ct_refit_w2", "ct_refit_oof_mse",
        "ct_refit_heldout_mse", "ct_refit_heldout_mse_common", "ct_refit_heldout_mse_contrast",
        "ct_uni_heldout_mse", "ct_raw_heldout_mse", "pooled_uni_heldout_mse",
        "ct_eq_refit_w0", "ct_eq_refit_w1", "ct_eq_refit_w2", "ct_eq_refit_oof_mse",
        "ct_eq_refit_heldout_mse", "ct_eq_refit_heldout_mse_common", "ct_eq_refit_heldout_mse_contrast",
        "ct_eq_uni_heldout_mse", "ct_eq_raw_heldout_mse",
    ):
        sum_row[c_avg] = float(df_diag[c_avg].mean())
    for c_sum in ("ct_refit_inner_lodo_fallbacks", "ct_eq_refit_inner_lodo_fallbacks"):
        sum_row[c_sum] = int(df_diag[c_sum].sum())
    df_diag_full = pd.concat([df_diag, pd.DataFrame([sum_row])], ignore_index=True)
    df_diag_full.to_csv(res_dir / "t2_parse_celltype_diagnostics.csv", index=False)

    # ======================================================================
    # DOMAIN (a): 9-METRICS + COMMON/CONTRAST MSE (B=10,000 K12_strat)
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
        + [
            f"{d}:{a}:{m}"
            for d in ("replay", "ir")
            for a in ("raw", "unified", "const")
            for m in ("Summary-statistics", "DeepSets")
        ]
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
    df_9m_lvl = pd.DataFrame(p_lvl_rows)
    df_9m_lvl.to_csv(res_dir / "t2_parse_9metric_levels.csv", index=False)

    p_pairs = [
        # Non-neural comparisons
        ("Pooled+unified", "Pooled_baseline"),
        ("CellType_baseline", "Pooled_baseline"),
        ("CellType_eq_baseline", "Pooled_baseline"),
        ("CellType+unified", "Pooled+unified"),
        ("CellType_eq+unified", "Pooled+unified"),
        ("CellType_eq+unified", "CellType+unified"),
        ("CellType+unified", "CellType_baseline"),
        ("CellType_eq+unified", "CellType_eq_baseline"),
        # Exact r03 shared pairs + new CellType / CellType_eq pairs
        ("replay:unified", "Pooled+unified"),
        ("ir:unified", "Pooled+unified"),
        ("ir:unified", "replay:unified"),
        ("replay:unified", "CellType+unified"),
        ("ir:unified", "CellType+unified"),
        ("replay:unified", "CellType_eq+unified"),
        ("ir:unified", "CellType_eq+unified"),
        # Per-model vs Pooled+unified, CellType+unified, CellType_eq+unified
        ("replay:unified:Summary-statistics", "Pooled+unified"),
        ("replay:unified:DeepSets", "Pooled+unified"),
        ("ir:unified:Summary-statistics", "Pooled+unified"),
        ("ir:unified:DeepSets", "Pooled+unified"),
        ("replay:unified:Summary-statistics", "CellType+unified"),
        ("replay:unified:DeepSets", "CellType+unified"),
        ("ir:unified:Summary-statistics", "CellType+unified"),
        ("ir:unified:DeepSets", "CellType+unified"),
        ("replay:unified:Summary-statistics", "CellType_eq+unified"),
        ("replay:unified:DeepSets", "CellType_eq+unified"),
        ("ir:unified:Summary-statistics", "CellType_eq+unified"),
        ("ir:unified:DeepSets", "CellType_eq+unified"),
        # Risk R7 sensitivity: unified offset refitted directly on cell-type-matched residuals o_ct
        ("CellType+unified_ct_refit", "Pooled+unified"),
        ("CellType_eq+unified_ct_refit", "Pooled+unified"),
        ("CellType+unified_ct_refit", "CellType+unified"),
        ("CellType_eq+unified_ct_refit", "CellType_eq+unified"),
        ("replay:unified", "CellType+unified_ct_refit"),
        ("ir:unified", "CellType+unified_ct_refit"),
        ("replay:unified", "CellType_eq+unified_ct_refit"),
        ("ir:unified", "CellType_eq+unified_ct_refit"),
    ]
    p_del_rows = []
    for a1, a2 in p_pairs:
        is_nn_vs_ct = (a1.startswith("ir:") or a1.startswith("replay:")) and a2 in (
            "CellType+unified",
            "CellType_eq+unified",
            "CellType+unified_ct_refit",
            "CellType_eq+unified_ct_refit",
        )
        for m in PARSE_M_COLS:
            p1, b1 = p_curves[(a1, m)]
            p2, b2 = p_curves[(a2, m)]
            d_pt = p1 - p2
            d_b = b1 - b2
            rec: dict = {
                "contrast": f"{a1} - {a2}",
                "arm_1": a1,
                "arm_2": a2,
                "metric": m,
                "arm_1_val": p1,
                "arm_2_val": p2,
                "delta": d_pt,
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
            if is_nn_vs_ct and m in ("mse", "mse_contrast"):
                pp_pt, pp_b = p_curves[("Pooled+unified", m)]
                att = ratio_attribution_with_guard(p2 - pp_pt, b2 - pp_b, p1 - pp_pt, b1 - pp_b)
                rec["pct_nn_gain_explained_by_ct"] = att["pct_explained"]
                rec["pct_nn_gain_explained_by_ct_ci95_lo"] = att["pct_explained_ci95_lo"]
                rec["pct_nn_gain_explained_by_ct_ci95_hi"] = att["pct_explained_ci95_hi"]
                rec["pct_nn_gain_beyond_ct"] = att["pct_beyond"]
                rec["pct_nn_gain_beyond_ct_ci95_lo"] = att["pct_beyond_ci95_lo"]
                rec["pct_nn_gain_beyond_ct_ci95_hi"] = att["pct_beyond_ci95_hi"]
                rec["ratio_ci_status"] = att["ratio_ci_status"]
            p_del_rows.append(rec)
    df_9m_del = pd.DataFrame(p_del_rows)
    df_9m_del.to_csv(res_dir / "t2_parse_9metric_paired_deltas.csv", index=False)

    # ======================================================================
    # DOMAIN (b): 5-MODEL SECTION 5 vs Pooled+unified & CellType(+eq)+unified
    # ======================================================================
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

    sr_chk = vr5_s[(vr5_s.model == "summary") & (vr5_s.seed == 31002) & (vr5_s.arm == "removal")].set_index("donor").loc[d_names12]
    num_chk, den_chk = tables_9m["replay:zero:Summary-statistics:31002"]["mse"]
    our_rem_d = num_chk / den_chk
    vr5_rem_d = sr_chk["total"].to_numpy(np.float64) / sr_chk["weight"].to_numpy(np.float64)
    vr5_scale_diff = float(np.max(np.abs(vr5_rem_d - our_rem_d)))
    assert vr5_scale_diff <= 1e-6, f"VERIFY_R5 scale mismatch: {vr5_scale_diff}"

    anch_tot_12 = np.array([donor_exact_mse["Pooled_baseline"][dn][0] for dn in d_names12])
    anch_spc_12 = np.array([donor_exact_mse["Pooled_baseline"][dn][2] for dn in d_names12])
    puni_tot_exact_12 = np.array([donor_exact_mse["Pooled+unified"][dn][0] for dn in d_names12])
    ct_rem_tot_12 = np.array([donor_exact_mse["CellType_rem"][dn][0] for dn in d_names12])
    ct_rem_spc_12 = np.array([donor_exact_mse["CellType_rem"][dn][2] for dn in d_names12])
    ct_uni_exact_12 = np.array([donor_exact_mse["CellType+unified"][dn][0] for dn in d_names12])
    ct_uni_spc_exact_12 = np.array([donor_exact_mse["CellType+unified"][dn][2] for dn in d_names12])
    ct_eq_rem_tot_12 = np.array([donor_exact_mse["CellType_eq_rem"][dn][0] for dn in d_names12])
    ct_eq_rem_spc_12 = np.array([donor_exact_mse["CellType_eq_rem"][dn][2] for dn in d_names12])
    ct_eq_uni_exact_12 = np.array([donor_exact_mse["CellType_eq+unified"][dn][0] for dn in d_names12])
    ct_eq_uni_spc_exact_12 = np.array([donor_exact_mse["CellType_eq+unified"][dn][2] for dn in d_names12])

    delta_off_12 = np.array([donor_off_mse[(dn, "unified")] - donor_off_mse[(dn, "zero")] for dn in d_names12])
    puni_proj_matched = anch_tot_12 + delta_off_12
    ct_uni_proj_matched = ct_rem_tot_12 + delta_off_12
    ct_eq_uni_proj_matched = ct_eq_rem_tot_12 + delta_off_12

    d_ct_vs_puni_12 = ct_rem_tot_12 - anch_tot_12
    d_ct_eq_vs_puni_12 = ct_eq_rem_tot_12 - anch_tot_12
    b_ct_vs_puni = (K12_strat @ d_ct_vs_puni_12) / 12.0
    b_ct_eq_vs_puni = (K12_strat @ d_ct_eq_vs_puni_12) / 12.0

    sec5_ct_proj_max_diff = 0.0
    sec5_ct_eq_proj_max_diff = 0.0
    s5_rows = []
    all_orig_12, all_rem_12, all_spc_12, all_d1_err = [], [], [], []
    anch_mean = float(anch_tot_12.mean())

    def make_sec5_row(
        mlab: str,
        orig_12: np.ndarray,
        rem_12: np.ndarray,
        spc_12: np.ndarray,
        d1_err: float,
    ) -> dict:
        nonlocal sec5_ct_proj_max_diff, sec5_ct_eq_proj_max_diff
        nn_uni_12 = rem_12 + delta_off_12

        # Exact matched-basis projection identities (zero clipping-basis bias!)
        assert np.max(np.abs((nn_uni_12 - puni_proj_matched) - (rem_12 - anch_tot_12))) <= 1e-15
        id_ct = float(np.max(np.abs((nn_uni_12 - ct_uni_proj_matched) - (rem_12 - ct_rem_tot_12))))
        id_ct_eq = float(np.max(np.abs((nn_uni_12 - ct_eq_uni_proj_matched) - (rem_12 - ct_eq_rem_tot_12))))
        assert id_ct <= 1e-15, f"[{mlab}] CT matched-basis identity diff {id_ct:.3e}"
        assert id_ct_eq <= 1e-15, f"[{mlab}] CT_eq matched-basis identity diff {id_ct_eq:.3e}"
        sec5_ct_proj_max_diff = max(sec5_ct_proj_max_diff, id_ct)
        sec5_ct_eq_proj_max_diff = max(sec5_ct_eq_proj_max_diff, id_ct_eq)

        d_tot_12 = rem_12 - anch_tot_12
        d_tot_vs_exact_puni_12 = nn_uni_12 - puni_tot_exact_12
        d_spc_12 = spc_12 - anch_spc_12
        b_dtot = (K12_strat @ d_tot_12) / 12.0
        b_dspc = (K12_strat @ d_spc_12) / 12.0

        d_tot_ct_12 = rem_12 - ct_rem_tot_12
        d_tot_vs_exact_ct_12 = nn_uni_12 - ct_uni_exact_12
        d_spc_ct_12 = spc_12 - ct_rem_spc_12
        b_dtot_ct = (K12_strat @ d_tot_ct_12) / 12.0
        b_dspc_ct = (K12_strat @ d_spc_ct_12) / 12.0
        att_ct = ratio_attribution_with_guard(
            float(d_ct_vs_puni_12.mean()), b_ct_vs_puni, float(d_tot_12.mean()), b_dtot
        )

        d_tot_ct_eq_12 = rem_12 - ct_eq_rem_tot_12
        d_tot_vs_exact_ct_eq_12 = nn_uni_12 - ct_eq_uni_exact_12
        d_spc_ct_eq_12 = spc_12 - ct_eq_rem_spc_12
        b_dtot_ct_eq = (K12_strat @ d_tot_ct_eq_12) / 12.0
        b_dspc_ct_eq = (K12_strat @ d_spc_ct_eq_12) / 12.0
        att_ct_eq = ratio_attribution_with_guard(
            float(d_ct_eq_vs_puni_12.mean()), b_ct_eq_vs_puni, float(d_tot_12.mean()), b_dtot
        )

        ct_tot_lo = float(np.quantile(100.0 * b_dtot_ct / anch_mean, 0.025))
        ct_tot_hi = float(np.quantile(100.0 * b_dtot_ct / anch_mean, 0.975))
        ct_spc_lo = float(np.quantile(100.0 * b_dspc_ct / anch_mean, 0.025))
        ct_spc_hi = float(np.quantile(100.0 * b_dspc_ct / anch_mean, 0.975))
        ct_eq_tot_lo = float(np.quantile(100.0 * b_dtot_ct_eq / anch_mean, 0.025))
        ct_eq_tot_hi = float(np.quantile(100.0 * b_dtot_ct_eq / anch_mean, 0.975))
        ct_eq_spc_lo = float(np.quantile(100.0 * b_dspc_ct_eq / anch_mean, 0.025))
        ct_eq_spc_hi = float(np.quantile(100.0 * b_dspc_ct_eq / anch_mean, 0.975))

        return {
            "model": mlab,
            "d1_readers_proj_abs_err": d1_err,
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
            # CellType+unified (weighted primary) comparisons
            "ct_rem_mse_exact": float(ct_rem_tot_12.mean()),
            "ct_uni_mse_exact": float(ct_uni_exact_12.mean()),
            "ct_uni_mse_proj": float(ct_uni_proj_matched.mean()),
            "ct_uni_pct_anchor_proj": 100.0 * float(ct_uni_proj_matched.mean()) / anch_mean,
            "ct_uni_pct_anchor_exact": 100.0 * float(ct_uni_exact_12.mean()) / anch_mean,
            "ct_rem_spc_exact": float(ct_rem_spc_12.mean()),
            "ct_uni_spc_exact": float(ct_uni_spc_exact_12.mean()),
            "delta_total_vs_ct_matched": float(d_tot_ct_12.mean()),
            "delta_total_vs_exact_ct_uni": float(d_tot_vs_exact_ct_12.mean()),
            "delta_total_vs_ct_pp_anchor": 100.0 * float(d_tot_ct_12.mean()) / anch_mean,
            "delta_total_vs_ct_pp_ci95_lo": ct_tot_lo,
            "delta_total_vs_ct_pp_ci95_hi": ct_tot_hi,
            "delta_total_vs_ct_ci95_excludes_0": bool(ct_tot_lo > 0.0 or ct_tot_hi < 0.0),
            "delta_contrast_vs_ct_exact": float(d_spc_ct_12.mean()),
            "delta_contrast_vs_ct_pp_anchor": 100.0 * float(d_spc_ct_12.mean()) / anch_mean,
            "delta_contrast_vs_ct_pp_ci95_lo": ct_spc_lo,
            "delta_contrast_vs_ct_pp_ci95_hi": ct_spc_hi,
            "delta_contrast_vs_ct_ci95_excludes_0": bool(ct_spc_lo > 0.0 or ct_spc_hi < 0.0),
            "pct_nn_gain_explained_by_ct": att_ct["pct_explained"],
            "pct_nn_gain_explained_by_ct_ci95_lo": att_ct["pct_explained_ci95_lo"],
            "pct_nn_gain_explained_by_ct_ci95_hi": att_ct["pct_explained_ci95_hi"],
            "pct_nn_gain_beyond_ct": att_ct["pct_beyond"],
            "pct_nn_gain_beyond_ct_ci95_lo": att_ct["pct_beyond_ci95_lo"],
            "pct_nn_gain_beyond_ct_ci95_hi": att_ct["pct_beyond_ci95_hi"],
            "ct_ratio_ci_status": att_ct["ratio_ci_status"],
            # CellType_eq+unified (equal-donor sensitivity) comparisons
            "ct_eq_rem_mse_exact": float(ct_eq_rem_tot_12.mean()),
            "ct_eq_uni_mse_exact": float(ct_eq_uni_exact_12.mean()),
            "ct_eq_uni_mse_proj": float(ct_eq_uni_proj_matched.mean()),
            "ct_eq_uni_pct_anchor_proj": 100.0 * float(ct_eq_uni_proj_matched.mean()) / anch_mean,
            "ct_eq_uni_pct_anchor_exact": 100.0 * float(ct_eq_uni_exact_12.mean()) / anch_mean,
            "ct_eq_rem_spc_exact": float(ct_eq_rem_spc_12.mean()),
            "ct_eq_uni_spc_exact": float(ct_eq_uni_spc_exact_12.mean()),
            "delta_total_vs_ct_eq_matched": float(d_tot_ct_eq_12.mean()),
            "delta_total_vs_exact_ct_eq_uni": float(d_tot_vs_exact_ct_eq_12.mean()),
            "delta_total_vs_ct_eq_pp_anchor": 100.0 * float(d_tot_ct_eq_12.mean()) / anch_mean,
            "delta_total_vs_ct_eq_pp_ci95_lo": ct_eq_tot_lo,
            "delta_total_vs_ct_eq_pp_ci95_hi": ct_eq_tot_hi,
            "delta_total_vs_ct_eq_ci95_excludes_0": bool(ct_eq_tot_lo > 0.0 or ct_eq_tot_hi < 0.0),
            "delta_contrast_vs_ct_eq_exact": float(d_spc_ct_eq_12.mean()),
            "delta_contrast_vs_ct_eq_pp_anchor": 100.0 * float(d_spc_ct_eq_12.mean()) / anch_mean,
            "delta_contrast_vs_ct_eq_pp_ci95_lo": ct_eq_spc_lo,
            "delta_contrast_vs_ct_eq_pp_ci95_hi": ct_eq_spc_hi,
            "delta_contrast_vs_ct_eq_ci95_excludes_0": bool(ct_eq_spc_lo > 0.0 or ct_eq_spc_hi < 0.0),
            "pct_nn_gain_explained_by_ct_eq": att_ct_eq["pct_explained"],
            "pct_nn_gain_explained_by_ct_eq_ci95_lo": att_ct_eq["pct_explained_ci95_lo"],
            "pct_nn_gain_explained_by_ct_eq_ci95_hi": att_ct_eq["pct_explained_ci95_hi"],
            "pct_nn_gain_beyond_ct_eq": att_ct_eq["pct_beyond"],
            "pct_nn_gain_beyond_ct_eq_ci95_lo": att_ct_eq["pct_beyond_ci95_lo"],
            "pct_nn_gain_beyond_ct_eq_ci95_hi": att_ct_eq["pct_beyond_ci95_hi"],
            "ct_eq_ratio_ci_status": att_ct_eq["ratio_ci_status"],
        }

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
        rd1_r = sub[(sub.seed == 31002) & (sub.arm == "readers")].set_index("donor").loc["Donor1"]
        rr1_r = sub[(sub.seed == 31002) & (sub.arm == "removal")].set_index("donor").loc["Donor1"]
        d1_exact_diff = float(rd1_r["total"] / rd1_r["weight"] - rr1_r["total"] / rr1_r["weight"])
        do1 = donor_off_mse[("Donor1", "old_genewise")] - donor_off_mse[("Donor1", "zero")]
        d1_err = abs(d1_exact_diff - do1)
        assert d1_err <= 1e-4, f"Donor1 projection check failed for {mlab}: {d1_exact_diff} vs {do1}"

        orig_12 = np.mean(orig_tots, axis=0)
        rem_12 = np.mean(rem_tots, axis=0)
        spc_12 = np.mean(rem_spcs, axis=0)
        all_orig_12.append(orig_12)
        all_rem_12.append(rem_12)
        all_spc_12.append(spc_12)
        all_d1_err.append(d1_err)
        s5_rows.append(make_sec5_row(mlab, orig_12, rem_12, spc_12, d1_err))

    s5_rows.append(
        make_sec5_row(
            "5-model mean",
            np.mean(all_orig_12, axis=0),
            np.mean(all_rem_12, axis=0),
            np.mean(all_spc_12, axis=0),
            float(np.mean(all_d1_err)),
        )
    )
    df_s5 = pd.DataFrame(s5_rows)
    df_s5.to_csv(res_dir / "t2_parse_5models_vs_celltype.csv", index=False)

    # ======================================================================
    # DOMAIN (c): HALLMARK BIOLOGICAL RANKINGS + PAIRED DELTAS (len(fdb) FIXED!)
    # ======================================================================
    hm_pairs = [
        ("CellType_baseline", "Pooled_baseline"),
        ("CellType_eq_baseline", "Pooled_baseline"),
        ("CellType+unified", "Pooled+unified"),
        ("CellType_eq+unified", "Pooled+unified"),
        ("CellType_eq+unified", "CellType+unified"),
        ("CellType+unified", "CellType_baseline"),
        ("CellType_eq+unified", "CellType_eq_baseline"),
        ("CellType+unified", "sIB"),
        ("CellType_eq+unified", "sIB"),
        ("CellType_baseline", "sIB"),
        ("CellType_eq_baseline", "sIB"),
        ("Pooled+unified", "sIB"),
        ("replay:unified", "Pooled+unified"),
        ("ir:unified", "Pooled+unified"),
        ("replay:unified", "CellType+unified"),
        ("ir:unified", "CellType+unified"),
        ("replay:unified", "CellType_eq+unified"),
        ("ir:unified", "CellType_eq+unified"),
        ("ir:unified", "replay:unified"),
        ("ir:raw", "Pooled+unified"),
        ("ir:raw", "ir:unified"),
        ("ir:unified", "sIB"),
        ("replay:unified", "sIB"),
        ("replay:unified:Summary-statistics", "Pooled+unified"),
        ("replay:unified:DeepSets", "Pooled+unified"),
        ("ir:unified:Summary-statistics", "Pooled+unified"),
        ("ir:unified:DeepSets", "Pooled+unified"),
        ("replay:unified:Summary-statistics", "CellType+unified"),
        ("replay:unified:DeepSets", "CellType+unified"),
        ("ir:unified:Summary-statistics", "CellType+unified"),
        ("ir:unified:DeepSets", "CellType+unified"),
        ("replay:unified:Summary-statistics", "CellType_eq+unified"),
        ("replay:unified:DeepSets", "CellType_eq+unified"),
        ("ir:unified:Summary-statistics", "CellType_eq+unified"),
        ("ir:unified:DeepSets", "CellType_eq+unified"),
        ("CellType+unified_ct_refit", "Pooled+unified"),
        ("CellType_eq+unified_ct_refit", "Pooled+unified"),
        ("CellType+unified_ct_refit", "CellType+unified"),
        ("CellType_eq+unified_ct_refit", "CellType_eq+unified"),
        ("replay:unified", "CellType+unified_ct_refit"),
        ("ir:unified", "CellType+unified_ct_refit"),
        ("replay:unified", "CellType_eq+unified_ct_refit"),
        ("ir:unified", "CellType_eq+unified_ct_refit"),
    ]

    hm_rows = []
    hm_del_rows = []
    hm_lookup_lvl: dict[tuple[str, str, str, str], dict] = {}
    hm_lookup_del: dict[tuple[str, str, str, str], dict] = {}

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
        for ai, aname in enumerate(hm_arm_names):
            fb = bs_v[ai][np.isfinite(bs_v[ai])]
            rec_h = {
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
            hm_rows.append(rec_h)
            if bl == "all":
                hm_lookup_lvl[(scope_m, fn, bl, aname)] = rec_h
        for a1, a2 in hm_pairs:
            i1, i2 = hm_arm_names.index(a1), hm_arm_names.index(a2)
            db_v = bs_v[i1] - bs_v[i2]
            fdb = db_v[np.isfinite(db_v)]
            lo = float(np.quantile(fdb, 0.025)) if len(fdb) else np.nan
            hi = float(np.quantile(fdb, 0.975)) if len(fdb) else np.nan  # Fixed len(fdb) guard!
            rec_d = {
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
            hm_del_rows.append(rec_d)
            if bl == "all":
                hm_lookup_del[(scope_m, fn, bl, f"{a1} - {a2}")] = rec_d

    df_hm_rk = pd.DataFrame(hm_rows)
    df_hm_dl = pd.DataFrame(hm_del_rows)
    df_hm_rk.to_csv(res_dir / "t2_parse_hallmark_rankings.csv", index=False)
    df_hm_dl.to_csv(res_dir / "t2_parse_hallmark_paired_deltas.csv", index=False)

    # ======================================================================
    # DOMAIN (d): PARSE LEVEL-B MAGNITUDE RECOVERY (Exact B=5,000 Donor CIs)
    # ======================================================================
    def ci_from_boot(arr_b: np.ndarray) -> tuple[float, float]:
        fb = arr_b[np.isfinite(arr_b)]
        if len(fb) < 10:
            return np.nan, np.nan
        return float(np.quantile(fb, 0.025)), float(np.quantile(fb, 0.975))

    MAG_METRICS = (
        "beta_raw_vs_ref",
        "kappa_split_emp",
        "b_split_emp",
        "q_bio_split",
        "mean_mse_contrast",
        "split_gap_pred",
        "split_gap_recovery_pct",
    )
    mag_lvl_rows = []
    mag_del_rows = []
    mag_curves: dict[tuple[str, str, str], tuple[float, np.ndarray]] = {}

    for sc in MAG_SCOPES:
        S_vr_pt = mag_pt_vr[sc]
        S_cs_pt = mag_pt_cs[sc]
        S_gm_pt = mag_pt_gm[sc]
        n_ent = mag_pt_cnt[sc]
        n_ent_g = mag_pt_cnt_g[sc]
        gm_pt = S_gm_pt / max(n_ent_g, 1)

        S_vr_b = mag_b_vr[sc]
        S_cs_b = mag_b_cs[sc]
        S_gm_b = mag_b_gm[sc]
        cnt_b = mag_b_cnt[sc]
        cnt_gb = mag_b_cnt_g[sc]

        with np.errstate(invalid="ignore", divide="ignore"):
            beta_rep_pt = S_cs_pt / max(S_vr_pt, 1e-30)
            beta_rep_b = np.where(S_vr_b > 1e-12, S_cs_b / S_vr_b, np.nan)
            gm_b = np.where(cnt_gb > 0.0, S_gm_b / cnt_gb, np.nan)
        brep_lo, brep_hi = ci_from_boot(beta_rep_b)
        gm_lo, gm_hi = ci_from_boot(gm_b)

        for aname in MAG_ARMS:
            ap = mag_pt_arm[(sc, aname)]
            ab = mag_b_arm[(sc, aname)]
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

            m_pairs_map = {
                "beta_raw_vs_ref": (braw_pt, braw_b),
                "kappa_split_emp": (kap_pt, kap_b),
                "b_split_emp": (bemp_pt, bemp_b),
                "q_bio_split": (qbio_pt, qbio_b),
                "mean_mse_contrast": (mse_pt, mse_b),
                "split_gap_pred": (gp_pt, gp_b),
                "split_gap_recovery_pct": (grec_pt, grec_b),
            }
            for mk, (mpt, mb) in m_pairs_map.items():
                mag_curves[(sc, aname, mk)] = (mpt, mb)

            row_m = {
                "scope": sc,
                "n_entries": int(n_ent),
                "arm": aname,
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
            mag_lvl_rows.append(row_m)

        mag_pairs = [
            ("Pooled+unified", "Pooled_baseline"),
            ("CellType_baseline", "Pooled_baseline"),
            ("CellType_eq_baseline", "Pooled_baseline"),
            ("CellType+unified", "Pooled+unified"),
            ("CellType_eq+unified", "Pooled+unified"),
            ("CellType_eq+unified", "CellType+unified"),
            ("CellType+unified", "CellType_baseline"),
            ("CellType_eq+unified", "CellType_eq_baseline"),
            ("ir:unified", "CellType+unified"),
            ("replay:unified", "CellType+unified"),
            ("ir:unified", "CellType_eq+unified"),
            ("replay:unified", "CellType_eq+unified"),
            ("ir:unified", "Pooled+unified"),
            ("replay:unified", "Pooled+unified"),
            ("ir:unified", "replay:unified"),
            ("ir:unified", "ir:raw"),
            ("replay:unified", "replay:raw"),
            ("ir:unified:Summary-statistics", "CellType+unified"),
            ("ir:unified:DeepSets", "CellType+unified"),
            ("replay:unified:Summary-statistics", "CellType+unified"),
            ("replay:unified:DeepSets", "CellType+unified"),
            ("ir:unified:Summary-statistics", "CellType_eq+unified"),
            ("ir:unified:DeepSets", "CellType_eq+unified"),
            ("replay:unified:Summary-statistics", "CellType_eq+unified"),
            ("replay:unified:DeepSets", "CellType_eq+unified"),
            ("ir:unified:Summary-statistics", "Pooled+unified"),
            ("ir:unified:DeepSets", "Pooled+unified"),
            ("replay:unified:Summary-statistics", "Pooled+unified"),
            ("replay:unified:DeepSets", "Pooled+unified"),
            ("CellType+unified_ct_refit", "Pooled+unified"),
            ("CellType_eq+unified_ct_refit", "Pooled+unified"),
            ("CellType+unified_ct_refit", "CellType+unified"),
            ("CellType_eq+unified_ct_refit", "CellType_eq+unified"),
            ("ir:unified", "CellType+unified_ct_refit"),
            ("replay:unified", "CellType+unified_ct_refit"),
            ("ir:unified", "CellType_eq+unified_ct_refit"),
            ("replay:unified", "CellType_eq+unified_ct_refit"),
        ]
        for a1, a2 in mag_pairs:
            is_nn_vs_ct = (a1.startswith("ir:") or a1.startswith("replay:")) and a2 in (
                "CellType+unified",
                "CellType_eq+unified",
                "CellType+unified_ct_refit",
                "CellType_eq+unified_ct_refit",
            )
            for mk in MAG_METRICS:
                p1, b1 = mag_curves[(sc, a1, mk)]
                p2, b2 = mag_curves[(sc, a2, mk)]
                d_pt = p1 - p2
                d_b = b1 - b2
                lo, hi = ci_from_boot(d_b)
                rec_md: dict = {
                    "scope": sc,
                    "n_entries": int(n_ent),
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
                if is_nn_vs_ct and mk in ("kappa_split_emp", "q_bio_split", "split_gap_recovery_pct", "mean_mse_contrast"):
                    pp_pt, pp_b = mag_curves[(sc, "Pooled+unified", mk)]
                    att = ratio_attribution_with_guard(p2 - pp_pt, b2 - pp_b, p1 - pp_pt, b1 - pp_b)
                    rec_md["pct_nn_gain_explained_by_ct"] = att["pct_explained"]
                    rec_md["pct_nn_gain_explained_by_ct_ci95_lo"] = att["pct_explained_ci95_lo"]
                    rec_md["pct_nn_gain_explained_by_ct_ci95_hi"] = att["pct_explained_ci95_hi"]
                    rec_md["pct_nn_gain_beyond_ct"] = att["pct_beyond"]
                    rec_md["pct_nn_gain_beyond_ct_ci95_lo"] = att["pct_beyond_ci95_lo"]
                    rec_md["pct_nn_gain_beyond_ct_ci95_hi"] = att["pct_beyond_ci95_hi"]
                    rec_md["ratio_ci_status"] = att["ratio_ci_status"]
                mag_del_rows.append(rec_md)

    df_mag = pd.DataFrame(mag_lvl_rows)
    df_mag_del = pd.DataFrame(mag_del_rows)
    df_mag.to_csv(res_dir / "t2_parse_magnitude_recovery.csv", index=False)
    df_mag_del.to_csv(res_dir / "t2_parse_magnitude_paired_deltas.csv", index=False)

    # Save Level-A cohort cytokine magnitude CSV (per group + 3-group mean)
    df_la_g = pd.DataFrame(levelA_rows)
    df_la_mean = df_la_g.groupby(["dataset", "space", "arm"], as_index=False)[
        ["cohort_drug_mean_slope", "cohort_drug_mean_rms_ratio", "cohort_drug_mean_r2", "within_unit_total_rms_ratio"]
    ].mean()
    df_la_mean["fold"] = "3-group_mean"
    df_la = pd.concat([df_la_g, df_la_mean], ignore_index=True)
    df_la.to_csv(res_dir / "t2_parse_levelA_magnitude.csv", index=False)

    # ======================================================================
    # MASTER EXECUTIVE COMPARISON TABLE (all 4 domains side-by-side)
    # ======================================================================
    master_rows: list[dict] = []

    def _del_entry_9m(a1: str, a2: str, m: str) -> tuple[float, float, float]:
        r = df_9m_del[(df_9m_del.contrast == f"{a1} - {a2}") & (df_9m_del.metric == m)].iloc[0]
        return float(r["delta"]), float(r["ci95_lo"]), float(r["ci95_hi"])

    # 1. 9-metrics domain
    for m in PARSE_M_COLS:
        row_e = {
            "domain": "9-metrics",
            "scope": "exact_36npz_12donors",
            "metric": m,
            "Pooled+unified": p_curves[("Pooled+unified", m)][0],
            "CellType+unified": p_curves[("CellType+unified", m)][0],
            "CellType_eq+unified": p_curves[("CellType_eq+unified", m)][0],
            "replay:unified": p_curves[("replay:unified", m)][0],
            "ir:unified": p_curves[("ir:unified", m)][0],
        }
        for col_tag, (c1, c2) in (
            ("d_ct_vs_puni", ("CellType+unified", "Pooled+unified")),
            ("d_ct_eq_vs_puni", ("CellType_eq+unified", "Pooled+unified")),
            ("d_rep_vs_puni", ("replay:unified", "Pooled+unified")),
            ("d_ir_vs_puni", ("ir:unified", "Pooled+unified")),
            ("d_rep_vs_ct", ("replay:unified", "CellType+unified")),
            ("d_rep_vs_ct_eq", ("replay:unified", "CellType_eq+unified")),
            ("d_ir_vs_ct", ("ir:unified", "CellType+unified")),
            ("d_ir_vs_ct_eq", ("ir:unified", "CellType_eq+unified")),
        ):
            dv, lo, hi = _del_entry_9m(c1, c2, m)
            row_e[col_tag] = dv
            row_e[f"{col_tag}_ci95_lo"] = lo
            row_e[f"{col_tag}_ci95_hi"] = hi
        if m in ("mse", "mse_contrast"):
            for pfx, nn_a in (("rep", "replay:unified"), ("ir", "ir:unified")):
                r_att = df_9m_del[(df_9m_del.contrast == f"{nn_a} - CellType+unified") & (df_9m_del.metric == m)].iloc[0]
                r_att_eq = df_9m_del[(df_9m_del.contrast == f"{nn_a} - CellType_eq+unified") & (df_9m_del.metric == m)].iloc[0]
                row_e[f"pct_{pfx}_gain_explained_by_ct"] = float(r_att["pct_nn_gain_explained_by_ct"])
                row_e[f"pct_{pfx}_gain_explained_by_ct_ci95_lo"] = float(r_att["pct_nn_gain_explained_by_ct_ci95_lo"])
                row_e[f"pct_{pfx}_gain_explained_by_ct_ci95_hi"] = float(r_att["pct_nn_gain_explained_by_ct_ci95_hi"])
                row_e[f"pct_{pfx}_gain_explained_by_ct_eq"] = float(r_att_eq["pct_nn_gain_explained_by_ct"])
                row_e[f"pct_{pfx}_gain_explained_by_ct_eq_ci95_lo"] = float(r_att_eq["pct_nn_gain_explained_by_ct_ci95_lo"])
                row_e[f"pct_{pfx}_gain_explained_by_ct_eq_ci95_hi"] = float(r_att_eq["pct_nn_gain_explained_by_ct_ci95_hi"])
        master_rows.append(row_e)

    # 2. 5-model Section 5 domain (one row per architecture + 5-model mean; local-replay models)
    b_ct_vs_puni_pp = 100.0 * b_ct_vs_puni / anch_mean
    b_ct_eq_vs_puni_pp = 100.0 * b_ct_eq_vs_puni / anch_mean
    ct_vs_puni_pp_lo, ct_vs_puni_pp_hi = float(np.quantile(b_ct_vs_puni_pp, 0.025)), float(np.quantile(b_ct_vs_puni_pp, 0.975))
    ct_eq_vs_puni_pp_lo, ct_eq_vs_puni_pp_hi = float(np.quantile(b_ct_eq_vs_puni_pp, 0.025)), float(np.quantile(b_ct_eq_vs_puni_pp, 0.975))
    for r5 in df_s5.itertuples(index=False):
        master_rows.append({
            "domain": "5-model_sec5",
            "scope": str(r5.model),
            "metric": "total_mse_pp_of_anchor_matched",
            "Pooled+unified": float(r5.plain_uni_pct_anchor_proj),
            "CellType+unified": float(r5.ct_uni_pct_anchor_proj),
            "CellType_eq+unified": float(r5.ct_eq_uni_pct_anchor_proj),
            "replay:unified": float(r5.nn_uni_pct_anchor_proj),
            "ir:unified": np.nan,
            "d_ct_vs_puni": float(r5.ct_uni_pct_anchor_proj - r5.plain_uni_pct_anchor_proj),
            "d_ct_vs_puni_ci95_lo": ct_vs_puni_pp_lo,
            "d_ct_vs_puni_ci95_hi": ct_vs_puni_pp_hi,
            "d_ct_eq_vs_puni": float(r5.ct_eq_uni_pct_anchor_proj - r5.plain_uni_pct_anchor_proj),
            "d_ct_eq_vs_puni_ci95_lo": ct_eq_vs_puni_pp_lo,
            "d_ct_eq_vs_puni_ci95_hi": ct_eq_vs_puni_pp_hi,
            "d_rep_vs_puni": float(r5.delta_total_pp_of_anchor),
            "d_rep_vs_puni_ci95_lo": float(r5.delta_total_pp_ci95_lo),
            "d_rep_vs_puni_ci95_hi": float(r5.delta_total_pp_ci95_hi),
            "d_rep_vs_ct": float(r5.delta_total_vs_ct_pp_anchor),
            "d_rep_vs_ct_ci95_lo": float(r5.delta_total_vs_ct_pp_ci95_lo),
            "d_rep_vs_ct_ci95_hi": float(r5.delta_total_vs_ct_pp_ci95_hi),
            "d_rep_vs_ct_eq": float(r5.delta_total_vs_ct_eq_pp_anchor),
            "d_rep_vs_ct_eq_ci95_lo": float(r5.delta_total_vs_ct_eq_pp_ci95_lo),
            "d_rep_vs_ct_eq_ci95_hi": float(r5.delta_total_vs_ct_eq_pp_ci95_hi),
            "pct_rep_gain_explained_by_ct": float(r5.pct_nn_gain_explained_by_ct),
            "pct_rep_gain_explained_by_ct_ci95_lo": float(r5.pct_nn_gain_explained_by_ct_ci95_lo),
            "pct_rep_gain_explained_by_ct_ci95_hi": float(r5.pct_nn_gain_explained_by_ct_ci95_hi),
            "pct_rep_gain_explained_by_ct_eq": float(r5.pct_nn_gain_explained_by_ct_eq),
            "pct_rep_gain_explained_by_ct_eq_ci95_lo": float(r5.pct_nn_gain_explained_by_ct_eq_ci95_lo),
            "pct_rep_gain_explained_by_ct_eq_ci95_hi": float(r5.pct_nn_gain_explained_by_ct_eq_ci95_hi),
        })

    # 3. Hallmark biological rankings domain
    for sc_h in ("pooled_across_celltypes", "within_celltype_4donor"):
        for fn_h in ("all_evaluable", "train_split_ctrl_r>=0.6", "train_cross_ct_r>=0.4"):
            if (sc_h, fn_h, "all", "Pooled+unified") not in hm_lookup_lvl:
                continue
            row_h = {
                "domain": "hallmark_rankings",
                "scope": f"{sc_h}|{fn_h}",
                "metric": "spearman_rho",
                "Pooled+unified": hm_lookup_lvl[(sc_h, fn_h, "all", "Pooled+unified")]["rho"],
                "CellType+unified": hm_lookup_lvl[(sc_h, fn_h, "all", "CellType+unified")]["rho"],
                "CellType_eq+unified": hm_lookup_lvl[(sc_h, fn_h, "all", "CellType_eq+unified")]["rho"],
                "replay:unified": hm_lookup_lvl[(sc_h, fn_h, "all", "replay:unified")]["rho"],
                "ir:unified": hm_lookup_lvl[(sc_h, fn_h, "all", "ir:unified")]["rho"],
            }
            for col_tag, cname in (
                ("d_ct_vs_puni", "CellType+unified - Pooled+unified"),
                ("d_ct_eq_vs_puni", "CellType_eq+unified - Pooled+unified"),
                ("d_rep_vs_puni", "replay:unified - Pooled+unified"),
                ("d_ir_vs_puni", "ir:unified - Pooled+unified"),
                ("d_rep_vs_ct", "replay:unified - CellType+unified"),
                ("d_rep_vs_ct_eq", "replay:unified - CellType_eq+unified"),
                ("d_ir_vs_ct", "ir:unified - CellType+unified"),
                ("d_ir_vs_ct_eq", "ir:unified - CellType_eq+unified"),
            ):
                rd = hm_lookup_del[(sc_h, fn_h, "all", cname)]
                row_h[col_tag] = rd["delta_rho"]
                row_h[f"{col_tag}_ci95_lo"] = rd["ci95_lo"]
                row_h[f"{col_tag}_ci95_hi"] = rd["ci95_hi"]
            master_rows.append(row_h)

    # 4. Level-B magnitude recovery domain
    for sc_m in MAG_SCOPES:
        for mk in ("kappa_split_emp", "q_bio_split", "split_gap_recovery_pct", "mean_mse_contrast"):
            row_mg = {
                "domain": "levelB_magnitude",
                "scope": sc_m,
                "metric": mk,
                "Pooled+unified": mag_curves[(sc_m, "Pooled+unified", mk)][0],
                "CellType+unified": mag_curves[(sc_m, "CellType+unified", mk)][0],
                "CellType_eq+unified": mag_curves[(sc_m, "CellType_eq+unified", mk)][0],
                "replay:unified": mag_curves[(sc_m, "replay:unified", mk)][0],
                "ir:unified": mag_curves[(sc_m, "ir:unified", mk)][0],
            }
            for col_tag, cname in (
                ("d_ct_vs_puni", "CellType+unified - Pooled+unified"),
                ("d_ct_eq_vs_puni", "CellType_eq+unified - Pooled+unified"),
                ("d_rep_vs_puni", "replay:unified - Pooled+unified"),
                ("d_ir_vs_puni", "ir:unified - Pooled+unified"),
                ("d_rep_vs_ct", "replay:unified - CellType+unified"),
                ("d_rep_vs_ct_eq", "replay:unified - CellType_eq+unified"),
                ("d_ir_vs_ct", "ir:unified - CellType+unified"),
                ("d_ir_vs_ct_eq", "ir:unified - CellType_eq+unified"),
            ):
                rm = df_mag_del[(df_mag_del.scope == sc_m) & (df_mag_del.contrast == cname) & (df_mag_del.metric == mk)].iloc[0]
                row_mg[col_tag] = float(rm["delta"])
                row_mg[f"{col_tag}_ci95_lo"] = float(rm["ci95_lo"])
                row_mg[f"{col_tag}_ci95_hi"] = float(rm["ci95_hi"])
            for pfx, nn_a in (("rep", "replay:unified"), ("ir", "ir:unified")):
                r_am = df_mag_del[(df_mag_del.scope == sc_m) & (df_mag_del.contrast == f"{nn_a} - CellType+unified") & (df_mag_del.metric == mk)].iloc[0]
                r_ameq = df_mag_del[(df_mag_del.scope == sc_m) & (df_mag_del.contrast == f"{nn_a} - CellType_eq+unified") & (df_mag_del.metric == mk)].iloc[0]
                row_mg[f"pct_{pfx}_gain_explained_by_ct"] = float(r_am["pct_nn_gain_explained_by_ct"])
                row_mg[f"pct_{pfx}_gain_explained_by_ct_ci95_lo"] = float(r_am["pct_nn_gain_explained_by_ct_ci95_lo"])
                row_mg[f"pct_{pfx}_gain_explained_by_ct_ci95_hi"] = float(r_am["pct_nn_gain_explained_by_ct_ci95_hi"])
                row_mg[f"pct_{pfx}_gain_explained_by_ct_eq"] = float(r_ameq["pct_nn_gain_explained_by_ct"])
                row_mg[f"pct_{pfx}_gain_explained_by_ct_eq_ci95_lo"] = float(r_ameq["pct_nn_gain_explained_by_ct_ci95_lo"])
                row_mg[f"pct_{pfx}_gain_explained_by_ct_eq_ci95_hi"] = float(r_ameq["pct_nn_gain_explained_by_ct_ci95_hi"])
            master_rows.append(row_mg)

    pd.DataFrame(master_rows).to_csv(res_dir / "t2_parse_master_comparison.csv", index=False)

    # ======================================================================
    # RECORD CHECKS & BIT-EXACT PARITY ASSERTIONS AGAINST r03
    # ======================================================================
    checks["r_p_rebuilt_max_abs_diff"] = max_rp_rebuilt_diff
    checks["parse_fallback_counts"] = {**fallback_counts, "total": int(sum(fallback_counts.values()))}
    checks["parse_fallback_units"] = fallback_units_all
    checks["parse_ct_ridge_acc_36"] = tot_ridge_ok
    checks["parse_ct_centroid_acc_36"] = tot_cent_ok
    checks["parse_ct_loo_acc_72"] = tot_loo_ok
    checks["ct_proj_max_resid"] = max_ct_proj_resid
    checks["ct_eq_proj_max_resid"] = max_ct_eq_proj_resid
    checks["ct_inferred_max_diff"] = max_ct_inf_diff
    checks["ct_eq_inferred_max_diff"] = max_ct_eq_inf_diff
    checks["verify_r5_scale_max_diff"] = vr5_scale_diff
    checks["sec5_ct_proj_identity_max_diff"] = sec5_ct_proj_max_diff
    checks["sec5_ct_eq_proj_identity_max_diff"] = sec5_ct_eq_proj_max_diff

    verify_r03_parity(df_9m_lvl, df_9m_del, df_s5, df_hm_rk, df_mag, df_la, checks)

    checks["task2_wall_sec"] = float(time.monotonic() - t0)
    checks["task2_peak_rss_mb"] = rss_mb()
    (res_dir / "t2_checks.json").write_text(json.dumps(checks, indent=2))
    print(
        f"\n=== [Task 2 COMPLETE] wall={checks['task2_wall_sec']:.1f}s, "
        f"peak_rss={checks['task2_peak_rss_mb']:.1f} MB ===",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Task 2: Parse PBMC cell-type-matched non-neural baseline.")
    ap.add_argument("--out", type=Path, required=True, help="Output run directory (writes into <out>/results/).")
    args = ap.parse_args()
    res_dir = args.out / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    checks: dict = {}
    run_task2(res_dir, checks)


if __name__ == "__main__":
    main()
