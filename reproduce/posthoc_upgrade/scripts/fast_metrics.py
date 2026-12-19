"""Fast, bit-exact numba-accelerated helpers for Tahoe/Parse 9-metric scoring.

Always verify parity <= 1e-12 against canonical read_metrics.unit_values on the first fit!
Single-threaded safe (no parallel=True so OMP/NUMBA stay strictly 1 thread).
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy.stats import rankdata


@njit(cache=False)
def _rankdata_avg_rows(a: np.ndarray) -> np.ndarray:
    """Exact equivalent of scipy.stats.rankdata(a, axis=1, method='average') for finite float64 2D arrays."""
    n, p = a.shape
    out = np.empty((n, p), dtype=np.float64)
    for i in range(n):
        row = a[i]
        order = np.argsort(row)
        j = 0
        while j < p:
            v = row[order[j]]
            k = j + 1
            while k < p and row[order[k]] == v:
                k += 1
            avg = 0.5 * (j + 1 + k)
            for t in range(j, k):
                out[i, order[t]] = avg
            j = k
    return out


@njit(cache=False)
def _top50_rows_cached(
    a: np.ndarray, t_idx: np.ndarray, t_sgn: np.ndarray, t_len: np.ndarray
) -> np.ndarray:
    """Exact equivalent of read_metrics.top50(a, b) with precomputed stable top-50 nonzero truth indices."""
    n, p = a.shape
    out = np.full(n, np.nan, dtype=np.float64)
    k = 50 if p >= 50 else p
    # Scratch buffer for 50-element min-heap? Even simpler: argpartition in numba isn't always available,
    # so find threshold via np.partition or maintain top-50 sorted array (O(p) when small, tiny constant!).
    # Wait: p=2000, k=50. Track 50-th largest via insertion into a size-50 buffer (with stable index tiebreak:
    # (-|val|, col) smallest 50, i.e., larger |val| wins, smaller col wins on tie).
    top_val = np.empty(k, dtype=np.float64)
    top_col = np.empty(k, dtype=np.int64)
    for i in range(n):
        tl = t_len[i]
        if tl == 0:
            continue
        row = a[i]
        # Fill first k sorted descending by |val|, ascending by col
        for c in range(k):
            v = abs(row[c])
            pos = c
            while pos > 0 and v > top_val[pos - 1]:
                top_val[pos] = top_val[pos - 1]
                top_col[pos] = top_col[pos - 1]
                pos -= 1
            top_val[pos] = v
            top_col[pos] = c
        thresh = top_val[k - 1]
        for c in range(k, p):
            v = abs(row[c])
            if v > thresh:  # strict > guarantees smaller col wins on exact tie (stable sort!)
                pos = k - 1
                while pos > 0 and v > top_val[pos - 1]:
                    top_val[pos] = top_val[pos - 1]
                    top_col[pos] = top_col[pos - 1]
                    pos -= 1
                top_val[pos] = v
                top_col[pos] = c
                thresh = top_val[k - 1]
        hits = 0
        for m in range(tl):
            tc = t_idx[i, m]
            av = row[tc]
            sgn = 1.0 if av > 0.0 else (-1.0 if av < 0.0 else 0.0)
            if sgn == t_sgn[i, m]:
                for q in range(k):
                    if top_col[q] == tc:
                        hits += 1
                        break
        out[i] = hits / tl
    return out


@njit(cache=False)
def _centered_norm_rows(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (row_centered_copy, l2_norm_per_row)."""
    n, p = mat.shape
    out = np.empty((n, p), dtype=np.float64)
    norms = np.empty(n, dtype=np.float64)
    inv_p = 1.0 / p
    for i in range(n):
        s = 0.0
        for j in range(p):
            s += mat[i, j]
        mu = s * inv_p
        ss = 0.0
        for j in range(p):
            v = mat[i, j] - mu
            out[i, j] = v
            ss += v * v
        norms[i] = np.sqrt(ss)
    return out, norms


@njit(cache=False)
def _fused_core_metrics(
    x: np.ndarray,
    t: np.ndarray,
    C: np.ndarray,
    R: np.ndarray,
    ybar: np.ndarray,
    d: np.ndarray,
    gw: np.ndarray,
    r2_den: np.ndarray,
    xc_mean: np.ndarray,
    ctx_id: np.ndarray,
    bc: np.ndarray,
    bnorm: np.ndarray,
    trc: np.ndarray,
    trnorm: np.ndarray,
    tyc: np.ndarray,
    tynorm: np.ndarray,
    rbc: np.ndarray,
    rbnorm: np.ndarray,
    a_out: np.ndarray,
):
    """Single-pass fused computation of mse, wr2, wr2_c, pearson_delta, spearman_delta,
    systema_pearson_delta, systema_pearson_delta_observed, while filling a_out = x - C."""
    n, p = x.shape
    inv_p = 1.0 / p
    mse = np.empty(n, dtype=np.float64)
    wr2 = np.full(n, np.nan, dtype=np.float64)
    wr2c = np.full(n, np.nan, dtype=np.float64)
    pd_v = np.full(n, np.nan, dtype=np.float64)
    sd_v = np.full(n, np.nan, dtype=np.float64)
    sp_v = np.full(n, np.nan, dtype=np.float64)
    spo_v = np.full(n, np.nan, dtype=np.float64)
    ranks = np.empty(p, dtype=np.float64)
    for i in range(n):
        ci = ctx_id[i]
        sum_sq = 0.0
        sum_wr = 0.0
        sum_wrc = 0.0
        sa = 0.0; sr = 0.0; sy = 0.0
        for j in range(p):
            xv = x[i, j]
            diff = xv - t[i, j]
            sum_sq += diff * diff
            av = xv - C[i, j]
            a_out[i, j] = av
            sa += av
            sr += xv - R[i, j]
            sy += xv - ybar[i, j]
            gv = gw[i, j]
            dv = d[i, j]
            er = dv - (xv - ybar[i, j])
            erc = dv - (xv - xc_mean[ci, j])
            sum_wr += gv * er * er
            sum_wrc += gv * erc * erc
        mse[i] = sum_sq * inv_p
        den = r2_den[i]
        if den > 0.0:
            wr2[i] = 1.0 - sum_wr / den
            wr2c[i] = 1.0 - sum_wrc / den
        ma = sa * inv_p; mr = sr * inv_p; my = sy * inv_p
        va = 0.0; vr = 0.0; vy = 0.0
        ca = 0.0; cr = 0.0; cy = 0.0
        for j in range(p):
            xv = x[i, j]
            da = a_out[i, j] - ma
            va += da * da; ca += da * bc[i, j]
            dr = (xv - R[i, j]) - mr
            vr += dr * dr; cr += dr * trc[i, j]
            dy = (xv - ybar[i, j]) - my
            vy += dy * dy; cy += dy * tyc[i, j]
        if va > 0.0 and bnorm[i] > 0.0:
            pd_v[i] = ca / (np.sqrt(va) * bnorm[i])
        if vr > 0.0 and trnorm[i] > 0.0:
            sp_v[i] = cr / (np.sqrt(vr) * trnorm[i])
        if vy > 0.0 and tynorm[i] > 0.0:
            spo_v[i] = cy / (np.sqrt(vy) * tynorm[i])
        if rbnorm[i] > 0.0:
            row = a_out[i]
            order = np.argsort(row)
            jj = 0
            while jj < p:
                vv = row[order[jj]]
                kk = jj + 1
                while kk < p and row[order[kk]] == vv:
                    kk += 1
                avg = 0.5 * (jj + 1 + kk)
                for tt in range(jj, kk):
                    ranks[order[tt]] = avg
                jj = kk
            mu_r = 0.5 * (p + 1.0)
            vra = 0.0; cra = 0.0
            for j in range(p):
                drk = ranks[j] - mu_r
                vra += drk * drk
                cra += drk * rbc[i, j]
            if vra > 0.0:
                sd_v[i] = cra / (np.sqrt(vra) * rbnorm[i])
    return mse, wr2, wr2c, pd_v, sd_v, sp_v, spo_v


def prepare_truth_cache(truth: np.ndarray, ref: dict, u: dict | None = None) -> dict:
    """Precompute centered truth rows, rankdata, stable top-50, R2 denominators, and PDS targets once per fold."""
    b = truth - ref["C"]
    bc, bnorm = _centered_norm_rows(b)
    rb = rankdata(b, axis=1)
    rbc, rbnorm = _centered_norm_rows(rb)
    del rb
    trc, trnorm = _centered_norm_rows(truth - ref["R"])
    tyc, tynorm = _centered_norm_rows(truth - ref["ybar"])
    d = ref["d"]; gw = ref["gene_weight"]
    dbar = (gw * d).sum(1, keepdims=True)
    r2_den = (gw * (d - dbar) ** 2).sum(1)
    n, p = b.shape
    k = min(50, p)
    t_idx = np.full((n, k), -1, dtype=np.int64)
    t_sgn = np.zeros((n, k), dtype=np.float64)
    t_len = np.zeros(n, dtype=np.int64)
    for i in range(n):
        bb = b[i]
        t = np.argsort(-np.abs(bb), kind="stable")[:k]
        t = t[bb[t] != 0]
        tl = len(t)
        t_len[i] = tl
        if tl:
            t_idx[i, :tl] = t
            t_sgn[i, :tl] = np.sign(bb[t])
    pds_info = None
    ctx_groups = None
    ctx_id = None
    if u is not None:
        contexts, codes, w = u["context"], u["p_code"], u["weight"]
        uniq_c, ctx_id = np.unique(contexts, return_inverse=True)
        ctx_id = ctx_id.astype(np.int64)
        ctx_groups = []
        pds_info = []
        for ci in range(len(uniq_c)):
            mask = np.flatnonzero(ctx_id == ci)
            ctx_groups.append((mask, (w[mask] / w[mask].sum()).astype(np.float64)))
            pc, inv = np.unique(codes[mask], return_inverse=True)
            m_pc = len(pc)
            if m_pc < 2:
                continue
            if m_pc == len(mask):
                ord_m = np.empty(m_pc, dtype=np.int64)
                ord_m[inv] = mask
                target = b[ord_m].astype(np.float64, copy=True)
                norms = np.linalg.norm(target, axis=1)
                pds_info.append((True, ord_m, target, norms))
            else:
                target = np.stack([np.average(b[mask[codes[mask] == p_v]], axis=0, weights=w[mask[codes[mask] == p_v]]) for p_v in pc])
                norms = np.linalg.norm(target, axis=1)
                groups = [mask[codes[mask] == p_v] for p_v in pc]
                ws = [w[g] / np.sum(w[g]) for g in groups]
                pds_info.append((False, groups, ws, target, norms))
    return {
        "b": b if u is None else None,
        "bc": bc, "bnorm": bnorm,
        "rbc": rbc, "rbnorm": rbnorm,
        "trc": trc, "trnorm": trnorm,
        "tyc": tyc, "tynorm": tynorm,
        "r2_den": r2_den,
        "t_idx": t_idx, "t_sgn": t_sgn, "t_len": t_len,
        "pds_info": pds_info,
        "ctx_groups": ctx_groups,
        "ctx_id": ctx_id,
        "a_buf": np.empty((n, p), dtype=np.float64),
        "xc_buf": np.empty((len(ctx_groups), p), dtype=np.float64) if ctx_groups is not None else None,
    }


def _fast_pds_rows(a: np.ndarray, pds_info: list) -> np.ndarray:
    pds = np.full(len(a), np.nan, dtype=np.float64)
    for item in pds_info:
        if item[0]:
            _, ord_m, target, norms = item
            pred = a[ord_m]
            pn = np.linalg.norm(pred, axis=1)
            den = pn[:, None] * norms[None, :]
            sim = np.divide(pred @ target.T, den, out=np.zeros_like(den), where=den > 0)
            diag = np.diag(sim)[:, None]
            rank = np.sum(sim > diag, axis=1) + (np.sum(sim == diag, axis=1) - 1.0) * 0.5
            pds[ord_m] = 1.0 - rank / (len(ord_m) - 1.0)
        else:
            _, groups, ws, target, norms = item
            m_pc = len(groups)
            pred = np.stack([wg @ a[g] for g, wg in zip(groups, ws)], axis=0)
            pn = np.linalg.norm(pred, axis=1)
            den = pn[:, None] * norms[None, :]
            sim = np.divide(pred @ target.T, den, out=np.zeros_like(den), where=den > 0)
            diag = np.diag(sim)[:, None]
            rank = np.sum(sim > diag, axis=1) + (np.sum(sim == diag, axis=1) - 1.0) * 0.5
            vals = 1.0 - rank / (m_pc - 1.0)
            for g, v in zip(groups, vals):
                pds[g] = v
    return pds


def fast_unit_values(pred: np.ndarray, u: dict, ref: dict, cache: dict, rc, A_mod, pds_rows, already_clipped: bool = False) -> dict:
    x = pred if already_clipped else np.maximum(pred, 0.0)
    t, w, ctx = u["truth"], u["weight"], u["context"]
    if cache.get("ctx_groups") is not None:
        xc_mean = cache["xc_buf"]
        for ci, (mask, wn) in enumerate(cache["ctx_groups"]):
            xc_mean[ci] = wn @ x[mask]
        a = cache["a_buf"]
        mse, wr2, wr2c, pd_v, sd_v, sp_v, spo_v = _fused_core_metrics(
            x, t, ref["C"], ref["R"], ref["ybar"], ref["d"], ref["gene_weight"],
            cache["r2_den"], xc_mean, cache["ctx_id"],
            cache["bc"], cache["bnorm"], cache["trc"], cache["trnorm"],
            cache["tyc"], cache["tynorm"], cache["rbc"], cache["rbnorm"], a,
        )
        pds_v = _fast_pds_rows(a, cache["pds_info"])
        return {
            "mse": mse,
            "weighted_r2": wr2,
            "weighted_r2_contrast": wr2c,
            "pearson_delta": pd_v,
            "spearman_delta": sd_v,
            "direction_top50": _top50_rows_cached(a, cache["t_idx"], cache["t_sgn"], cache["t_len"]),
            "cosine_pds": pds_v,
            "systema_pearson_delta": sp_v,
            "systema_pearson_delta_observed": spo_v,
        }
    a = x - ref["C"]
    pds_v = pds_rows(a, cache["b"], ctx, u["p_code"], w)
    return {
        "mse": np.mean((x - t) ** 2, axis=1),
        "weighted_r2": A_mod.r2_units(ref["d"], x - ref["ybar"], ref["gene_weight"]),
        "weighted_r2_contrast": A_mod.r2_units(ref["d"], x - A_mod.context_mean(x, w, ctx), ref["gene_weight"]),
        "pearson_delta": rc(a, cache["bc"]),
        "spearman_delta": rc(_rankdata_avg_rows(a), cache["rbc"]),
        "direction_top50": _top50_rows_cached(a, cache["t_idx"], cache["t_sgn"], cache["t_len"]),
        "cosine_pds": pds_v,
        "systema_pearson_delta": rc(x - ref["R"], cache["trc"]),
        "systema_pearson_delta_observed": rc(x - ref["ybar"], cache["tyc"]),
    }


@njit(cache=False)
def _ranks_1d(a: np.ndarray, n: int) -> np.ndarray:
    order = np.argsort(a[:n])
    out = np.empty(n, dtype=np.float64)
    j = 0
    while j < n:
        v = a[order[j]]
        k = j + 1
        while k < n and a[order[k]] == v:
            k += 1
        avg = 0.5 * (j + 1 + k)
        for t in range(j, k):
            out[order[t]] = avg
        j = k
    return out


@njit(cache=False)
def _spear_1d(a: np.ndarray, b: np.ndarray, n: int) -> float:
    if n < 2:
        return np.nan
    ra = _ranks_1d(a, n)
    rb = _ranks_1d(b, n)
    ma = 0.0; mb = 0.0
    for i in range(n):
        ma += ra[i]; mb += rb[i]
    ma /= n; mb /= n
    va = 0.0; vb = 0.0; cov = 0.0
    for i in range(n):
        da = ra[i] - ma; db = rb[i] - mb
        va += da * da; vb += db * db; cov += da * db
    if va <= 0.0 or vb <= 0.0:
        return np.nan
    return cov / np.sqrt(va * vb)


@njit(cache=False)
def _topk_ind_1d(v: np.ndarray, n: int, k: int, bottom: bool) -> np.ndarray:
    w = np.empty(n, dtype=np.float64)
    for i in range(n):
        w[i] = -v[i] if bottom else v[i]
    order = np.argsort(-w)
    thresh = w[order[k - 1]]
    n_gt = 0; n_eq = 0
    for i in range(n):
        if w[i] > thresh:
            n_gt += 1
        elif w[i] == thresh:
            n_eq += 1
    out = np.zeros(n, dtype=np.float64)
    rem = k - n_gt
    frac = rem / n_eq if (n_eq > 0 and rem > 0) else 0.0
    for i in range(n):
        if w[i] > thresh:
            out[i] = 1.0
        elif w[i] == thresh:
            out[i] = frac
    return out


@njit(cache=False)
def r1_point_metrics_batch(P: np.ndarray, M: np.ndarray, keep: np.ndarray, k: int = 3):
    """Exact numba batch for cross-plate (rho, top-k, bot-k, concordant_frac) matching mechanism_suite."""
    E, L, _ = P.shape
    r_out = np.full(E, np.nan, dtype=np.float64)
    t_out = np.full(E, np.nan, dtype=np.float64)
    b_out = np.full(E, np.nan, dtype=np.float64)
    c_out = np.full(E, np.nan, dtype=np.float64)
    m6 = np.empty(L, dtype=np.float64)
    m14 = np.empty(L, dtype=np.float64)
    ma = np.empty(L, dtype=np.float64)
    p6 = np.empty(L, dtype=np.float64)
    p14 = np.empty(L, dtype=np.float64)
    for e in range(E):
        n = 0
        for l in range(L):
            if keep[e, l]:
                a6 = M[e, l, 0]; a14 = M[e, l, 1]
                m6[n] = a6; m14[n] = a14; ma[n] = 0.5 * (a6 + a14)
                p6[n] = P[e, l, 0]; p14[n] = P[e, l, 1]
                n += 1
        r_out[e] = 0.5 * (_spear_1d(p6, m14, n) + _spear_1d(p14, m6, n))
        if n >= k:
            imt = _topk_ind_1d(ma, n, k, False)
            ip6t = _topk_ind_1d(p6, n, k, False)
            ip14t = _topk_ind_1d(p14, n, k, False)
            imb = _topk_ind_1d(ma, n, k, True)
            ip6b = _topk_ind_1d(p6, n, k, True)
            ip14b = _topk_ind_1d(p14, n, k, True)
            dt = 0.0; db = 0.0
            for i in range(n):
                dt += (ip6t[i] + ip14t[i]) * imt[i]
                db += (ip6b[i] + ip14b[i]) * imb[i]
            t_out[e] = 0.5 * dt / k
            b_out[e] = 0.5 * db / k
        den = 0; c6 = 0; c14 = 0
        for i in range(n):
            for j in range(i + 1, n):
                dm6 = m6[i] - m6[j]; dm14 = m14[i] - m14[j]
                if (dm6 > 0.0 and dm14 > 0.0) or (dm6 < 0.0 and dm14 < 0.0):
                    den += 1
                    dp6 = p6[i] - p6[j]; dp14 = p14[i] - p14[j]
                    if (dm6 > 0.0 and dp6 > 0.0) or (dm6 < 0.0 and dp6 < 0.0):
                        c6 += 1
                    if (dm6 > 0.0 and dp14 > 0.0) or (dm6 < 0.0 and dp14 < 0.0):
                        c14 += 1
        if den > 0:
            c_out[e] = 0.5 * (c6 + c14) / den
    return r_out, t_out, b_out, c_out
