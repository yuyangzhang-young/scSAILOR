"""Unified five-scalar post-hoc shared-offset estimator for scSAILOR.

Replaces a trained model's context-level (perturbation-shared) correction on
held-out biological contexts using only measured untreated control profiles and
measured training-context offsets, with zero held-out test-set leakage and no
manual lineage labels.

The recommended estimator (``fit_unified_offset``) combines three terms:

1. the stratum mean offset (for example, plate or cell-type mean),
2. a globally penalised, gene-wise standardised ridge regression on each gene's
   own stratum-centred untreated expression, and
3. a globally penalised, unstandardised whole-transcriptome dual kernel ridge
   regression on stratum-centred untreated expression.

All five scalar parameters (``lam_gene``, ``lam_global`` and non-negative
box-constrained stacking weights ``(w_const, w_gene, w_global)`` in ``[0, 1]^3``)
are selected strictly on training contexts using leave-one-group-out
cross-validation (with single-level leave-one-group-out penalty-selection
coupling inside the stacking step). Because the combiner is anchored at zero
and disables the whole-transcriptome term by default when fewer than four
distinct training groups are available (``min_groups_for_global=4``), it adapts
automatically to screen size: balancing all three terms when many groups are
available, down-weighting the whole-transcriptome term at intermediate sizes,
and shrinking safely toward zero (pure removal) on small or noisy screens.

Importing this module has no side effects and requires only NumPy and SciPy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal
import warnings

import numpy as np
from scipy.optimize import minimize

__all__ = [
    "LAM_GRID_DEFAULT",
    "UnifiedOffsetFit",
    "compute_context_offsets",
    "fit_predict_all_estimators",
    "fit_unified_offset",
    "gate_positive_pull",
    "infer_stratum_centroid",
    "infer_stratum_ridge",
    "make_refit_offset_hook",
    "predict_unified_offset",
    "replace_shared_offset",
    "shift_targets_input_relative",
]

LAM_GRID_DEFAULT = np.concatenate([np.logspace(-3, 6, 37), [np.inf]])

StratumInference = Literal["none", "ridge", "centroid"]
RefitHook = Callable[[object], tuple[np.ndarray, np.ndarray]]


def _stratum_center_fit(
    matrix: np.ndarray, strata: np.ndarray
) -> tuple[np.ndarray, dict, np.ndarray]:
    gmean = matrix.mean(axis=0)
    means: dict = {}
    centred = matrix.copy()
    for stratum in np.unique(strata):
        mask = strata == stratum
        mu = matrix[mask].mean(axis=0)
        means[stratum] = mu
        centred[mask] -= mu
    return centred, means, gmean


def _stratum_center_apply(
    matrix: np.ndarray, strata: np.ndarray, means: dict, gmean: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    base = np.stack([means.get(stratum, gmean) for stratum in strata], axis=0)
    return matrix - base, base


def _transform_features(
    xc_tr: np.ndarray, xc_te: np.ndarray, mode: str
) -> tuple[np.ndarray, np.ndarray, float]:
    """Scale centred features using training statistics only."""
    if mode == "std":
        sd = xc_tr.std(axis=0)
        sd_safe = np.where(sd > 1e-12, sd, 1.0)
        z_tr = np.where(sd[None, :] > 1e-12, xc_tr / sd_safe[None, :], 0.0)
        z_te = np.where(sd[None, :] > 1e-12, xc_te / sd_safe[None, :], 0.0)
    elif mode == "unstd":
        z_tr = xc_tr
        z_te = xc_te
    elif mode == "cos":
        n_tr = np.linalg.norm(xc_tr, axis=1, keepdims=True)
        n_te = np.linalg.norm(xc_te, axis=1, keepdims=True)
        z_tr = np.where(n_tr > 1e-12, xc_tr / np.maximum(n_tr, 1e-12), 0.0)
        z_te = np.where(n_te > 1e-12, xc_te / np.maximum(n_te, 1e-12), 0.0)
    elif mode == "sqrtstd":
        sd = xc_tr.std(axis=0)
        sc = np.sqrt(np.where(sd > 1e-12, sd, 1.0))
        z_tr = np.where(sd[None, :] > 1e-12, xc_tr / sc[None, :], 0.0)
        z_te = np.where(sd[None, :] > 1e-12, xc_te / sc[None, :], 0.0)
    else:
        raise ValueError(f"Unknown feature mode: {mode!r}")
    diag_mean = float(np.mean(np.sum(z_tr * z_tr, axis=1)))
    scale = diag_mean if diag_mean > 1e-24 else 1.0
    return z_tr, z_te, scale


def _krr_predict_grid(
    z_tr: np.ndarray,
    yc_tr: np.ndarray,
    z_te: np.ndarray,
    base_te: np.ndarray,
    scale: float,
    lams: np.ndarray,
    weights_tr: np.ndarray | None = None,
) -> np.ndarray:
    """Dual-form linear kernel ridge across all penalties (incl. inf -> base_te)."""
    n_lam = len(lams)
    n_te = z_te.shape[0]
    n_genes = yc_tr.shape[1]
    out = np.empty((n_lam, n_te, n_genes), dtype=np.float64)
    if weights_tr is not None:
        sw = np.sqrt(weights_tr / np.mean(weights_tr))[:, None]
        zw = z_tr * sw
        yw = yc_tr * sw
    else:
        zw = z_tr
        yw = yc_tr
    gram = (zw @ zw.T) / scale
    gram = 0.5 * (gram + gram.T)
    evals, evecs = np.linalg.eigh(gram)
    evals = np.maximum(evals, 0.0)
    proj = evecs.T @ yw
    ku = ((z_te @ zw.T) / scale) @ evecs
    for li, lam in enumerate(lams):
        if not np.isfinite(lam):
            out[li] = base_te
        else:
            inv = 1.0 / (evals + lam)
            out[li] = base_te + (ku * inv[None, :]) @ proj
    return out


def _genewise_predict_grid(
    xc_tr: np.ndarray,
    yc_tr: np.ndarray,
    xc_te: np.ndarray,
    base_te: np.ndarray,
    lams: np.ndarray,
) -> np.ndarray:
    """Per-gene standardised 1D ridge across all penalties (incl. inf -> base_te)."""
    sd = xc_tr.std(axis=0)
    ok = sd > 1e-12
    sd_safe = np.where(ok, sd, 1.0)
    z_tr = np.where(ok[None, :], xc_tr / sd_safe[None, :], 0.0)
    z_te = np.where(ok[None, :], xc_te / sd_safe[None, :], 0.0)
    sxx = np.sum(z_tr * z_tr, axis=0)
    sxy = np.sum(z_tr * yc_tr, axis=0)
    n_lam = len(lams)
    n_te, n_genes = xc_te.shape
    out = np.empty((n_lam, n_te, n_genes), dtype=np.float64)
    for li, lam in enumerate(lams):
        if not np.isfinite(lam):
            out[li] = base_te
        else:
            beta = np.where(ok, sxy / (sxx + lam), 0.0)
            out[li] = base_te + z_te * beta[None, :]
    return out


def _solve_nnls(
    deltas_oof: list[np.ndarray],
    resid_oof: np.ndarray,
    sum_le_1: bool = True,
    upper: float = 1.0,
) -> np.ndarray:
    """Minimize ||sum_k w_k deltas_oof[k] - resid_oof||_2^2 s.t. 0 <= w_k <= upper."""
    k = len(deltas_oof)
    if k == 0:
        return np.zeros(0, dtype=np.float64)
    gram = np.zeros((k, k), dtype=np.float64)
    rhs = np.zeros(k, dtype=np.float64)
    for i in range(k):
        rhs[i] = float(np.sum(deltas_oof[i] * resid_oof))
        for j in range(i, k):
            gram[i, j] = gram[j, i] = float(np.sum(deltas_oof[i] * deltas_oof[j]))
    trace = float(np.trace(gram))
    if trace <= 1e-30:
        return np.zeros(k, dtype=np.float64)
    gn = gram / trace
    bn = rhs / trace

    def fun(w: np.ndarray) -> float:
        return 0.5 * float(w @ gn @ w) - float(bn @ w)

    def jac(w: np.ndarray) -> np.ndarray:
        return gn @ w - bn

    bounds = [(0.0, upper)] * k
    cons = (
        [{"type": "ineq", "fun": lambda w: 1.0 - np.sum(w), "jac": lambda w: -np.ones(k)}]
        if sum_le_1
        else []
    )
    res = minimize(
        fun,
        np.zeros(k),
        jac=jac,
        method="SLSQP",
        bounds=bounds,
        constraints=cons,
        options={"ftol": 1e-15, "maxiter": 300},
    )
    w = np.clip(res.x, 0.0, upper)
    if sum_le_1 and w.sum() > 1.0:
        w = w / w.sum()
    return w


def _solve_2var_pergene(
    d1: np.ndarray, d2: np.ndarray, resid: np.ndarray, sum_le_1: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form per-gene constrained 2-variable non-negative least squares."""
    g11 = np.sum(d1 * d1, axis=0)
    g22 = np.sum(d2 * d2, axis=0)
    g12 = np.sum(d1 * d2, axis=0)
    b1 = np.sum(d1 * resid, axis=0)
    b2 = np.sum(d2 * resid, axis=0)
    n_genes = resid.shape[1]
    best_obj = np.zeros(n_genes, dtype=np.float64)
    best_w1 = np.zeros(n_genes, dtype=np.float64)
    best_w2 = np.zeros(n_genes, dtype=np.float64)

    def try_cand(w1: np.ndarray, w2: np.ndarray) -> None:
        nonlocal best_obj, best_w1, best_w2
        w1c = np.clip(w1, 0.0, 1.0)
        w2c = np.clip(w2, 0.0, 1.0)
        if sum_le_1:
            total = np.maximum(w1c + w2c, 1.0)
            ok = (w1c + w2c) <= 1.0 + 1e-12
            w1c = np.where(ok, w1c, w1c / total)
            w2c = np.where(ok, w2c, w2c / total)
        obj = (
            0.5 * (w1c * w1c * g11 + 2.0 * w1c * w2c * g12 + w2c * w2c * g22)
            - (w1c * b1 + w2c * b2)
        )
        imp = np.isfinite(obj) & (obj < best_obj)
        best_obj = np.where(imp, obj, best_obj)
        best_w1 = np.where(imp, w1c, best_w1)
        best_w2 = np.where(imp, w2c, best_w2)

    det = g11 * g22 - g12 * g12
    safe = np.where(np.abs(det) > 1e-30, det, 1.0)
    try_cand(
        np.where(np.abs(det) > 1e-30, (g22 * b1 - g12 * b2) / safe, 0.0),
        np.where(np.abs(det) > 1e-30, (-g12 * b1 + g11 * b2) / safe, 0.0),
    )
    try_cand(np.where(g11 > 1e-30, b1 / np.maximum(g11, 1e-30), 0.0), np.zeros(n_genes))
    try_cand(np.zeros(n_genes), np.where(g22 > 1e-30, b2 / np.maximum(g22, 1e-30), 0.0))
    if sum_le_1:
        dd = g11 + g22 - 2.0 * g12
        w1_e = np.clip(
            np.where(dd > 1e-30, ((b1 - b2) - (g12 - g22)) / np.maximum(dd, 1e-30), 0.0),
            0.0,
            1.0,
        )
        try_cand(w1_e, 1.0 - w1_e)
    else:
        try_cand(np.where(g11 > 1e-30, (b1 - g12) / np.maximum(g11, 1e-30), 0.0), np.ones(n_genes))
        try_cand(np.ones(n_genes), np.where(g22 > 1e-30, (b2 - g12) / np.maximum(g22, 1e-30), 0.0))
        try_cand(np.ones(n_genes), np.ones(n_genes))
    try_cand(np.ones(n_genes), np.zeros(n_genes))
    try_cand(np.zeros(n_genes), np.ones(n_genes))
    return best_w1, best_w2


def _group_sse(
    pred_oof: np.ndarray, y_ref: np.ndarray, groups: np.ndarray, uniq_g: np.ndarray
) -> np.ndarray:
    sq = np.sum((pred_oof - y_ref) ** 2, axis=1)
    return np.array([sq[groups == g].sum() for g in uniq_g], dtype=np.float64)


def _select_gated(
    candidates: dict[str, np.ndarray],
    preds_te: dict[str, np.ndarray],
    y_ref: np.ndarray,
    groups: np.ndarray,
    uniq_g: np.ndarray,
    se_mult: float = 0.0,
    order: tuple[str, ...] = ("zero", "const"),
) -> tuple[np.ndarray, str, dict]:
    """Select among candidates via paired-across-groups inner cross-validation SSE."""
    losses = {k: _group_sse(v, y_ref, groups, uniq_g) for k, v in candidates.items()}
    totals = {k: float(v.sum()) for k, v in losses.items()}
    if se_mult <= 0.0:
        winner = min(totals, key=lambda k: totals[k])
        return preds_te[winner].copy(), winner, {"totals": totals}

    n_g = len(uniq_g)
    winner = order[0]
    for nxt in order[1:]:
        if nxt not in losses:
            continue
        diff = losses[winner] - losses[nxt]
        mean_d = float(diff.mean())
        se_d = float(diff.std(ddof=1) / np.sqrt(n_g)) if n_g > 1 else np.inf
        if se_d > 0.0 and mean_d > se_mult * se_d:
            winner = nxt
    rest = [k for k in candidates if k not in order]
    if rest:
        best_r = min(rest, key=lambda k: totals[k])
        diff = losses[winner] - losses[best_r]
        mean_d = float(diff.mean())
        se_d = float(diff.std(ddof=1) / np.sqrt(n_g)) if n_g > 1 else np.inf
        if se_d > 0.0 and mean_d > se_mult * se_d:
            winner = best_r
    return preds_te[winner].copy(), winner, {"totals": totals}


def _nested_shrink_oof(
    parts_oof: list[np.ndarray],
    y_ref: np.ndarray,
    groups: np.ndarray,
    uniq_g: np.ndarray,
    sum_le_1: bool = False,
) -> np.ndarray:
    """Leave-one-group-out out-of-fold predictions of the NNLS combiner itself."""
    k = len(parts_oof)
    n_g = len(uniq_g)
    gg = np.zeros((n_g, k, k), dtype=np.float64)
    bg = np.zeros((n_g, k), dtype=np.float64)
    masks = [groups == g for g in uniq_g]
    for gi, mask in enumerate(masks):
        yr = y_ref[mask]
        for i in range(k):
            pi = parts_oof[i][mask]
            bg[gi, i] = float(np.sum(pi * yr))
            for j in range(i, k):
                gg[gi, i, j] = gg[gi, j, i] = float(np.sum(pi * parts_oof[j][mask]))
    g_tot = gg.sum(axis=0)
    b_tot = bg.sum(axis=0)
    bounds = [(0.0, 1.0)] * k
    cons = (
        [{"type": "ineq", "fun": lambda w: 1.0 - np.sum(w), "jac": lambda w: -np.ones(k)}]
        if sum_le_1
        else []
    )
    out = np.empty_like(y_ref)
    for gi, mask in enumerate(masks):
        gram = g_tot - gg[gi]
        rhs = b_tot - bg[gi]
        trace = float(np.trace(gram))
        if trace <= 1e-30:
            wg = np.zeros(k, dtype=np.float64)
        else:
            gn = gram / trace
            bn = rhs / trace
            res = minimize(
                lambda w, gn=gn, bn=bn: 0.5 * float(w @ gn @ w) - float(bn @ w),
                np.zeros(k),
                jac=lambda w, gn=gn, bn=bn: gn @ w - bn,
                method="SLSQP",
                bounds=bounds,
                constraints=cons,
                options={"ftol": 1e-15, "maxiter": 300},
            )
            wg = np.clip(res.x, 0.0, 1.0)
            if sum_le_1 and wg.sum() > 1.0:
                wg = wg / wg.sum()
        pred = np.zeros_like(y_ref[mask])
        for wi, pt in zip(wg, parts_oof):
            if wi > 0.0:
                pred += wi * pt[mask]
        out[mask] = pred
    return out


def infer_stratum_centroid(
    x_tr: np.ndarray, strata_tr: np.ndarray, x_te: np.ndarray
) -> np.ndarray:
    """Infer stratum labels for held-out contexts via nearest standardised centroid."""
    x_tr = np.asarray(x_tr, dtype=np.float64)
    x_te = np.asarray(x_te, dtype=np.float64)
    strata_tr = np.asarray(strata_tr)
    uniq = np.unique(strata_tr)
    if len(uniq) == 0:
        raise ValueError("strata_tr must be non-empty")
    mu_g = x_tr.mean(axis=0)
    sd_g = x_tr.std(axis=0)
    sd_g = np.where(sd_g > 1e-12, sd_g, 1.0)
    z_tr = (x_tr - mu_g) / sd_g
    z_te = (x_te - mu_g) / sd_g
    centroids = np.stack([z_tr[strata_tr == s].mean(axis=0) for s in uniq], axis=0)
    dists = np.sum((z_te[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    return uniq[np.argmin(dists, axis=1)]


def infer_stratum_ridge(
    x_tr: np.ndarray,
    strata_tr: np.ndarray,
    x_te: np.ndarray,
    penalty: float = 1.0,
) -> np.ndarray:
    """Infer stratum labels from untreated profiles via dual linear ridge regression.

    Fitted strictly on training contexts ``(x_tr, strata_tr)`` with an
    intercept-centred response (mean-centred binary indicator for two strata,
    mean-centred one-hot indicators for three or more strata), so both balanced
    and unbalanced strata are handled cleanly. For balanced binary strata this
    is mathematically identical to ``{-0.5, +0.5}`` indicators with a zero
    threshold.
    """
    if penalty < 0.0 or not np.isfinite(penalty):
        raise ValueError(f"penalty must be finite and non-negative, got {penalty!r}")
    x_tr = np.asarray(x_tr, dtype=np.float64)
    x_te = np.asarray(x_te, dtype=np.float64)
    strata_tr = np.asarray(strata_tr)
    uniq = np.unique(strata_tr)
    if len(uniq) == 0:
        raise ValueError("strata_tr must be non-empty")
    if len(uniq) == 1:
        return np.full(x_te.shape[0], uniq[0], dtype=uniq.dtype)

    mu_x = x_tr.mean(axis=0)
    xc_tr = x_tr - mu_x
    xc_te = x_te - mu_x
    gram = xc_tr @ xc_tr.T
    evals, evecs = np.linalg.eigh(0.5 * (gram + gram.T))
    inv = 1.0 / np.maximum(np.maximum(evals, 0.0) + penalty, 1e-30)
    ku = (xc_te @ xc_tr.T) @ evecs

    if len(uniq) == 2:
        y = (strata_tr == uniq[1]).astype(np.float64)
        y_mean = float(y.mean())
        y_hat = y_mean + ku @ ((evecs.T @ (y - y_mean)) * inv)
        return np.where(y_hat >= 0.5, uniq[1], uniq[0])

    one_hot = (strata_tr[:, None] == uniq[None, :]).astype(np.float64)
    y_mean = one_hot.mean(axis=0, keepdims=True)
    yc = one_hot - y_mean
    scores = y_mean + ku @ ((evecs.T @ yc) * inv[:, None])
    return uniq[np.argmax(scores, axis=1)]


def compute_context_offsets(
    targets: np.ndarray,
    context_ids: np.ndarray,
    perturbation_codes: np.ndarray,
    control_pools: dict[int, np.ndarray] | np.ndarray,
    context_order: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute weighted per-context shared offsets after removing perturbation means.

    Parameters
    ----------
    targets:
        Measured treated expression array of shape ``(n_units, n_genes)``.
    context_ids:
        Integer context identifier for each unit, shape ``(n_units,)``.
    perturbation_codes:
        Non-negative integer perturbation code for each unit, shape ``(n_units,)``.
    control_pools:
        Mapping ``context_id -> pool_mean`` of shape ``(n_genes,)`` (or an array
        indexable by ``context_ids``).
    context_order:
        Ordered array of ``n_contexts`` context identifiers specifying the row
        order of the returned offset matrix.
    weights:
        Optional non-negative unit weights of shape ``(n_units,)`` (defaults to 1).

    Returns
    -------
    offsets:
        Array of shape ``(n_contexts, n_genes)``.
    perturbation_means:
        Array of shape ``(n_perturbations, n_genes)``.
    """
    targets = np.asarray(targets, dtype=np.float64)
    context_ids = np.asarray(context_ids, dtype=np.int64)
    perturbation_codes = np.asarray(perturbation_codes, dtype=np.int64)
    context_order = np.asarray(context_order, dtype=np.int64)
    if weights is None:
        wt = np.ones(targets.shape[0], dtype=np.float64)
    else:
        wt = np.asarray(weights, dtype=np.float64)

    pools = np.stack([np.asarray(control_pools[int(c)], dtype=np.float64) for c in context_ids])
    change = targets - pools
    n_perts = int(perturbation_codes.max()) + 1
    w_tot = np.bincount(perturbation_codes, weights=wt, minlength=n_perts)
    wc_tot = np.zeros((n_perts, targets.shape[1]), dtype=np.float64)
    np.add.at(wc_tot, perturbation_codes, change * wt[:, None])
    pert_means = np.zeros_like(wc_tot)
    ok = w_tot > 0.0
    pert_means[ok] = wc_tot[ok] / w_tot[ok, None]

    offsets = np.empty((len(context_order), targets.shape[1]), dtype=np.float64)
    for pos, cid in enumerate(context_order):
        rows = np.flatnonzero(context_ids == int(cid))
        pc = perturbation_codes[rows]
        offsets[pos] = np.average(change[rows] - pert_means[pc], axis=0, weights=wt[rows])
    return offsets, pert_means


def make_refit_offset_hook(
    targets: np.ndarray,
    context_ids: np.ndarray,
    perturbation_codes: np.ndarray,
    control_pools: dict[int, np.ndarray] | np.ndarray,
    context_order: np.ndarray,
    group_of_context: np.ndarray,
    weights: np.ndarray | None = None,
) -> RefitHook:
    """Build a callback that refits perturbation means inside every inner CV fold.

    Holding out a training group ``g`` excludes all of ``g``'s units when
    estimating perturbation means ``r_p``, avoiding leakage from ``g`` into its
    own validation offset ``Y_va`` or the in-fold training offsets ``Y_in``.
    Only perturbations with positive in-fold weight are averaged for ``Y_va``.
    """
    targets = np.asarray(targets, dtype=np.float64)
    context_ids = np.asarray(context_ids, dtype=np.int64)
    perturbation_codes = np.asarray(perturbation_codes, dtype=np.int64)
    context_order = np.asarray(context_order, dtype=np.int64)
    group_of_context = np.asarray(group_of_context)
    if weights is None:
        wt = np.ones(targets.shape[0], dtype=np.float64)
    else:
        wt = np.asarray(weights, dtype=np.float64)

    pools = np.stack([np.asarray(control_pools[int(c)], dtype=np.float64) for c in context_ids])
    change = targets - pools
    n_perts = int(perturbation_codes.max()) + 1
    ctx_to_pos = {int(c): i for i, c in enumerate(context_order)}
    row_group = np.array([group_of_context[ctx_to_pos[int(c)]] for c in context_ids])

    w_tot = np.bincount(perturbation_codes, weights=wt, minlength=n_perts)
    wc_tot = np.zeros((n_perts, targets.shape[1]), dtype=np.float64)
    np.add.at(wc_tot, perturbation_codes, change * wt[:, None])
    ctx_rows = {int(c): np.flatnonzero(context_ids == int(c)) for c in context_order}

    w_grp: dict = {}
    wc_grp: dict = {}
    for grp in np.unique(group_of_context):
        mask = row_group == grp
        w_grp[grp] = np.bincount(perturbation_codes[mask], weights=wt[mask], minlength=n_perts)
        arr = np.zeros((n_perts, targets.shape[1]), dtype=np.float64)
        np.add.at(arr, perturbation_codes[mask], change[mask] * wt[mask, None])
        wc_grp[grp] = arr

    def refit(held_group: object) -> tuple[np.ndarray, np.ndarray]:
        wd = w_tot - w_grp[held_group]
        ok = wd > 0.0
        r = np.zeros_like(wc_tot)
        r[ok] = (wc_tot[ok] - wc_grp[held_group][ok]) / wd[ok, None]
        y_in: list[np.ndarray] = []
        y_va: list[np.ndarray] = []
        for pos, cid in enumerate(context_order):
            rows = ctx_rows[int(cid)]
            pc = perturbation_codes[rows]
            keep = ok[pc]
            if not np.any(keep):
                raise ValueError(
                    f"Context {int(cid)} has no perturbations represented outside group {held_group!r}"
                )
            val = np.average(change[rows[keep]] - r[pc[keep]], axis=0, weights=wt[rows[keep]])
            if group_of_context[pos] == held_group:
                y_va.append(val)
            else:
                y_in.append(val)
        return np.stack(y_in, axis=0), np.stack(y_va, axis=0)

    return refit


def replace_shared_offset(
    predictions: np.ndarray,
    anchors: np.ndarray,
    context_codes: np.ndarray,
    replacement_offsets: np.ndarray,
    weights: np.ndarray | None = None,
    clip_min: float | None = None,
) -> np.ndarray:
    """Replace each context's perturbation-shared correction with ``replacement_offsets``.

    Computes ``P - H_{c(u)} + O_hat_{c(u)}`` where ``H_c`` is the weighted mean
    of ``predictions - anchors`` over all units belonging to context ``c``.
    Within-context differences between perturbations are preserved exactly prior
    to optional lower-bound clipping.
    """
    pred = np.asarray(predictions, dtype=np.float64)
    anch = np.asarray(anchors, dtype=np.float64)
    codes = np.asarray(context_codes, dtype=np.int64)
    repl = np.asarray(replacement_offsets, dtype=np.float64)
    if pred.shape != anch.shape or pred.ndim != 2:
        raise ValueError(f"predictions and anchors must share 2D shape; got {pred.shape} vs {anch.shape}")
    if codes.shape != (pred.shape[0],):
        raise ValueError(f"context_codes must have shape ({pred.shape[0]},), got {codes.shape}")
    if repl.ndim != 2 or repl.shape[1] != pred.shape[1]:
        raise ValueError(f"replacement_offsets must have shape (n_ctx, {pred.shape[1]}), got {repl.shape}")
    if weights is None:
        wt = np.ones(pred.shape[0], dtype=np.float64)
    else:
        wt = np.asarray(weights, dtype=np.float64)

    n_ctx = repl.shape[0]
    corr = pred - anch
    shared = np.zeros_like(repl)
    w_sum = np.bincount(codes, weights=wt, minlength=n_ctx)
    wc_sum = np.zeros_like(repl)
    np.add.at(wc_sum, codes, corr * wt[:, None])
    seen = w_sum > 0.0
    shared[seen] = wc_sum[seen] / w_sum[seen, None]

    out = pred - shared[codes] + repl[codes]
    if clip_min is not None:
        out = np.maximum(out, float(clip_min))
    return out


def shift_targets_input_relative(
    targets: np.ndarray,
    sampled_control_mean: np.ndarray,
    pool_control_mean: np.ndarray,
    preserve_dtype: bool = True,
) -> np.ndarray:
    """Apply the zero-hyperparameter input-relative training-target shift.

    Computes ``targets - (pool_control_mean - sampled_control_mean)`` in double
    precision so the training target shares the sampled control mean seen by the
    model, matching ``reproduce.memorization.retraining.input_relative``.
    """
    src_dtype = np.asarray(targets).dtype
    shifted = np.asarray(targets, dtype=np.float64) - (
        np.asarray(pool_control_mean, dtype=np.float64)
        - np.asarray(sampled_control_mean, dtype=np.float64)
    )
    if preserve_dtype and np.issubdtype(src_dtype, np.floating):
        return shifted.astype(src_dtype, copy=False)
    return shifted


def gate_positive_pull(
    pull_slope: np.ndarray | float,
    original: np.ndarray | float,
    without_pull: np.ndarray | float,
) -> np.ndarray:
    """Return ``without_pull`` where ``pull_slope > 0`` and ``original`` otherwise."""
    return np.where(np.asarray(pull_slope, dtype=np.float64) > 0.0, without_pull, original)


@dataclass(frozen=True)
class UnifiedOffsetFit:
    """Fitted unified five-scalar shared-offset estimator."""

    lam_gene: float
    lam_global: float
    weights: tuple[float, float, float]
    feature_mode: str
    stratum_ridge_penalty: float
    x_tr: np.ndarray
    strata_tr: np.ndarray
    yc_tr: np.ndarray
    x_means: dict
    x_global_mean: np.ndarray
    y_means: dict
    y_global_mean: np.ndarray
    weights_tr: np.ndarray | None
    oof_predictions: np.ndarray
    oof_target: np.ndarray
    oof_mse: float
    n_train_ctx: int
    n_groups: int
    n_genes: int

    def predict(
        self,
        x_te: np.ndarray,
        strata_te: np.ndarray | None = None,
        infer_stratum: StratumInference = "none",
    ) -> np.ndarray:
        """Predict shared offsets of shape ``(n_test_ctx, n_genes)``."""
        return predict_unified_offset(self, x_te, strata_te=strata_te, infer_stratum=infer_stratum)


def fit_unified_offset(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    groups_tr: np.ndarray,
    strata_tr: np.ndarray | None = None,
    *,
    lams: np.ndarray = LAM_GRID_DEFAULT,
    lams_global: np.ndarray | None = None,
    refit_hook: RefitHook | None = None,
    weights_tr: np.ndarray | None = None,
    feature_mode: str = "unstd",
    stratum_ridge_penalty: float = 1.0,
    min_groups_for_global: int = 4,
    warn_on_boundary: bool = True,
) -> UnifiedOffsetFit:
    """Fit the unified five-scalar zero-shrunk shared-offset estimator.

    Parameters
    ----------
    x_tr:
        Training untreated control mean expression, shape ``(n_ctx, n_genes)``.
    y_tr:
        Measured training shared offsets, shape ``(n_ctx, n_genes)``.
    groups_tr:
        Group labels defining independent biological units for inner
        leave-one-group-out cross-validation (e.g. cell lines or donors),
        shape ``(n_ctx,)``. At least two distinct groups are required.
    strata_tr:
        Optional stratum labels for centring (e.g. plate or cell type), shape
        ``(n_ctx,)``. Defaults to a single shared stratum.
    lams:
        Candidate penalty grid for the gene-wise term (and for the
        whole-transcriptome term when ``lams_global`` is ``None``), including
        ``np.inf`` for full shrinkage to the stratum constant.
    lams_global:
        Optional separate penalty grid for the whole-transcriptome term (for
        example, raising the lower bound to ``0.1`` or ``1.0`` to suppress
        small-sample interpolation spikes while leaving ``lams`` unchanged).
    refit_hook:
        Optional callback ``refit_hook(held_group) -> (y_in, y_va)`` that refits
        perturbation means strictly on the remaining ``n_groups - 1`` groups
        inside every inner fold (see ``make_refit_offset_hook``).
    weights_tr:
        Optional positive context weights used inside the dual kernel ridge term.
    feature_mode:
        Feature scaling for the whole-transcriptome term: ``"unstd"`` (default),
        ``"std"``, ``"cos"`` or ``"sqrtstd"``.
    stratum_ridge_penalty:
        Default ridge penalty used if ``predict(..., infer_stratum="ridge")`` is
        called without explicit held-out stratum labels.
    min_groups_for_global:
        Minimum number of **total** distinct training groups required to enable
        the whole-transcriptome dual-ridge term (integer ``>= 2``, default
        ``4``). When ``n_groups < min_groups_for_global``, the
        whole-transcriptome term is disabled (``lam_global = np.inf``,
        ``w_global = 0.0``) and only the stratum constant and globally penalised
        gene-wise term are stacked, guarding against single-level
        cross-validation coupling and near-unregularised interpolation spikes on
        2--3-group screens. In balanced crossed designs (every group present in
        every stratum), total groups equal per-stratum groups; in non-crossed
        designs, individual strata may still contain fewer groups and trigger a
        ``RuntimeWarning`` when ``warn_on_boundary=True``. Pass
        ``min_groups_for_global=2`` to disable the guard and reproduce the
        unguarded paper benchmark (``U3_shrink0_u1gl_unstd``) at ``n <= 3``.
    warn_on_boundary:
        If ``True`` (default), emit a ``RuntimeWarning`` when (a) the selected
        whole-transcriptome penalty ``lam_global`` hits the smallest finite
        value of its grid while carrying positive weight, or (b) the
        whole-transcriptome term is enabled in a non-crossed design where at
        least one stratum contains fewer than ``min_groups_for_global`` distinct
        groups.

    Notes
    -----
    Out-of-fold predictions entering the three-weight NNLS combiner are formed
    by single-level leave-one-group-out selection coupling: for each held-out
    group ``g``, the penalty is chosen by subtracting ``g``'s squared error from
    the full-training leave-one-group-out SSE curve, rather than refitting a
    second nested cross-validation loop. This keeps fitting fast and matches
    ``fit_predict_all_estimators``, while ``min_groups_for_global=4`` guards
    against selection coupling when only 2--3 groups are available.
    """
    x_arr = np.asarray(x_tr, dtype=np.float64)
    y_arr = np.asarray(y_tr, dtype=np.float64)
    grp_arr = np.asarray(groups_tr)
    if x_arr.ndim != 2 or y_arr.shape != x_arr.shape:
        raise ValueError(f"x_tr and y_tr must be 2D arrays of equal shape; got {x_arr.shape} vs {y_arr.shape}")
    n_ctx, n_genes = y_arr.shape
    if grp_arr.shape != (n_ctx,):
        raise ValueError(f"groups_tr must have shape ({n_ctx},), got {grp_arr.shape}")
    if strata_tr is None:
        st_arr = np.zeros(n_ctx, dtype=np.int64)
    else:
        st_arr = np.asarray(strata_tr)
        if st_arr.shape != (n_ctx,):
            raise ValueError(f"strata_tr must have shape ({n_ctx},), got {st_arr.shape}")
    wt_arr = None if weights_tr is None else np.asarray(weights_tr, dtype=np.float64)
    if wt_arr is not None:
        if wt_arr.shape != (n_ctx,):
            raise ValueError(f"weights_tr must have shape ({n_ctx},), got {wt_arr.shape}")
        if not np.all(np.isfinite(wt_arr)) or np.any(wt_arr < 0.0) or float(np.sum(wt_arr)) <= 0.0:
            raise ValueError("weights_tr must be finite, non-negative and have positive sum")

    lam_arr = np.asarray(lams, dtype=np.float64)
    if lam_arr.ndim != 1 or len(lam_arr) == 0:
        raise ValueError("lams must be a non-empty 1D array")
    if np.any(np.isnan(lam_arr)) or np.any(lam_arr < 0.0):
        raise ValueError("lams must contain only non-negative values or +inf")
    lam_gl_arr = lam_arr if lams_global is None else np.asarray(lams_global, dtype=np.float64)
    if lam_gl_arr.ndim != 1 or len(lam_gl_arr) == 0:
        raise ValueError("lams_global must be a non-empty 1D array")
    if np.any(np.isnan(lam_gl_arr)) or np.any(lam_gl_arr < 0.0):
        raise ValueError("lams_global must contain only non-negative values or +inf")

    if (
        isinstance(min_groups_for_global, bool)
        or not isinstance(min_groups_for_global, (int, np.integer))
        or int(min_groups_for_global) < 2
    ):
        raise ValueError(
            f"min_groups_for_global must be an integer >= 2, got {min_groups_for_global!r}"
        )
    min_groups_req = int(min_groups_for_global)

    uniq_g = np.unique(grp_arr)
    if len(uniq_g) < 2:
        raise ValueError("At least 2 distinct training groups are required for leave-one-group-out CV")

    _, x_means, x_gmean = _stratum_center_fit(x_arr, st_arr)
    yc_full, y_means, y_gmean = _stratum_center_fit(y_arr, st_arr)

    fold_cache = []
    y_ref = np.empty_like(y_arr)
    oof_const = np.empty((n_ctx, n_genes), dtype=np.float64)
    for g in uniq_g:
        out = grp_arr == g
        inn = ~out
        if refit_hook is not None:
            y_in, y_va = refit_hook(g)
            y_in = np.asarray(y_in, dtype=np.float64)
            y_va = np.asarray(y_va, dtype=np.float64)
        else:
            y_in, y_va = y_arr[inn], y_arr[out]
        y_ref[out] = y_va
        xc_in, mu_x, gx = _stratum_center_fit(x_arr[inn], st_arr[inn])
        xc_va, _ = _stratum_center_apply(x_arr[out], st_arr[out], mu_x, gx)
        yc_in, mu_y, gy = _stratum_center_fit(y_in, st_arr[inn])
        base_va = np.stack([mu_y.get(s, gy) for s in st_arr[out]], axis=0)
        oof_const[out] = base_va
        fold_cache.append((inn, out, xc_in, xc_va, yc_in, base_va))

    n_lam = len(lam_arr)

    # Term 1: globally penalised gene-wise standardised ridge
    oof_u1_grid = np.empty((n_lam, n_ctx, n_genes), dtype=np.float64)
    for inn, out, xc_in, xc_va, yc_in, base_va in fold_cache:
        oof_u1_grid[:, out, :] = _genewise_predict_grid(xc_in, yc_in, xc_va, base_va, lam_arr)
    sq_u1 = (oof_u1_grid - y_ref[None, :, :]) ** 2
    sse_u1_gl = sq_u1.sum(axis=(1, 2))
    best_u1 = int(np.argmin(sse_u1_gl))
    lam_gene = float(lam_arr[best_u1])

    oof_u1_sel = np.empty((n_ctx, n_genes), dtype=np.float64)
    for _, out, *_ in fold_cache:
        lg = int(np.argmin(sse_u1_gl - sq_u1[:, out, :].sum(axis=(1, 2))))
        oof_u1_sel[out] = oof_u1_grid[lg, out, :]
    del oof_u1_grid, sq_u1

    # Term 2: globally penalised whole-transcriptome dual ridge (guarded at small n_groups)
    d1_sel = oof_u1_sel - oof_const
    use_global = len(uniq_g) >= min_groups_req
    if use_global:
        if warn_on_boundary:
            min_stratum_groups = min(
                int(len(np.unique(grp_arr[st_arr == s]))) for s in np.unique(st_arr)
            )
            if min_stratum_groups < min_groups_req:
                warnings.warn(
                    f"min_groups_for_global={min_groups_req} checks total distinct training "
                    f"groups (n_groups={len(uniq_g)}), but at least one stratum has only "
                    f"{min_stratum_groups} distinct group(s). In non-crossed designs, sparse "
                    "strata leave fewer centred inner-fold groups; raise min_groups_for_global "
                    "or the lower bound of lams_global if needed.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        n_lam_gl = len(lam_gl_arr)
        oof_u2_grid = np.empty((n_lam_gl, n_ctx, n_genes), dtype=np.float64)
        for inn, out, xc_in, xc_va, yc_in, base_va in fold_cache:
            z_in, z_va, sc = _transform_features(xc_in, xc_va, feature_mode)
            oof_u2_grid[:, out, :] = _krr_predict_grid(
                z_in,
                yc_in,
                z_va,
                base_va,
                sc,
                lam_gl_arr,
                weights_tr=None if wt_arr is None else wt_arr[inn],
            )
        sq_u2 = (oof_u2_grid - y_ref[None, :, :]) ** 2
        sse_u2_gl = sq_u2.sum(axis=(1, 2))
        best_u2 = int(np.argmin(sse_u2_gl))
        lam_global = float(lam_gl_arr[best_u2])

        oof_u2_sel = np.empty((n_ctx, n_genes), dtype=np.float64)
        for _, out, *_ in fold_cache:
            lg = int(np.argmin(sse_u2_gl - sq_u2[:, out, :].sum(axis=(1, 2))))
            oof_u2_sel[out] = oof_u2_grid[lg, out, :]
        del oof_u2_grid, sq_u2

        d2_sel = oof_u2_sel - oof_const
        w = _solve_nnls([oof_const, d1_sel, d2_sel], y_ref, sum_le_1=False, upper=1.0)
        oof_pred = w[0] * oof_const + w[1] * d1_sel + w[2] * d2_sel

        if warn_on_boundary and w[2] > 0.0 and np.isfinite(lam_global):
            finite_lams = lam_gl_arr[np.isfinite(lam_gl_arr)]
            if len(finite_lams) > 0 and lam_global <= float(finite_lams.min()) * (1.0 + 1e-12):
                warnings.warn(
                    f"Selected lam_global={lam_global:g} hit the lower grid boundary "
                    f"with n_groups={len(uniq_g)} and weight w_global={w[2]:.3f}. "
                    "At small group counts this may reflect near-unregularised interpolation "
                    "from single-level CV coupling; consider min_groups_for_global=4 or "
                    "raising the lower bound of lams_global (e.g. >= 0.1).",
                    RuntimeWarning,
                    stacklevel=2,
                )
    else:
        lam_global = float(np.inf)
        w2_only = _solve_nnls([oof_const, d1_sel], y_ref, sum_le_1=False, upper=1.0)
        w = np.array([w2_only[0], w2_only[1], 0.0], dtype=np.float64)
        oof_pred = w[0] * oof_const + w[1] * d1_sel

    return UnifiedOffsetFit(
        lam_gene=lam_gene,
        lam_global=lam_global,
        weights=(float(w[0]), float(w[1]), float(w[2])),
        feature_mode=feature_mode,
        stratum_ridge_penalty=float(stratum_ridge_penalty),
        x_tr=x_arr.copy(),
        strata_tr=st_arr.copy(),
        yc_tr=yc_full,
        x_means={k: v.copy() for k, v in x_means.items()},
        x_global_mean=x_gmean.copy(),
        y_means={k: v.copy() for k, v in y_means.items()},
        y_global_mean=y_gmean.copy(),
        weights_tr=None if wt_arr is None else wt_arr.copy(),
        oof_predictions=oof_pred,
        oof_target=y_ref,
        oof_mse=float(np.mean((oof_pred - y_ref) ** 2)),
        n_train_ctx=int(n_ctx),
        n_groups=int(len(uniq_g)),
        n_genes=int(n_genes),
    )


def predict_unified_offset(
    fit: UnifiedOffsetFit,
    x_te: np.ndarray,
    strata_te: np.ndarray | None = None,
    infer_stratum: StratumInference = "none",
) -> np.ndarray:
    """Predict shared offsets for held-out contexts using a ``UnifiedOffsetFit``."""
    x_arr = np.asarray(x_te, dtype=np.float64)
    if x_arr.ndim != 2 or x_arr.shape[1] != fit.n_genes:
        raise ValueError(f"x_te must have shape (n_test_ctx, {fit.n_genes}), got {x_arr.shape}")

    if strata_te is None:
        uniq = np.unique(fit.strata_tr)
        if len(uniq) == 1:
            st_arr = np.full(x_arr.shape[0], uniq[0], dtype=uniq.dtype)
        elif infer_stratum == "ridge":
            st_arr = infer_stratum_ridge(
                fit.x_tr, fit.strata_tr, x_arr, penalty=fit.stratum_ridge_penalty
            )
        elif infer_stratum == "centroid":
            st_arr = infer_stratum_centroid(fit.x_tr, fit.strata_tr, x_arr)
        else:
            raise ValueError(
                "strata_te is required when multiple training strata are present "
                "(or pass infer_stratum='ridge' / 'centroid')"
            )
    else:
        st_arr = np.asarray(strata_te)
        if st_arr.shape != (x_arr.shape[0],):
            raise ValueError(f"strata_te must have shape ({x_arr.shape[0]},), got {st_arr.shape}")

    xc_tr_full, _ = _stratum_center_apply(fit.x_tr, fit.strata_tr, fit.x_means, fit.x_global_mean)
    xc_te_full, _ = _stratum_center_apply(x_arr, st_arr, fit.x_means, fit.x_global_mean)
    base_te = np.stack([fit.y_means.get(s, fit.y_global_mean) for s in st_arr], axis=0)

    w0, w1, w2 = fit.weights
    out = w0 * base_te
    if w1 != 0.0 and np.isfinite(fit.lam_gene):
        u1_te = _genewise_predict_grid(
            xc_tr_full, fit.yc_tr, xc_te_full, base_te, np.array([fit.lam_gene], dtype=np.float64)
        )[0]
        out = out + w1 * (u1_te - base_te)
    if w2 != 0.0 and np.isfinite(fit.lam_global):
        z_tr_f, z_te_f, sc_f = _transform_features(xc_tr_full, xc_te_full, fit.feature_mode)
        u2_te = _krr_predict_grid(
            z_tr_f,
            fit.yc_tr,
            z_te_f,
            base_te,
            sc_f,
            np.array([fit.lam_global], dtype=np.float64),
            weights_tr=fit.weights_tr,
        )[0]
        out = out + w2 * (u2_te - base_te)
    return out


def fit_predict_all_estimators(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    groups_tr: np.ndarray,
    strata_tr: np.ndarray,
    X_te: np.ndarray,
    strata_te: np.ndarray,
    lams: np.ndarray = LAM_GRID_DEFAULT,
    modes: tuple[str, ...] = ("std", "unstd", "cos", "sqrtstd"),
    bstrict_fn: RefitHook | None = None,
    use_weights_in_cv: np.ndarray | None = None,
    include_pergene_gate: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Fit the full benchmark family of unified post-hoc offset estimators.

    Retains the exact estimator keys evaluated in the study. To reproduce the
    complete unguarded ablation grid at ``n_groups <= 3``, the
    ``U3_shrink0_u1gl_unstd`` key is computed **without** the
    ``min_groups_for_global=4`` guard: it matches
    ``fit_unified_offset(..., min_groups_for_global=2)`` for all
    ``n_groups >= 2``, and matches the default ``fit_unified_offset(...)``
    whenever ``n_groups >= 4``.
    """
    X_tr = np.asarray(X_tr, dtype=np.float64)
    Y_tr = np.asarray(Y_tr, dtype=np.float64)
    X_te = np.asarray(X_te, dtype=np.float64)
    groups_tr = np.asarray(groups_tr)
    strata_tr = np.asarray(strata_tr)
    strata_te = np.asarray(strata_te)
    lams = np.asarray(lams, dtype=np.float64)

    n, p = Y_tr.shape
    m = X_te.shape[0]
    n_lam = len(lams)
    uniq_g = np.unique(groups_tr)
    if len(uniq_g) < 2:
        raise ValueError("At least 2 distinct training groups are required for leave-one-group-out CV")
    g_idx = np.arange(p)

    xc_tr_full, mu_x_full, gx_full = _stratum_center_fit(X_tr, strata_tr)
    xc_te_full, _ = _stratum_center_apply(X_te, strata_te, mu_x_full, gx_full)
    yc_tr_full, mu_y_full, gy_full = _stratum_center_fit(Y_tr, strata_tr)
    base_te_full = np.stack([mu_y_full.get(s, gy_full) for s in strata_te], axis=0)

    fold_cache = []
    y_ref = np.empty_like(Y_tr)
    oof_const = np.empty((n, p), dtype=np.float64)
    for g in uniq_g:
        out = groups_tr == g
        inn = ~out
        if bstrict_fn is not None:
            y_in, y_va = bstrict_fn(g)
        else:
            y_in, y_va = Y_tr[inn], Y_tr[out]
        y_ref[out] = y_va
        xc_in, mu_x, gx = _stratum_center_fit(X_tr[inn], strata_tr[inn])
        xc_va, _ = _stratum_center_apply(X_tr[out], strata_tr[out], mu_x, gx)
        yc_in, mu_y, gy = _stratum_center_fit(y_in, strata_tr[inn])
        base_va = np.stack([mu_y.get(s, gy) for s in strata_tr[out]], axis=0)
        oof_const[out] = base_va
        fold_cache.append((g, inn, out, xc_in, xc_va, yc_in, base_va))

    preds_te: dict[str, np.ndarray] = {}
    oofs: dict[str, np.ndarray] = {}
    meta: dict = {"n_train_ctx": int(n), "n_groups": int(len(uniq_g)), "n_genes": int(p)}

    preds_te["zero"] = np.zeros((m, p), dtype=np.float64)
    oofs["zero"] = np.zeros((n, p), dtype=np.float64)
    preds_te["const"] = base_te_full.copy()
    oofs["const"] = oof_const

    # 1) U1: gene-wise ridge (per-gene & global penalty)
    oof_u1_grid = np.empty((n_lam, n, p), dtype=np.float64)
    for _, _, out, xc_in, xc_va, yc_in, base_va in fold_cache:
        oof_u1_grid[:, out, :] = _genewise_predict_grid(xc_in, yc_in, xc_va, base_va, lams)
    u1_full_grid = _genewise_predict_grid(xc_tr_full, yc_tr_full, xc_te_full, base_te_full, lams)
    sq_u1 = (oof_u1_grid - y_ref[None, :, :]) ** 2
    sse_u1_pg = sq_u1.sum(axis=1)
    sse_u1_gl = sse_u1_pg.sum(axis=1)
    bl_u1_gl = int(np.argmin(sse_u1_gl))
    bl_u1_pg = np.argmin(sse_u1_pg, axis=0)
    preds_te["U1_genewise"] = u1_full_grid[bl_u1_pg, :, g_idx].T
    oofs["U1_genewise"] = oof_u1_grid[bl_u1_pg, :, g_idx].T
    preds_te["U1_global"] = u1_full_grid[bl_u1_gl].copy()
    oofs["U1_global"] = oof_u1_grid[bl_u1_gl].copy()
    meta["U1_global_lam"] = float(lams[bl_u1_gl])
    meta["U1_genewise_frac_inf"] = float(np.mean(~np.isfinite(lams[bl_u1_pg])))

    oof_u1_selcv = np.empty((n, p), dtype=np.float64)
    oof_u1gl_selcv = np.empty((n, p), dtype=np.float64)
    for _, _, out, *_ in fold_cache:
        lg = np.argmin(sse_u1_pg - sq_u1[:, out, :].sum(axis=1), axis=0)
        oof_u1_selcv[out] = oof_u1_grid[lg, :, g_idx].T[out]
        lgg = int(np.argmin(sse_u1_gl - sq_u1[:, out, :].sum(axis=(1, 2))))
        oof_u1gl_selcv[out] = oof_u1_grid[lgg, out, :]
    del oof_u1_grid, u1_full_grid, sq_u1

    # 2) U2: whole-transcriptome dual ridge, one scaling mode at a time
    u2_selcv: dict[str, np.ndarray] = {}
    best_u2_global_name = None
    best_u2_global_sse = np.inf
    for md in modes:
        oof_grid = np.empty((n_lam, n, p), dtype=np.float64)
        for _, inn, out, xc_in, xc_va, yc_in, base_va in fold_cache:
            z_in, z_va, sc = _transform_features(xc_in, xc_va, md)
            oof_grid[:, out, :] = _krr_predict_grid(
                z_in,
                yc_in,
                z_va,
                base_va,
                sc,
                lams,
                weights_tr=use_weights_in_cv[inn] if use_weights_in_cv is not None else None,
            )
        z_tr_f, z_te_f, sc_f = _transform_features(xc_tr_full, xc_te_full, md)
        full_grid = _krr_predict_grid(
            z_tr_f,
            yc_tr_full,
            z_te_f,
            base_te_full,
            sc_f,
            lams,
            weights_tr=use_weights_in_cv,
        )
        sq = (oof_grid - y_ref[None, :, :]) ** 2
        sse_pg = sq.sum(axis=1)
        sse_gl = sse_pg.sum(axis=1)
        bl_gl = int(np.argmin(sse_gl))
        bl_pg = np.argmin(sse_pg, axis=0)
        k_gl = f"U2_{md}_global"
        k_pg = f"U2_{md}_pergene"
        preds_te[k_gl] = full_grid[bl_gl].copy()
        oofs[k_gl] = oof_grid[bl_gl].copy()
        preds_te[k_pg] = full_grid[bl_pg, :, g_idx].T
        oofs[k_pg] = oof_grid[bl_pg, :, g_idx].T
        meta[f"{k_gl}_lam"] = float(lams[bl_gl])
        meta[f"{k_pg}_frac_inf"] = float(np.mean(~np.isfinite(lams[bl_pg])))
        if float(sse_gl[bl_gl]) < best_u2_global_sse:
            best_u2_global_sse = float(sse_gl[bl_gl])
            best_u2_global_name = k_gl
        sel = np.empty((n, p), dtype=np.float64)
        for _, _, out, *_ in fold_cache:
            lg = int(np.argmin(sse_gl - sq[:, out, :].sum(axis=(1, 2))))
            sel[out] = oof_grid[lg, out, :]
        u2_selcv[k_gl] = sel
        del oof_grid, full_grid, sq

    meta["best_u2_global_by_cv"] = best_u2_global_name

    # 3) U3: combinations of const + U1 (own-gene) + U2 (whole-transcriptome)
    resid_c = y_ref - oof_const
    d1_sel = oof_u1_selcv - oof_const
    d1gl_sel = oof_u1gl_selcv - oof_const
    d1_te = preds_te["U1_genewise"] - preds_te["const"]
    d1gl_te = preds_te["U1_global"] - preds_te["const"]

    def _add_combo(tag: str, k_u2: str) -> None:
        d2_sel = u2_selcv[k_u2] - oof_const
        d2_te = preds_te[k_u2] - preds_te["const"]
        ws = _solve_nnls([d1_sel, d2_sel], resid_c, sum_le_1=True, upper=1.0)
        preds_te[f"U3_simplex_u1_{tag}"] = preds_te["const"] + ws[0] * d1_te + ws[1] * d2_te
        oofs[f"U3_simplex_u1_{tag}"] = oof_const + ws[0] * d1_sel + ws[1] * d2_sel
        meta[f"U3_simplex_u1_{tag}_w"] = [float(x) for x in ws]

        wa = _solve_nnls([d1_sel, d2_sel], resid_c, sum_le_1=False, upper=1.0)
        preds_te[f"U3_add_u1_{tag}"] = preds_te["const"] + wa[0] * d1_te + wa[1] * d2_te
        oofs[f"U3_add_u1_{tag}"] = oof_const + wa[0] * d1_sel + wa[1] * d2_sel
        meta[f"U3_add_u1_{tag}_w"] = [float(x) for x in wa]

        w0 = _solve_nnls([oof_const, d1_sel, d2_sel], y_ref, sum_le_1=False, upper=1.0)
        preds_te[f"U3_shrink0_u1_{tag}"] = w0[0] * preds_te["const"] + w0[1] * d1_te + w0[2] * d2_te
        oofs[f"U3_shrink0_u1_{tag}"] = w0[0] * oof_const + w0[1] * d1_sel + w0[2] * d2_sel
        meta[f"U3_shrink0_u1_{tag}_w"] = [float(x) for x in w0]

        w0g = _solve_nnls([oof_const, d1gl_sel, d2_sel], y_ref, sum_le_1=False, upper=1.0)
        preds_te[f"U3_shrink0_u1gl_{tag}"] = (
            w0g[0] * preds_te["const"] + w0g[1] * d1gl_te + w0g[2] * d2_te
        )
        oofs[f"U3_shrink0_u1gl_{tag}"] = w0g[0] * oof_const + w0g[1] * d1gl_sel + w0g[2] * d2_sel
        meta[f"U3_shrink0_u1gl_{tag}_w"] = [float(x) for x in w0g]

        wc2 = _solve_nnls([oof_const, d2_sel], y_ref, sum_le_1=False, upper=1.0)
        preds_te[f"U2_{tag}_shrink0"] = wc2[0] * preds_te["const"] + wc2[1] * d2_te
        oofs[f"U2_{tag}_shrink0"] = wc2[0] * oof_const + wc2[1] * d2_sel
        meta[f"U2_{tag}_shrink0_w"] = [float(x) for x in wc2]

    for md in modes:
        _add_combo(md, f"U2_{md}_global")

    for md in ("unstd", "sqrtstd"):
        if md not in modes:
            continue
        k_u2 = f"U2_{md}_global"
        d2_sel = u2_selcv[k_u2] - oof_const
        d2_te = preds_te[k_u2] - preds_te["const"]
        w1s, w2s = _solve_2var_pergene(d1_sel, d2_sel, resid_c, sum_le_1=True)
        preds_te[f"U3_pg_simplex_u1_{md}"] = preds_te["const"] + w1s[None, :] * d1_te + w2s[None, :] * d2_te
        oofs[f"U3_pg_simplex_u1_{md}"] = oof_const + w1s[None, :] * d1_sel + w2s[None, :] * d2_sel
        w1a, w2a = _solve_2var_pergene(d1_sel, d2_sel, resid_c, sum_le_1=False)
        preds_te[f"U3_pg_add_u1_{md}"] = preds_te["const"] + w1a[None, :] * d1_te + w2a[None, :] * d2_te
        oofs[f"U3_pg_add_u1_{md}"] = oof_const + w1a[None, :] * d1_sel + w2a[None, :] * d2_sel
        meta[f"U3_pg_add_u1_{md}_w_mean"] = [float(w1a.mean()), float(w2a.mean())]

    # 4) Sequential two-stage orthogonalised fit (for unstd)
    if "unstd" in modes:
        lam2 = meta["U2_unstd_global_lam"]
        oof_seq_grid = np.empty((n_lam, n, p), dtype=np.float64)
        for _, _, out, xc_in, xc_va, yc_in, base_va in fold_cache:
            if np.isfinite(lam2):
                z_in, z_va, sc = _transform_features(xc_in, xc_va, "unstd")
                k_in = (z_in @ z_in.T) / sc
                ev, evecs = np.linalg.eigh(0.5 * (k_in + k_in.T))
                ev = np.maximum(ev, 0.0)
                alpha = evecs @ ((evecs.T @ yc_in) / (ev + lam2)[:, None])
                fit_in = k_in @ alpha
                fit_va = ((z_va @ z_in.T) / sc) @ alpha
            else:
                fit_in = np.zeros_like(yc_in)
                fit_va = np.zeros((out.sum(), p), dtype=np.float64)
            oof_seq_grid[:, out, :] = _genewise_predict_grid(
                xc_in, yc_in - fit_in, xc_va, base_va + fit_va, lams
            )
        sq_s = (oof_seq_grid - y_ref[None, :, :]) ** 2
        bl_s_gl = int(np.argmin(sq_s.sum(axis=(1, 2))))
        bl_s_pg = np.argmin(sq_s.sum(axis=1), axis=0)
        if np.isfinite(lam2):
            z_f, z_te_f, sc_f = _transform_features(xc_tr_full, xc_te_full, "unstd")
            k_f = (z_f @ z_f.T) / sc_f
            ev, evecs = np.linalg.eigh(0.5 * (k_f + k_f.T))
            ev = np.maximum(ev, 0.0)
            alpha = evecs @ ((evecs.T @ yc_tr_full) / (ev + lam2)[:, None])
            fit_f = k_f @ alpha
            fit_te = ((z_te_f @ z_f.T) / sc_f) @ alpha
        else:
            fit_f = np.zeros_like(yc_tr_full)
            fit_te = np.zeros((m, p), dtype=np.float64)
        seq_full = _genewise_predict_grid(
            xc_tr_full, yc_tr_full - fit_f, xc_te_full, base_te_full + fit_te, lams
        )
        preds_te["U3_seq_u2_u1pg"] = seq_full[bl_s_pg, :, g_idx].T
        oofs["U3_seq_u2_u1pg"] = oof_seq_grid[bl_s_pg, :, g_idx].T
        preds_te["U3_seq_u2_u1gl"] = seq_full[bl_s_gl].copy()
        oofs["U3_seq_u2_u1gl"] = oof_seq_grid[bl_s_gl].copy()
        del oof_seq_grid, seq_full, sq_s

    # 5) Zero-anchored constant alone
    wc_only = _solve_nnls([oof_const], y_ref, sum_le_1=False, upper=1.0)
    preds_te["const_shrink0"] = wc_only[0] * preds_te["const"]
    oofs["const_shrink0"] = wc_only[0] * oof_const
    meta["const_shrink0_w"] = float(wc_only[0])

    # 6) Gated unified rules using leave-one-group-out OOF predictions for combiners
    pool_1 = {"zero": oofs["zero"], "const": oofs["const"], "U1_genewise": oof_u1_selcv}
    te_1 = {"zero": preds_te["zero"], "const": preds_te["const"], "U1_genewise": preds_te["U1_genewise"]}
    preds_te["G_u1_0se"], meta["G_u1_0se_win"], _ = _select_gated(pool_1, te_1, y_ref, groups_tr, uniq_g, 0.0)
    preds_te["G_u1_1se"], meta["G_u1_1se_win"], _ = _select_gated(pool_1, te_1, y_ref, groups_tr, uniq_g, 1.0)

    if "unstd" in modes:
        d2_sel = u2_selcv["U2_unstd_global"] - oof_const
        pool_u2 = {
            "zero": oofs["zero"],
            "const": oofs["const"],
            "U2_unstd_global": u2_selcv["U2_unstd_global"],
        }
        te_u2 = {
            "zero": preds_te["zero"],
            "const": preds_te["const"],
            "U2_unstd_global": preds_te["U2_unstd_global"],
        }
        preds_te["G_u2unstd_0se"], meta["G_u2unstd_0se_win"], _ = _select_gated(
            pool_u2, te_u2, y_ref, groups_tr, uniq_g, 0.0
        )
        preds_te["G_u2unstd_1se"], meta["G_u2unstd_1se_win"], _ = _select_gated(
            pool_u2, te_u2, y_ref, groups_tr, uniq_g, 1.0
        )

        oof_s0_nest = _nested_shrink_oof([oof_const, d1_sel, d2_sel], y_ref, groups_tr, uniq_g, sum_le_1=False)
        pool_s0 = {"zero": oofs["zero"], "const": oofs["const"], "U3_shrink0_u1_unstd": oof_s0_nest}
        te_s0 = {
            "zero": preds_te["zero"],
            "const": preds_te["const"],
            "U3_shrink0_u1_unstd": preds_te["U3_shrink0_u1_unstd"],
        }
        preds_te["G_s0_u1_unstd_0se"], meta["G_s0_u1_unstd_0se_win"], _ = _select_gated(
            pool_s0, te_s0, y_ref, groups_tr, uniq_g, 0.0
        )
        preds_te["G_s0_u1_unstd_1se"], meta["G_s0_u1_unstd_1se_win"], _ = _select_gated(
            pool_s0, te_s0, y_ref, groups_tr, uniq_g, 1.0
        )

        oof_s0g_nest = _nested_shrink_oof([oof_const, d1gl_sel, d2_sel], y_ref, groups_tr, uniq_g, sum_le_1=False)
        pool_s0g = {"zero": oofs["zero"], "const": oofs["const"], "U3_shrink0_u1gl_unstd": oof_s0g_nest}
        te_s0g = {
            "zero": preds_te["zero"],
            "const": preds_te["const"],
            "U3_shrink0_u1gl_unstd": preds_te["U3_shrink0_u1gl_unstd"],
        }
        preds_te["G_s0_u1gl_unstd_0se"], meta["G_s0_u1gl_unstd_0se_win"], _ = _select_gated(
            pool_s0g, te_s0g, y_ref, groups_tr, uniq_g, 0.0
        )
        preds_te["G_s0_u1gl_unstd_1se"], meta["G_s0_u1gl_unstd_1se_win"], _ = _select_gated(
            pool_s0g, te_s0g, y_ref, groups_tr, uniq_g, 1.0
        )

        oof_add_nest = oof_const + _nested_shrink_oof(
            [d1_sel, d2_sel], resid_c, groups_tr, uniq_g, sum_le_1=False
        )
        pool_a = {"zero": oofs["zero"], "const": oofs["const"], "U3_add_u1_unstd": oof_add_nest}
        te_a = {
            "zero": preds_te["zero"],
            "const": preds_te["const"],
            "U3_add_u1_unstd": preds_te["U3_add_u1_unstd"],
        }
        preds_te["G_add_u1_unstd_0se"], meta["G_add_u1_unstd_0se_win"], _ = _select_gated(
            pool_a, te_a, y_ref, groups_tr, uniq_g, 0.0
        )
        preds_te["G_add_u1_unstd_1se"], meta["G_add_u1_unstd_1se_win"], _ = _select_gated(
            pool_a, te_a, y_ref, groups_tr, uniq_g, 1.0
        )

        pool_u = {
            "zero": oofs["zero"],
            "const": oofs["const"],
            "U1_genewise": oof_u1_selcv,
            "U1_global": oof_u1gl_selcv,
            "U2_unstd_global": u2_selcv["U2_unstd_global"],
            "U3_shrink0_u1_unstd": oof_s0_nest,
        }
        te_u = {k: preds_te[k] for k in pool_u}
        preds_te["G_unified_0se"], meta["G_unified_0se_win"], _ = _select_gated(
            pool_u, te_u, y_ref, groups_tr, uniq_g, 0.0
        )
        preds_te["G_unified_1se"], meta["G_unified_1se_win"], _ = _select_gated(
            pool_u, te_u, y_ref, groups_tr, uniq_g, 1.0
        )

        preds_te["G1_const_u1_0se"], meta["G1_const_u1_0se_win"], _ = _select_gated(
            {"const": oofs["const"], "U1_genewise": oof_u1_selcv},
            {"const": preds_te["const"], "U1_genewise": preds_te["U1_genewise"]},
            y_ref,
            groups_tr,
            uniq_g,
            0.0,
            order=("const",),
        )
        preds_te["G1_const_u1_1se"], meta["G1_const_u1_1se_win"], _ = _select_gated(
            {"const": oofs["const"], "U1_genewise": oof_u1_selcv},
            {"const": preds_te["const"], "U1_genewise": preds_te["U1_genewise"]},
            y_ref,
            groups_tr,
            uniq_g,
            1.0,
            order=("const",),
        )
        preds_te["G1_const_u2_1se"], meta["G1_const_u2_1se_win"], _ = _select_gated(
            {"const": oofs["const"], "U2_unstd_global": u2_selcv["U2_unstd_global"]},
            {"const": preds_te["const"], "U2_unstd_global": preds_te["U2_unstd_global"]},
            y_ref,
            groups_tr,
            uniq_g,
            1.0,
            order=("const",),
        )

    if include_pergene_gate and "unstd" in modes:
        c_names = ["zero", "const", "U1_genewise", "U2_unstd_global"]
        c_oofs = [oofs["zero"], oofs["const"], oof_u1_selcv, u2_selcv["U2_unstd_global"]]
        c_tes = np.stack([preds_te[k] for k in c_names], axis=0)
        c_sse = np.stack([np.sum((co - y_ref) ** 2, axis=0) for co in c_oofs], axis=0)
        win_pg = np.argmin(c_sse, axis=0)
        preds_te["G_pg_0se"] = c_tes[win_pg, :, g_idx].T
        meta["G_pg_0se_fracs"] = {c_names[i]: float(np.mean(win_pg == i)) for i in range(len(c_names))}

    meta["oof_Y_ref_norm2"] = float(np.sum(y_ref ** 2))
    meta["oof_mse"] = {k: float(np.mean((v - y_ref) ** 2)) for k, v in oofs.items()}
    return preds_te, oofs, meta
