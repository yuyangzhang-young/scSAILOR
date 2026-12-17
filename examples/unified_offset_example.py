"""Minimal CPU example of scSAILOR's unified five-scalar shared-offset estimator.

Runs in under one second on synthetic arrays with no study data required:

    python examples/unified_offset_example.py
"""
from __future__ import annotations

import numpy as np

from scsailor.resolution.unified_offset import (
    fit_unified_offset,
    infer_stratum_ridge,
    replace_shared_offset,
)


def main() -> None:
    rng = np.random.default_rng(2026)
    n_genes = 200

    # 1. Larger screen (24 lines across 2 strata): balances all three terms
    n_lines = 24
    groups = np.repeat(np.arange(n_lines), 2)
    strata_tr = np.tile(np.array(["plate_a", "plate_b"]), n_lines)
    stratum_shift = np.where(np.arange(n_genes) < 20, 2.0, 0.0)
    x_tr = rng.normal(size=(2 * n_lines, n_genes)) + (strata_tr[:, None] == "plate_b") * stratum_shift
    beta_gene = rng.normal(scale=0.25, size=n_genes)
    u_lat = rng.normal(scale=0.15, size=(n_genes, 4))
    v_lat = rng.normal(scale=0.35, size=(4, n_genes))
    y_tr = (
        (strata_tr[:, None] == "plate_b") * 0.4
        + x_tr * beta_gene[None, :]
        + (x_tr @ u_lat) @ v_lat
        + rng.normal(scale=0.15, size=(2 * n_lines, n_genes))
    )

    x_te = rng.normal(size=(10, n_genes)) + (np.arange(10)[:, None] % 2) * stratum_shift
    strata_te = np.where(np.arange(10) % 2 == 1, "plate_b", "plate_a")

    fit_large = fit_unified_offset(x_tr, y_tr, groups, strata_tr)
    pred_inferred_strata = infer_stratum_ridge(x_tr, strata_tr, x_te)
    offsets_hat = fit_large.predict(x_te, infer_stratum="ridge")

    print("Large synthetic screen (n = 48 contexts, 24 groups, 2 strata):")
    print(f"  lam_gene   = {fit_large.lam_gene:.3g}")
    print(f"  lam_global = {fit_large.lam_global:.3g}")
    print(f"  weights    = ({fit_large.weights[0]:.3f}, {fit_large.weights[1]:.3f}, {fit_large.weights[2]:.3f})")
    print(f"  stratum inference accuracy = {int((pred_inferred_strata == strata_te).sum())}/{len(strata_te)}")

    # Apply replacement to a synthetic model's predictions (3 perturbations per held-out context)
    codes = np.repeat(np.arange(len(x_te)), 3)
    anchors = rng.normal(size=(len(codes), n_genes))
    raw_preds = anchors + rng.normal(scale=0.3, size=anchors.shape)
    replaced = replace_shared_offset(raw_preds, anchors, codes, offsets_hat, clip_min=0.0)
    print(f"  replaced prediction shape  = {replaced.shape}, min = {replaced.min():.3f}")

    # 2. Small noisy screen (4 groups, pure noise): shrinks safely toward zero
    x_small = rng.normal(size=(4, n_genes))
    y_small = rng.normal(scale=1.0, size=(4, n_genes))
    fit_small = fit_unified_offset(x_small, y_small, np.arange(4))
    pred_small = fit_small.predict(rng.normal(size=(2, n_genes)))
    print("\nSmall noisy screen (n = 4 contexts, 4 groups, pure noise):")
    print(f"  weights    = ({fit_small.weights[0]:.3f}, {fit_small.weights[1]:.3f}, {fit_small.weights[2]:.3f})")
    print(f"  mean squared replacement   = {float(np.mean(pred_small ** 2)):.5f}")

    # 3. Very small screen (3 groups): default min_groups_for_global=4 disables the global term
    x_tiny = rng.normal(size=(3, n_genes))
    y_tiny = 0.4 * x_tiny + rng.normal(scale=0.5, size=(3, n_genes))
    fit_tiny = fit_unified_offset(x_tiny, y_tiny, np.arange(3))
    print("\nVery small screen (n = 3 contexts, 3 groups, default n >= 4 guard):")
    print(f"  lam_gene   = {fit_tiny.lam_gene:.3g}")
    print(f"  lam_global = {fit_tiny.lam_global:.3g}  (disabled by min_groups_for_global=4)")
    print(f"  weights    = ({fit_tiny.weights[0]:.3f}, {fit_tiny.weights[1]:.3f}, {fit_tiny.weights[2]:.3f})")


if __name__ == "__main__":
    main()
