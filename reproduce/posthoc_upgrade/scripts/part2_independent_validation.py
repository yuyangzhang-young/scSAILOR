#!/usr/bin/env python3
"""Part 2 (Jean Request #2): Independently validate the frozen unified estimator.

Evaluates `scsailor.resolution.unified_offset.fit_unified_offset` (`BS_U3_shrink0_u1gl_unstd`,
`feature_mode="unstd"`, `min_groups_for_global=4`, `B-strict` inner leave-one-group-out refit)
with ZERO methodological or hyperparameter adjustments on two independent external multi-context
chemical perturbation benchmarks that had zero contact with unified-estimator development:

  Part 2A (Primary 6-architecture + model-free benchmark):
    GSE306429 (DeMeo et al., Science 2025; 104 compounds x 10 human cell identities, 140 contexts,
    3 strict zero-cell holdout folds F1-F3; 54/54 Mean [L1] fits across all 6 neural architectures
    [Summary-statistics, DeepSets, Attention, State, CPA, PrePR-CT] + 26/27 Cells [L4] fits +
    model-free Pooled + unified).
    Co-primary reporting under both official 3-fold context-equal weighting and 10-identity equal
    weighting (exact 2^10 = 1,024 two-sided sign-flip permutation p-values + B = 10,000 identity
    cluster bootstrap 95% CIs), plus F1 stratified into out-of-range PAD (-3.1 SD) vs non-PAD,
    growth-program pull-back elimination, 10-identity Hallmark rankings & magnitude recovery,
    and supplementary Sensitivity S1 (identity-collapsed) & S2 (inverse-group-size weighted).

  Part 2B (Secondary 160-cell-line model-free benchmark in the small-control-pool regime):
    MIX-seq 24-hour chemical screen (McFarland et al., Nature Communications 2020; Zenodo 10044268
    McFarlandTsherniak2020.h5ad, SHA-256 verified; 86,907 QC-normal cells across 4 matched pools
    [expt1_24h, expt3_24h, expt10A_24h, expt10B_24h], 13 oncology drugs, 160 solid-tumor cell lines
    at min_ctrl >= 20 [200 contexts, 1,096 treated units] and 121 lines at min_ctrl >= 40 sensitivity).
    Applies full-matrix per-cell CP10K + log1p, disjoint 50/50 DMSO split (S_q vs C_q), 3-fold
    zero-cell-line holdout, training-only 2,000 Seurat-v3 VST HVGs, and frozen `fit_unified_offset`.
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

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata, spearmanr

HERE = Path(__file__).resolve().parent
STUDY = Path(os.environ.get("SCSAILOR_STUDY_ROOT", "."))
DELIV = STUDY / "deliverables"
WORK = Path(os.environ.get("SCSAILOR_WORK_ROOT", "work"))

for p in (
    HERE,
    DELIV / "supp-weighted-r2-20261023",
    DELIV / "fig2-extra-metrics-20261009",
    DELIV / "scsailor-mechanism-suite-20261217",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scsailor.resolution import unified_offset as UO
import fast_metrics as FM
import wr2_adapted as WA
from compute_metrics import F as CM_F, pds_rows

GMT_PATH = DELIV / "jean-information-sources-20261109/pathway/data/h.all.v2025.1.Hs.symbols.gmt"
GROWTH_SETS = ("HALLMARK_E2F_TARGETS", "HALLMARK_G2M_CHECKPOINT", "HALLMARK_MITOTIC_SPINDLE")

GSE_DATA_ROOT = Path(os.environ.get("SCSAILOR_DATA_ROOT", "data")) / "gse306429-inputs"
GSE_TRUTH_PATHS = {
    "F1": Path(os.environ.get("SCSAILOR_DATA_ROOT", "data")) / "gse306429-inputs/F1/HELDOUT_TRUTH.npz",
    "F2": Path(os.environ.get("SCSAILOR_DATA_ROOT", "data")) / "gse306429-inputs/F2/HELDOUT_TRUTH.npz",
    "F3": Path(os.environ.get("SCSAILOR_DATA_ROOT", "data")) / "gse306429-inputs/F3/HELDOUT_TRUTH.npz",
}
MIXSEQ_H5AD = Path(os.environ.get("SCSAILOR_MIXSEQ_H5AD", "data/external/McFarlandTsherniak2020.h5ad"))
MIXSEQ_EXPECTED_SHA256 = "94a7240047b9ce6822dc2aa1e7a66c1fd8b00be842e5a95fc72cbeb6f2834d2c"

METRICS_9 = (
    "mse", "weighted_r2", "weighted_r2_contrast",
    "pearson_delta", "spearman_delta", "direction_top50",
    "cosine_pds", "systema_pearson_delta", "systema_pearson_delta_observed",
)
MODELS_5_FULL = ("Summary-statistics", "DeepSets", "Attention", "State", "CPA")
MODELS_6_ALL = ("Summary-statistics", "DeepSets", "Attention", "State", "CPA", "PrePR-CT")
MODELS_3_BUILT = ("Summary-statistics", "DeepSets", "Attention")
SEEDS_STR = ("31002", "31003", "31004")

BOOT_GSE_B = 10000
BOOT_GSE_SEED = 20261219
BOOT_MIX_B = 5000
BOOT_MIX_SEED = 20261220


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


def load_hallmark_sets() -> dict[str, set[str]]:
    out = {}
    for line in GMT_PATH.read_text().splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 3 and parts[0].startswith("HALLMARK_"):
            out[parts[0]] = set(parts[2:])
    return out


def build_program_matrix(genes: np.ndarray, hsets: dict[str, set[str]], min_genes: int = 10) -> tuple[np.ndarray, list[str]]:
    g_list = [str(g) for g in genes]
    names = []
    cols = []
    for pname in sorted(hsets):
        mk = np.array([g in hsets[pname] for g in g_list], dtype=np.float64)
        cnt = float(mk.sum())
        if cnt >= min_genes:
            names.append(pname)
            cols.append(mk / cnt)
    return np.column_stack(cols), names


def exact_signflip_pvalue(deltas: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Exact two-sided paired cluster sign-flip permutation p-value across N independent biological identities (2^N)."""
    d = np.asarray(deltas, dtype=np.float64)
    assert d.ndim == 1 and 1 <= len(d) <= 20 and np.all(np.isfinite(d))
    n = len(d)
    if weights is None:
        w = np.ones(n, dtype=np.float64) / float(n)
    else:
        w = np.asarray(weights, dtype=np.float64)
        assert w.shape == (n,) and np.all(np.isfinite(w)) and float(w.sum()) > 0.0
        w = w / float(w.sum())
    wd = w * d
    obs = abs(float(wd.sum()))
    bits = ((np.arange(1 << n, dtype=np.int64)[:, None] >> np.arange(n)) & 1) * 2 - 1
    perm_stats = np.abs(bits @ wd)
    return float(np.mean(perm_stats >= obs - 1e-15))


def exact_signflip_pvalue_10(deltas_10: np.ndarray) -> float:
    """Exact two-sided paired sign-flip permutation p-value across N = 10 independent identities (2^10 = 1,024)."""
    d = np.asarray(deltas_10, dtype=np.float64)
    assert d.shape == (10,)
    return exact_signflip_pvalue(d, weights=None)


def build_ref_dict(truth: np.ndarray, weight: np.ndarray, context: np.ndarray, p_code: np.ndarray, C_unit: np.ndarray, r_bar: np.ndarray, group_labels: np.ndarray) -> dict:
    ybar = WA.context_mean(truth, weight, context)
    d = truth - ybar
    names = np.unique(group_labels)
    return {
        "C": C_unit,
        "R": C_unit + r_bar[None, :],
        "ybar": ybar,
        "d": d,
        "gene_weight": WA.effect_weights(d),
        "index": np.searchsorted(names, group_labels),
        "names": names,
        "n": len(names),
    }


def per_group_scores(Q: np.ndarray, u: dict, ref: dict, tcache: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rc = CM_F["row_correlation"]
    uv = FM.fast_unit_values(Q, u, ref, tcache, rc, WA, pds_rows)
    out = {}
    w_u = u["weight"]
    for m, v in uv.items():
        good = np.isfinite(v)
        wg = np.where(good, w_u, 0.0)
        out[m] = (
            np.bincount(ref["index"], weights=wg * np.where(good, v, 0.0), minlength=ref["n"]),
            np.bincount(ref["index"], weights=wg, minlength=ref["n"]),
        )
    # Add exact common and contrast MSE per group!
    Xc = np.maximum(Q, 0.0)
    err = Xc - u["truth"]
    c_err = WA.context_mean(err, w_u, u["context"])
    s_err = err - c_err
    den = np.bincount(ref["index"], weights=w_u, minlength=ref["n"])
    out["mse_common"] = (np.bincount(ref["index"], weights=w_u * np.mean(c_err * c_err, axis=1), minlength=ref["n"]), den)
    out["mse_contrast"] = (np.bincount(ref["index"], weights=w_u * np.mean(s_err * s_err, axis=1), minlength=ref["n"]), den)
    return out


# ==============================================================================
# PART 2A: GSE306429 FROZEN INDEPENDENT VALIDATION (6 Neural Architectures + Model-Free)
# ==============================================================================
def run_gse306429(res_dir: Path, cache_dir: Path, checks: dict) -> None:
    t0 = time.monotonic()
    print("\n=== [Part 2A] GSE306429 Frozen Independent Validation (104 compounds x 10 identities) ===", flush=True)
    npz_cache = cache_dir / "gse306429_heldout_80fits.npz"
    csv_cache = cache_dir / "gse306429_gadi_sha256_receipt.csv"
    assert npz_cache.exists() and csv_cache.exists(), f"Missing GSE306429 verified slice cache in {cache_dir}"
    df_sha = pd.read_csv(csv_cache)
    assert len(df_sha) == 80 and bool(df_sha["sha256_matched"].all()), "GSE306429 SHA-256 verification incomplete!"
    df_sha.to_csv(res_dir / "p2a_gse306429_upstream_80fits_sha256.csv", index=False)

    slices_z = np.load(npz_cache, allow_pickle=False)
    hsets = load_hallmark_sets()
    growth_genes_union = sorted(set().union(*(hsets[s] for s in GROWTH_SETS)))

    FOLDS = ("F1", "F2", "F3")
    OFF_ARMS = ("zero", "const", "old_genewise", "BS_U1_genewise", "unified", "S1_collapsed", "S2_inv_wt")

    ufit_rows = []
    pure_off_ctx_rows = []
    fit_9m_rows = []
    growth_rows = []

    # Per-identity (10 identities total across F1-F3: F1 has A549, CD8+, PAD, PC3 [4]; F2 has A375, HBEC, HepG2 [3]; F3 has CD34+, HA1E, HEK293T [3])
    # Verify exact partition of the 10 identities across F1, F2, F3!
    all_identities_seen = []
    # Store per-identity (num, den) for every track & arm so 10-identity equal weighting, sign-flip p-values, and B=10,000 identity bootstrap are 100% exact!
    id_store: dict[tuple[str, str], dict[str, dict[str, tuple[float, float]]]] = {}
    fold_pt_store: dict[tuple[str, str, str], dict[str, float]] = {}

    # Within-fold Hallmark program rankings & replicate-library-debiased magnitude recovery!
    panels_by_fold = {
        f: pd.read_csv(GSE_DATA_ROOT / f / "data/panel.csv")["gene_id"].astype(str).to_numpy()
        for f in FOLDS
    }
    common_genes = sorted(set(panels_by_fold["F1"]) & set(panels_by_fold["F2"]) & set(panels_by_fold["F3"]))
    common_arr = np.array(common_genes, dtype=str)
    W_common, common_hnames = build_program_matrix(common_arr, hsets, min_genes=10)
    PROG_ARMS_GSE = (
        "Pooled_baseline_unclipped", "Pooled_baseline", "Pooled+old_genewise", "Pooled+unified",
        "5mod_Mean:raw", "5mod_Mean:zero", "5mod_Mean:const", "5mod_Mean:old_genewise", "5mod_Mean:unified",
    )
    wf_ctx_rhos: dict[str, list[float]] = {a: [] for a in PROG_ARMS_GSE}
    wf_id_rhos: dict[str, list[float]] = {a: [] for a in PROG_ARMS_GSE}
    wf_xlib_rhos: dict[str, list[float]] = {a: [] for a in PROG_ARMS_GSE}
    wf_xlib_cr: list[np.ndarray] = []
    wf_xlib_vm: list[np.ndarray] = []
    wf_xlib_cp: dict[str, list[np.ndarray]] = {a: [] for a in PROG_ARMS_GSE}
    wf_xlib_vp: dict[str, list[np.ndarray]] = {a: [] for a in PROG_ARMS_GSE}
    stitch_split_records = []

    for fold in FOLDS:
        droot = GSE_DATA_ROOT / fold / "data"
        genes = panels_by_fold[fold]
        g_to_pos = {g: i for i, g in enumerate(genes)}
        com_idx = np.array([g_to_pos[g] for g in common_genes], dtype=np.int64)
        is_growth = np.isin(genes, growth_genes_union)

        with np.load(droot / "training_constants.npz", allow_pickle=False) as zc:
            r_input = zc["r_input"].astype(np.float64)
            tr_keys = [str(x) for x in zc["context_keys"]]
        with np.load(droot / "training_targets.npz", allow_pickle=False) as zt:
            tgt = zt["target"].astype(np.float64)
            par = zt["parent"].astype(np.int64)
            pcd_tr = zt["p_code"].astype(np.int64)
            wt_tr = zt["weight"].astype(np.float64)
            p_ids = [str(x) for x in zt["p_ids"]]
        with np.load(GSE_TRUTH_PATHS[fold], allow_pickle=False) as zh:
            T_he = zh["truth"].astype(np.float64)
            pcd_he = zh["p_code"].astype(np.int64)
            ctx_he = np.array([str(x) for x in zh["context"]])
            cid_he_u = np.array([str(x) for x in zh["cell_id"]])
            wt_he = zh["weight"].astype(np.float64)

        b_tr_map, C_tr_map = {}, {}
        b_he_map, C_he_map = {}, {}
        with h5py.File(droot / "evaluation_inputs.h5", "r") as h:
            for i, k in enumerate(tr_keys):
                b_tr_map[i] = h["train"][k]["x"][:].astype(np.float64).mean(axis=0)
                C_tr_map[i] = h["train"][k]["C"][:].astype(np.float64)
            he_keys = sorted(set(ctx_he.tolist()))
            for i, k in enumerate(he_keys):
                b_he_map[i] = h["heldout"][k]["x"][:].astype(np.float64).mean(axis=0)
                C_he_map[i] = h["heldout"][k]["C"][:].astype(np.float64)

        ctx_order = np.unique(par).astype(np.int64)
        n_tr_ctx = len(ctx_order)
        n_he_ctx = len(he_keys)
        he_k_to_i = {k: i for i, k in enumerate(he_keys)}
        ui_he = np.array([he_k_to_i[c] for c in ctx_he], dtype=np.int64)

        X_tr = np.stack([b_tr_map[int(c)] for c in ctx_order], axis=0)
        C_tr_arr = np.stack([C_tr_map[int(c)] for c in ctx_order], axis=0)
        X_te = np.stack([b_he_map[i] for i in range(n_he_ctx)], axis=0)
        C_te_arr = np.stack([C_he_map[i] for i in range(n_he_ctx)], axis=0)

        groups_tr = np.array([tr_keys[int(c)].split("|")[0] for c in ctx_order])
        groups_te = np.array([k.split("|")[0] for k in he_keys])
        fold_ids = sorted(set(groups_te.tolist()))
        all_identities_seen.extend(fold_ids)

        # Compute exact C_q-referenced training context offsets Y_tr & C_q-referenced drug means pert_means_C
        Y_tr, pert_means_C = UO.compute_context_offsets(tgt, par, pcd_tr, C_tr_map, ctx_order, weights=wt_tr)
        refit_hook = UO.make_refit_offset_hook(tgt, par, pcd_tr, C_tr_map, ctx_order, groups_tr, weights=wt_tr)

        # 1) Fit FROZEN PRIMARY unified estimator (zero hyperparameter or structural modifications!)
        ufit = UO.fit_unified_offset(
            X_tr, Y_tr, groups_tr, strata_tr=None,
            refit_hook=refit_hook, feature_mode="unstd", min_groups_for_global=4,
        )
        off_uni = ufit.predict(X_te)
        ufit_rows.append({
            "dataset": "GSE306429", "fold": fold, "variant": "Primary_frozen_unified",
            "n_train_ctx": ufit.n_train_ctx, "n_groups": ufit.n_groups, "n_heldout_ctx": n_he_ctx,
            "heldout_identities": ";".join(fold_ids),
            "lam_gene": ufit.lam_gene, "lam_global": ufit.lam_global,
            "w_const": ufit.weights[0], "w_gene": ufit.weights[1], "w_global": ufit.weights[2],
            "oof_mse": ufit.oof_mse,
        })

        # Comparator family (un-refitted old_genewise vs B-strict BS_U1_genewise)
        st0_tr = np.zeros(n_tr_ctx, dtype=np.int64)
        st0_te = np.zeros(n_he_ctx, dtype=np.int64)
        preds_nob, _, _ = UO.fit_predict_all_estimators(
            X_tr, Y_tr, groups_tr, st0_tr, X_te, st0_te,
            modes=("unstd",), bstrict_fn=None, include_pergene_gate=False,
        )
        preds_bs, _, _ = UO.fit_predict_all_estimators(
            X_tr, Y_tr, groups_tr, st0_tr, X_te, st0_te,
            modes=("unstd",), bstrict_fn=refit_hook, include_pergene_gate=False,
        )
        assert float(np.max(np.abs(preds_bs["U3_shrink0_u1gl_unstd"] - off_uni))) <= 1e-12

        # Pre-registered Sensitivity S1 (identity-collapsed training rows) & S2 (inverse-group-multiplicity weights)
        w_ctx_tr = np.array([float(wt_tr[par == int(c)].sum()) for c in ctx_order], dtype=np.float64)
        uniq_gtr = sorted(set(groups_tr.tolist()))
        X_tr_s1 = np.stack([np.average(X_tr[groups_tr == g], axis=0, weights=w_ctx_tr[groups_tr == g]) for g in uniq_gtr])
        Y_tr_s1 = np.stack([np.average(Y_tr[groups_tr == g], axis=0, weights=w_ctx_tr[groups_tr == g]) for g in uniq_gtr])
        ufit_s1 = UO.fit_unified_offset(
            X_tr_s1, Y_tr_s1, np.array(uniq_gtr), strata_tr=None,
            refit_hook=None, feature_mode="unstd", min_groups_for_global=4,
        )
        off_s1 = ufit_s1.predict(X_te)
        ufit_rows.append({
            "dataset": "GSE306429", "fold": fold, "variant": "Sensitivity_S1_identity_collapsed",
            "n_train_ctx": ufit_s1.n_train_ctx, "n_groups": ufit_s1.n_groups, "n_heldout_ctx": n_he_ctx,
            "heldout_identities": ";".join(fold_ids),
            "lam_gene": ufit_s1.lam_gene, "lam_global": ufit_s1.lam_global,
            "w_const": ufit_s1.weights[0], "w_gene": ufit_s1.weights[1], "w_global": ufit_s1.weights[2],
            "oof_mse": ufit_s1.oof_mse,
        })

        grp_cnt_tr = {g: int(np.sum(groups_tr == g)) for g in uniq_gtr}
        w_inv_tr = np.array([1.0 / grp_cnt_tr[g] for g in groups_tr], dtype=np.float64)
        ufit_s2 = UO.fit_unified_offset(
            X_tr, Y_tr, groups_tr, strata_tr=None,
            refit_hook=refit_hook, weights_tr=w_inv_tr, feature_mode="unstd", min_groups_for_global=4,
        )
        off_s2 = ufit_s2.predict(X_te)
        ufit_rows.append({
            "dataset": "GSE306429", "fold": fold, "variant": "Sensitivity_S2_inv_group_weighted",
            "n_train_ctx": ufit_s2.n_train_ctx, "n_groups": ufit_s2.n_groups, "n_heldout_ctx": n_he_ctx,
            "heldout_identities": ";".join(fold_ids),
            "lam_gene": ufit_s2.lam_gene, "lam_global": ufit_s2.lam_global,
            "w_const": ufit_s2.weights[0], "w_gene": ufit_s2.weights[1], "w_global": ufit_s2.weights[2],
            "oof_mse": ufit_s2.oof_mse,
        })

        offs_ctx = {
            "zero": np.zeros_like(off_uni),
            "const": preds_bs["const"],
            "old_genewise": preds_nob["U1_genewise"],
            "BS_U1_genewise": preds_bs["U1_genewise"],
            "unified": off_uni,
            "S1_collapsed": off_s1,
            "S2_inv_wt": off_s2,
        }

        # Held-out biological offset o_te & anchor context error m_te
        b_he_u = X_te[ui_he]
        C_he_u = C_te_arr[ui_he]
        A0_he = b_he_u + r_input[pcd_he]
        w_ctx_he = np.bincount(ui_he, weights=wt_he, minlength=n_he_ctx)
        o_te = np.empty((n_he_ctx, 2000), dtype=np.float64)
        m_te = np.empty((n_he_ctx, 2000), dtype=np.float64)
        for ci in range(n_he_ctx):
            rr = np.flatnonzero(ui_he == ci)
            o_te[ci] = np.average(T_he[rr] - C_he_u[rr] - pert_means_C[pcd_he[rr]], axis=0, weights=wt_he[rr])
            m_te[ci] = np.average(T_he[rr] - A0_he[rr], axis=0, weights=wt_he[rr])

        # Growth z-score per held-out context (standardized over training C_tr_arr[:, is_growth])
        mu_g_tr = float(C_tr_arr[:, is_growth].mean(axis=1).mean())
        sd_g_tr = float(C_tr_arr[:, is_growth].mean(axis=1).std())
        z_g_te = (C_te_arr[:, is_growth].mean(axis=1) - mu_g_tr) / max(sd_g_tr, 1e-12)

        for aname, arr in offs_ctx.items():
            sq_bio = np.mean((arr - o_te) ** 2, axis=1)
            sq_anc = np.mean((arr - m_te) ** 2, axis=1)
            for ci in range(n_he_ctx):
                pure_off_ctx_rows.append({
                    "fold": fold, "context": he_keys[ci], "identity": groups_te[ci],
                    "is_PAD": bool(groups_te[ci] == "PAD"),
                    "growth_z": float(z_g_te[ci]),
                    "ctx_weight": float(w_ctx_he[ci]),
                    "arm": aname,
                    "bio_offset_mse": float(sq_bio[ci]),
                    "anchor_common_mse": float(sq_anc[ci]),
                })

        # Setup Track 1A / Track 2 full-unit (1,050) references & Track 1B PrePR-CT matched-unit (1,012) references!
        r_bar_tr = r_input[np.unique(pcd_tr)].mean(axis=0)
        u_full = {"truth": T_he, "weight": wt_he, "context": ctx_he, "p_code": pcd_he}
        ref_full = build_ref_dict(T_he, wt_he, ctx_he, pcd_he, C_he_u, r_bar_tr, cid_he_u)
        tcache_full = FM.prepare_truth_cache(T_he, ref_full, u=u_full)

        # PrePR-CT mask (`have` intersection across the 3 PrePR-CT seeds)
        have_1b = np.ones(len(T_he), dtype=bool)
        for s_str in SEEDS_STR:
            have_1b &= slices_z[f"Mean__{fold}__PrePR-CT__{s_str}__have"].astype(bool)
        # Recompute exact context-equal unit weights 1 / n_kept_drugs_in_ctx on Track 1B!
        ctx_1b = ctx_he[have_1b]
        ui_1b_raw = ui_he[have_1b]
        cnt_1b = np.bincount(ui_1b_raw, minlength=n_he_ctx)
        wt_1b = 1.0 / np.maximum(cnt_1b[ui_1b_raw].astype(np.float64), 1.0)
        u_1b = {"truth": T_he[have_1b], "weight": wt_1b, "context": ctx_1b, "p_code": pcd_he[have_1b]}
        ref_1b = build_ref_dict(u_1b["truth"], wt_1b, ctx_1b, u_1b["p_code"], C_he_u[have_1b], r_bar_tr, cid_he_u[have_1b])
        tcache_1b = FM.prepare_truth_cache(u_1b["truth"], ref_1b, u=u_1b)

        def register_pg(track: str, arm_spec: str, pg: dict[str, tuple[np.ndarray, np.ndarray]], r_obj: dict) -> dict[str, float]:
            pts = {}
            for m, (num, den) in pg.items():
                pts[m] = float(num.sum() / den.sum())
                for li, id_name in enumerate(r_obj["names"]):
                    id_store.setdefault((track, arm_spec), {}).setdefault(str(id_name), {})[m] = (float(num[li]), float(den[li]))
            fold_pt_store[(track, arm_spec, fold)] = pts
            return pts

        # Score non-neural baselines on full units (`track = "Track1A_full"`) and 1B units (`track = "Track1B_1012"`)
        det_Qs = {"no_change": b_he_u, "Pooled_baseline": A0_he}
        for oa in OFF_ARMS:
            if oa != "zero":
                det_Qs[f"Pooled+{oa}"] = A0_he + offs_ctx[oa][ui_he]

        for d_arm, Q_d in det_Qs.items():
            pg_f = per_group_scores(Q_d, u_full, ref_full, tcache_full)
            pts_f = register_pg("Track1A_Mean_5models", d_arm, pg_f, ref_full)
            register_pg("Track2_Cells_3models", d_arm, pg_f, ref_full)
            fit_9m_rows.append({"track": "Track1A_Mean_5models", "fold": fold, "model": "None", "level": "det", "seed": "det", "arm": d_arm, "n_units": len(T_he), **pts_f})

            Q_1b = Q_d[have_1b]
            pg_1b = per_group_scores(Q_1b, u_1b, ref_1b, tcache_1b)
            pts_1b = register_pg("Track1B_Mean_6models_1012", d_arm, pg_1b, ref_1b)
            fit_9m_rows.append({"track": "Track1B_Mean_6models_1012", "fold": fold, "model": "None", "level": "det", "seed": "det", "arm": d_arm, "n_units": int(have_1b.sum()), **pts_1b})

        anch_mse_1a = fold_pt_store[("Track1A_Mean_5models", "Pooled_baseline", fold)]["mse"]
        anch_mse_1b = fold_pt_store[("Track1B_Mean_6models_1012", "Pooled_baseline", fold)]["mse"]

        # Helper for Growth-program common error & growth-z correlation (exact g1_growth_transfer parity!)
        def record_growth(level_g: str, model_g: str, arm_g: str, P_clip: np.ndarray) -> None:
            anch_clip = np.maximum(A0_he, 0.0)
            def ctx_m(arr):
                out_c = np.zeros((n_he_ctx, arr.shape[1]), dtype=np.float64)
                np.add.at(out_c, ui_he, wt_he[:, None] * arr)
                return out_c / w_ctx_he[:, None]
            cm_err_p = ctx_m(P_clip - T_he)
            cm_err_a = ctx_m(anch_clip - T_he)
            com_g_p = float(np.sum(w_ctx_he * np.mean(cm_err_p[:, is_growth] ** 2, axis=1)) / w_ctx_he.sum())
            com_g_a = float(np.sum(w_ctx_he * np.mean(cm_err_a[:, is_growth] ** 2, axis=1)) / w_ctx_he.sum())
            com_o_p = float(np.sum(w_ctx_he * np.mean(cm_err_p[:, ~is_growth] ** 2, axis=1)) / w_ctx_he.sum())
            com_o_a = float(np.sum(w_ctx_he * np.mean(cm_err_a[:, ~is_growth] ** 2, axis=1)) / w_ctx_he.sum())
            tot_p = float(np.sum(wt_he * np.mean((P_clip - T_he) ** 2, axis=1)) / wt_he.sum())
            tot_a = float(np.sum(wt_he * np.mean((anch_clip - T_he) ** 2, axis=1)) / wt_he.sum())
            meas_gr = ctx_m(T_he - C_he_u - r_input[pcd_he])[:, is_growth].mean(axis=1)
            pred_gr = ctx_m(P_clip - C_he_u - r_input[pcd_he])[:, is_growth].mean(axis=1)
            # PAD-specific common error on F1
            pad_mask = groups_te == "PAD"
            pad_tot_pct = np.nan
            if np.any(pad_mask):
                pad_u = cid_he_u == "PAD"
                tp_pad = float(np.sum(wt_he[pad_u] * np.mean((P_clip[pad_u] - T_he[pad_u]) ** 2, axis=1)) / wt_he[pad_u].sum())
                ta_pad = float(np.sum(wt_he[pad_u] * np.mean((anch_clip[pad_u] - T_he[pad_u]) ** 2, axis=1)) / wt_he[pad_u].sum())
                pad_tot_pct = 100.0 * (tp_pad / ta_pad - 1.0)
            growth_rows.append({
                "fold": fold, "level": level_g, "model": model_g, "arm": arm_g,
                "common_growth_vs_anchor_pct": 100.0 * (com_g_p / com_g_a - 1.0),
                "common_other_vs_anchor_pct": 100.0 * (com_o_p / com_o_a - 1.0),
                "total_vs_anchor_pct": 100.0 * (tot_p / tot_a - 1.0),
                "PAD_total_vs_anchor_pct": pad_tot_pct,
                "spearman_z_pred_growth": float(spearmanr(z_g_te, pred_gr).statistic),
                "spearman_z_meas_growth": float(spearmanr(z_g_te, meas_gr).statistic),
            })

        record_growth("det", "None", "Pooled_baseline", np.maximum(A0_he, 0.0))
        record_growth("det", "None", "Pooled+unified", np.maximum(det_Qs["Pooled+unified"], 0.0))

        # Score Track 1A (5 full-menu models at Mean), Track 1B (6 models at Mean on 1,012 units), and Track 2 (3 built models at Cells)
        W_fold, fold_hnames = build_program_matrix(genes, hsets, min_genes=10)
        ens5_prog_fold: dict[str, np.ndarray] = {a: np.zeros((len(T_he), len(fold_hnames))) for a in ("raw", "zero", "const", "old_genewise", "unified")}
        ens5_prog_com_cref: dict[str, np.ndarray] = {a: np.zeros((len(T_he), len(common_hnames))) for a in ("raw", "zero", "const", "old_genewise", "unified")}

        for level_m, track_list in (
            ("Mean", [("Track1A_Mean_5models", MODELS_5_FULL, False), ("Track1B_Mean_6models_1012", MODELS_6_ALL, True)]),
            ("Cells", [("Track2_Cells_3models", MODELS_3_BUILT, False)]),
        ):
            for trk_name, m_tuple, sub_1b in track_list:
                u_cur = u_1b if sub_1b else u_full
                ref_cur = ref_1b if sub_1b else ref_full
                tc_cur = tcache_1b if sub_1b else tcache_full
                A0_cur = A0_he[have_1b] if sub_1b else A0_he
                ui_cur = ui_he[have_1b] if sub_1b else ui_he
                n_ctx_cur = n_he_ctx

                # Accumulate multi-model ensemble per-group numerators across models & seeds
                grp_acc: dict[str, list[dict[str, tuple[np.ndarray, np.ndarray]]]] = {}

                for model in m_tuple:
                    raw_seeds = []
                    seed_used = []
                    for s_str in SEEDS_STR:
                        fk = f"{level_m}__{fold}__{model}__{s_str}"
                        if f"{fk}__raw" not in slices_z:
                            continue  # F3_natural_state_31003_L4 pre-registered exclusion
                        P_s = slices_z[f"{fk}__raw"].astype(np.float64)
                        hv_s = slices_z[f"{fk}__have"].astype(bool)
                        if sub_1b:
                            assert np.all(hv_s[have_1b])
                            P_s = P_s[have_1b]
                        else:
                            assert np.all(hv_s)
                        raw_seeds.append(P_s)
                        seed_used.append(s_str)

                    assert len(raw_seeds) >= 2
                    eval_arms = ("raw",) + OFF_ARMS if not sub_1b else ("raw", "zero", "const", "old_genewise", "unified")

                    # Single-seed scoring + 3-seed average scoring (`seed = "3seed_avg"`)
                    mod_seed_pgs: dict[str, list[dict]] = {a: [] for a in eval_arms}
                    for s_str, P_s in zip(seed_used, raw_seeds):
                        for arm_a in eval_arms:
                            Q_a = P_s if arm_a == "raw" else UO.replace_shared_offset(P_s, A0_cur, ui_cur, offs_ctx[arm_a], weights=u_cur["weight"])
                            pg_s = per_group_scores(Q_a, u_cur, ref_cur, tc_cur)
                            mod_seed_pgs[arm_a].append(pg_s)
                            grp_acc.setdefault(arm_a, []).append(pg_s)
                            pts_s = {m: float(pg_s[m][0].sum() / pg_s[m][1].sum()) for m in pg_s}
                            fit_9m_rows.append({
                                "track": trk_name, "fold": fold, "model": model, "level": level_m,
                                "seed": s_str, "arm": arm_a, "n_units": len(A0_cur), **pts_s,
                            })

                    # Register per-model single-seed average into id_store & fold_pt_store
                    for arm_a, pg_list in mod_seed_pgs.items():
                        avg_pg = {
                            m: (np.mean([p[m][0] for p in pg_list], axis=0), pg_list[0][m][1])
                            for m in pg_list[0]
                        }
                        register_pg(trk_name, f"{model}:{arm_a}", avg_pg, ref_cur)

                    # Also evaluate 3-seed averaged prediction (`g1_growth_transfer` convention) on Track 1A & Track 2!
                    if not sub_1b:
                        P_avg = np.mean(raw_seeds, axis=0)
                        for arm_a in ("raw", "zero", "const", "old_genewise", "unified"):
                            Q_avg = P_avg if arm_a == "raw" else UO.replace_shared_offset(P_avg, A0_he, ui_he, offs_ctx[arm_a], weights=wt_he)
                            record_growth(level_m, model, arm_a, np.maximum(Q_avg, 0.0))
                            if level_m == "Mean" and arm_a in ens5_prog_fold:
                                Q_clip_avg = np.maximum(Q_avg, 0.0)
                                ens5_prog_fold[arm_a] += ((Q_clip_avg - b_he_u) @ W_fold) / len(MODELS_5_FULL)
                                ens5_prog_com_cref[arm_a] += ((Q_clip_avg - C_he_u)[:, com_idx] @ W_common) / len(MODELS_5_FULL)

                # Register multi-model group average (`5mod_mean:<arm>` / `6mod_mean:<arm>` / `3mod_mean:<arm>`)
                tag_g = f"{len(m_tuple)}mod_mean"
                for arm_a, pg_list in grp_acc.items():
                    avg_pg = {
                        m: (np.mean([p[m][0] for p in pg_list], axis=0), pg_list[0][m][1])
                        for m in pg_list[0]
                    }
                    register_pg(trk_name, f"{tag_g}:{arm_a}", avg_pg, ref_cur)

        # Canonical within-fold Hallmark biological rankings & cross-library split magnitude recovery
        # (eliminates leave-one-fold-out jackknife anti-correlation from stitching disjoint folds F1-F3!)
        he_meas_fold = (T_he - C_he_u) @ W_fold
        arm_prog_fold = {
            "Pooled_baseline_unclipped": (A0_he - b_he_u) @ W_fold,
            "Pooled_baseline": np.maximum(A0_he - b_he_u, -b_he_u) @ W_fold,
            "Pooled+old_genewise": np.maximum(det_Qs["Pooled+old_genewise"] - b_he_u, -b_he_u) @ W_fold,
            "Pooled+unified": np.maximum(det_Qs["Pooled+unified"] - b_he_u, -b_he_u) @ W_fold,
            "5mod_Mean:raw": ens5_prog_fold["raw"],
            "5mod_Mean:zero": ens5_prog_fold["zero"],
            "5mod_Mean:const": ens5_prog_fold["const"],
            "5mod_Mean:old_genewise": ens5_prog_fold["old_genewise"],
            "5mod_Mean:unified": ens5_prog_fold["unified"],
        }

        for pc_v in np.unique(pcd_he):
            rr_all = np.flatnonzero(pcd_he == pc_v)
            # Mode 1: Within-fold across held-out contexts (for drugs assayed in >= 6 held-out contexts in this fold)
            if len(rr_all) >= 6:
                for j in range(len(fold_hnames)):
                    yj = he_meas_fold[rr_all, j]
                    if np.ptp(yj) <= 1e-12:
                        continue
                    for an in PROG_ARMS_GSE:
                        xj = arm_prog_fold[an][rr_all, j]
                        if np.ptp(xj) <= 1e-12 * max(1.0, float(np.max(np.abs(xj)))):
                            wf_ctx_rhos[an].append(0.0)
                        else:
                            wf_ctx_rhos[an].append(float(spearmanr(xj, yj).statistic))

            # Mode 2 & Mode 3: Within-fold across held-out identities (>= 3 identities) & Half-A vs Half-B cross-library split
            id_y = []
            id_x = {an: [] for an in PROG_ARMS_GSE}
            sp_yA, sp_yB = [], []
            sp_xA = {an: [] for an in PROG_ARMS_GSE}
            sp_xB = {an: [] for an in PROG_ARMS_GSE}
            for id_name in fold_ids:
                rr_id = np.flatnonzero((cid_he_u == id_name) & (pcd_he == pc_v))
                if len(rr_id) == 0:
                    continue
                id_y.append(np.average(he_meas_fold[rr_id], axis=0, weights=wt_he[rr_id]))
                for an in PROG_ARMS_GSE:
                    id_x[an].append(np.average(arm_prog_fold[an][rr_id], axis=0, weights=wt_he[rr_id]))
                if len(rr_id) >= 2:
                    hA, hB = rr_id[0::2], rr_id[1::2]
                    sp_yA.append(np.average(he_meas_fold[hA], axis=0, weights=wt_he[hA]))
                    sp_yB.append(np.average(he_meas_fold[hB], axis=0, weights=wt_he[hB]))
                    for an in PROG_ARMS_GSE:
                        sp_xA[an].append(np.average(arm_prog_fold[an][hA], axis=0, weights=wt_he[hA]))
                        sp_xB[an].append(np.average(arm_prog_fold[an][hB], axis=0, weights=wt_he[hB]))

            if len(id_y) >= 3:
                Ym_id = np.stack(id_y, axis=0)
                for j in range(len(fold_hnames)):
                    yj = Ym_id[:, j]
                    if np.ptp(yj) <= 1e-12:
                        continue
                    for an in PROG_ARMS_GSE:
                        xj = np.stack(id_x[an], axis=0)[:, j]
                        if np.ptp(xj) <= 1e-12 * max(1.0, float(np.max(np.abs(xj)))):
                            wf_id_rhos[an].append(0.0)
                        else:
                            wf_id_rhos[an].append(float(spearmanr(xj, yj).statistic))

            if len(sp_yA) >= 3:
                yA_m = np.stack(sp_yA, axis=0)
                yB_m = np.stack(sp_yB, axis=0)
                for j in range(len(fold_hnames)):
                    if np.ptp(yA_m[:, j]) <= 1e-12 or np.ptp(yB_m[:, j]) <= 1e-12:
                        continue
                    for an in PROG_ARMS_GSE:
                        xA_j = np.stack(sp_xA[an], axis=0)[:, j]
                        xB_j = np.stack(sp_xB[an], axis=0)[:, j]
                        r1 = 0.0 if np.ptp(xA_j) <= 1e-12 * max(1.0, float(np.max(np.abs(xA_j)))) else float(spearmanr(xA_j, yB_m[:, j]).statistic)
                        r2 = 0.0 if np.ptp(xB_j) <= 1e-12 * max(1.0, float(np.max(np.abs(xB_j)))) else float(spearmanr(xB_j, yA_m[:, j]).statistic)
                        wf_xlib_rhos[an].append(0.5 * (r1 + r2))
                nd = len(sp_yA) - 1
                yAc = yA_m - yA_m.mean(axis=0, keepdims=True)
                yBc = yB_m - yB_m.mean(axis=0, keepdims=True)
                wf_xlib_cr.append(np.sum(yAc * yBc, axis=0) / nd)
                wf_xlib_vm.append(0.5 * (np.sum(yAc * yAc, axis=0) + np.sum(yBc * yBc, axis=0)) / nd)
                for an in PROG_ARMS_GSE:
                    xAm = np.stack(sp_xA[an], axis=0)
                    xBm = np.stack(sp_xB[an], axis=0)
                    xAc = xAm - xAm.mean(axis=0, keepdims=True)
                    xBc = xBm - xBm.mean(axis=0, keepdims=True)
                    wf_xlib_cp[an].append(0.5 * (np.sum(xAc * yBc, axis=0) + np.sum(xBc * yAc, axis=0)) / nd)
                    wf_xlib_vp[an].append(0.5 * (np.sum(xAc * xAc, axis=0) + np.sum(xBc * xBc, axis=0)) / nd)

        # Also record C_q-referenced split-library (Half-A / Half-B) responses on the 3-fold common gene panel
        # for cohort-wide multi-identity split-library magnitude recovery (with exact pert_means_C centering)!
        he_meas_com_cref = (T_he - C_he_u)[:, com_idx] @ W_common
        r_C_com = pert_means_C[:, com_idx] @ W_common
        arm_com_cref = {
            "Pooled_baseline_unclipped": (A0_he - C_he_u)[:, com_idx] @ W_common,
            "Pooled_baseline": (np.maximum(A0_he, 0.0) - C_he_u)[:, com_idx] @ W_common,
            "Pooled+old_genewise": (np.maximum(det_Qs["Pooled+old_genewise"], 0.0) - C_he_u)[:, com_idx] @ W_common,
            "Pooled+unified": (np.maximum(det_Qs["Pooled+unified"], 0.0) - C_he_u)[:, com_idx] @ W_common,
            "5mod_Mean:raw": ens5_prog_com_cref["raw"],
            "5mod_Mean:zero": ens5_prog_com_cref["zero"],
            "5mod_Mean:const": ens5_prog_com_cref["const"],
            "5mod_Mean:old_genewise": ens5_prog_com_cref["old_genewise"],
            "5mod_Mean:unified": ens5_prog_com_cref["unified"],
        }
        tr_p_present = {p_ids[int(pc_v)]: int(pc_v) for pc_v in np.unique(pcd_tr)}
        for id_name in fold_ids:
            m_id = cid_he_u == id_name
            for pc_v in np.unique(pcd_he[m_id]):
                p_str = p_ids[int(pc_v)]
                if p_str not in tr_p_present:
                    continue
                rr = np.flatnonzero(m_id & (pcd_he == pc_v))
                if len(rr) >= 2:
                    hA, hB = rr[0::2], rr[1::2]
                    r_tr_c = r_C_com[int(pc_v)]
                    rec_sp = {
                        "fold": fold, "identity": id_name, "p_id": p_str, "n_lib_reps": len(rr),
                        "yA_ccent": np.average(he_meas_com_cref[hA], axis=0, weights=wt_he[hA]) - r_tr_c,
                        "yB_ccent": np.average(he_meas_com_cref[hB], axis=0, weights=wt_he[hB]) - r_tr_c,
                    }
                    for an, amat_c in arm_com_cref.items():
                        rec_sp[f"xA_ccent__{an}"] = np.average(amat_c[hA], axis=0, weights=wt_he[hA]) - r_tr_c
                        rec_sp[f"xB_ccent__{an}"] = np.average(amat_c[hB], axis=0, weights=wt_he[hB]) - r_tr_c
                    stitch_split_records.append(rec_sp)

    assert len(all_identities_seen) == 10 and len(set(all_identities_seen)) == 10, f"Expected 10 disjoint identities, got {all_identities_seen}"
    ID10 = sorted(all_identities_seen)

    pd.DataFrame(ufit_rows).to_csv(res_dir / "p2a_gse306429_ufit_hyperparams.csv", index=False)
    df_poff = pd.DataFrame(pure_off_ctx_rows)
    df_poff.to_csv(res_dir / "p2a_gse306429_pure_offset_per_context.csv", index=False)
    pd.DataFrame(fit_9m_rows).to_csv(res_dir / "p2a_gse306429_9metric_per_fit.csv", index=False)
    pd.DataFrame(growth_rows).to_csv(res_dir / "p2a_gse306429_growth_transfer.csv", index=False)

    # Summarize Pure Context-Offset MSE across: official_3fold_context_equal, context140_weighted,
    # 10_identity_equal (plus context-multiplicity-weighted cluster sign-flip & replicated >=5 / >=10-context identity strata),
    # F1_PAD, and F1_non_PAD!
    rng_gse = np.random.default_rng(BOOT_GSE_SEED)
    K10 = np.stack([np.bincount(p, minlength=10) for p in rng_gse.integers(0, 10, size=(BOOT_GSE_B, 10))]).astype(np.float64)

    sub_z = df_poff[df_poff["arm"] == "zero"]
    id_n_ctx = np.array([int(np.sum(sub_z["identity"] == idn)) for idn in ID10], dtype=np.int64)
    assert int(id_n_ctx.sum()) == 140
    mask_ge5 = id_n_ctx >= 5
    mask_ge10 = id_n_ctx >= 10

    poff_sum_rows = []
    id_bio_by_arm = {}
    id_anc_by_arm = {}
    for oa in OFF_ARMS:
        sub = df_poff[df_poff["arm"] == oa]
        # 3-fold context-equal mean
        f_bio = [float(np.average(sub[sub.fold == f]["bio_offset_mse"], weights=sub[sub.fold == f]["ctx_weight"])) for f in FOLDS]
        f_anc = [float(np.average(sub[sub.fold == f]["anchor_common_mse"], weights=sub[sub.fold == f]["ctx_weight"])) for f in FOLDS]
        # 10-identity per-identity context-equal means
        i_bio = np.array([float(np.average(sub[sub.identity == idn]["bio_offset_mse"], weights=sub[sub.identity == idn]["ctx_weight"])) for idn in ID10])
        i_anc = np.array([float(np.average(sub[sub.identity == idn]["anchor_common_mse"], weights=sub[sub.identity == idn]["ctx_weight"])) for idn in ID10])
        id_bio_by_arm[oa] = i_bio
        id_anc_by_arm[oa] = i_anc
        # F1 PAD vs non-PAD
        s_pad = sub[(sub.fold == "F1") & (sub.is_PAD)]
        s_npad = sub[(sub.fold == "F1") & (~sub.is_PAD)]
        poff_sum_rows.append({
            "arm": oa,
            "official_3fold_bio_offset_mse": float(np.mean(f_bio)),
            "official_3fold_anchor_common_mse": float(np.mean(f_anc)),
            "context140_weighted_bio_offset_mse": float(np.average(i_bio, weights=id_n_ctx)),
            "context140_weighted_anchor_common_mse": float(np.average(i_anc, weights=id_n_ctx)),
            "identity10_equal_bio_offset_mse": float(i_bio.mean()),
            "identity10_equal_anchor_common_mse": float(i_anc.mean()),
            "replicated_ge5ctx_9id_bio_offset_mse": float(i_bio[mask_ge5].mean()),
            "replicated_ge10ctx_7id_bio_offset_mse": float(i_bio[mask_ge10].mean()),
            "F1_PAD_bio_offset_mse": float(np.average(s_pad["bio_offset_mse"], weights=s_pad["ctx_weight"])),
            "F1_nonPAD_bio_offset_mse": float(np.average(s_npad["bio_offset_mse"], weights=s_npad["ctx_weight"])),
            "F1_PAD_anchor_common_mse": float(np.average(s_pad["anchor_common_mse"], weights=s_pad["ctx_weight"])),
            "F1_nonPAD_anchor_common_mse": float(np.average(s_npad["anchor_common_mse"], weights=s_npad["ctx_weight"])),
        })
    df_poff_sum = pd.DataFrame(poff_sum_rows)
    # Add exact sign-flip p-values (equal-weighted 10-id, context-weighted 10-id cluster, >=5-ctx 9-id, >=10-ctx 7-id) for unified vs zero, const, old_genewise!
    for ref_oa in ("zero", "const", "old_genewise"):
        d10 = id_bio_by_arm["unified"] - id_bio_by_arm[ref_oa]
        da10 = id_anc_by_arm["unified"] - id_anc_by_arm[ref_oa]
        b10 = (K10 @ d10) / 10.0
        b10_cw = (K10 @ (id_n_ctx * d10)) / np.maximum(K10 @ id_n_ctx.astype(np.float64), 1.0)
        df_poff_sum.loc[df_poff_sum["arm"] == "unified", f"delta_bio_vs_{ref_oa}_id10"] = float(d10.mean())
        df_poff_sum.loc[df_poff_sum["arm"] == "unified", f"delta_bio_vs_{ref_oa}_ci95_lo"] = float(np.quantile(b10, 0.025))
        df_poff_sum.loc[df_poff_sum["arm"] == "unified", f"delta_bio_vs_{ref_oa}_ci95_hi"] = float(np.quantile(b10, 0.975))
        df_poff_sum.loc[df_poff_sum["arm"] == "unified", f"signflip_p_bio_vs_{ref_oa}"] = exact_signflip_pvalue_10(d10)
        df_poff_sum.loc[df_poff_sum["arm"] == "unified", f"identities_improved_vs_{ref_oa}_of_10"] = int(np.sum(d10 < 0.0))
        df_poff_sum.loc[df_poff_sum["arm"] == "unified", f"delta_bio_ctx_weighted_vs_{ref_oa}"] = float(np.average(d10, weights=id_n_ctx))
        df_poff_sum.loc[df_poff_sum["arm"] == "unified", f"delta_bio_ctx_weighted_vs_{ref_oa}_ci95_lo"] = float(np.quantile(b10_cw, 0.025))
        df_poff_sum.loc[df_poff_sum["arm"] == "unified", f"delta_bio_ctx_weighted_vs_{ref_oa}_ci95_hi"] = float(np.quantile(b10_cw, 0.975))
        df_poff_sum.loc[df_poff_sum["arm"] == "unified", f"signflip_p_bio_ctx_weighted_vs_{ref_oa}"] = exact_signflip_pvalue(d10, weights=id_n_ctx)
        df_poff_sum.loc[df_poff_sum["arm"] == "unified", f"signflip_p_anc_ctx_weighted_vs_{ref_oa}"] = exact_signflip_pvalue(da10, weights=id_n_ctx)
        df_poff_sum.loc[df_poff_sum["arm"] == "unified", f"identities_improved_ge5ctx_vs_{ref_oa}_of_9"] = int(np.sum(d10[mask_ge5] < 0.0))
        df_poff_sum.loc[df_poff_sum["arm"] == "unified", f"signflip_p_bio_ge5ctx_vs_{ref_oa}"] = exact_signflip_pvalue(d10[mask_ge5])
        df_poff_sum.loc[df_poff_sum["arm"] == "unified", f"identities_improved_ge10ctx_vs_{ref_oa}_of_7"] = int(np.sum(d10[mask_ge10] < 0.0))
        df_poff_sum.loc[df_poff_sum["arm"] == "unified", f"signflip_p_bio_ge10ctx_vs_{ref_oa}"] = exact_signflip_pvalue(d10[mask_ge10])
    df_poff_sum.to_csv(res_dir / "p2a_gse306429_pure_offset_mse.csv", index=False)

    # Summarize 9-metrics + Common/Contrast MSE under BOTH official 3-fold context-equal AND 10-identity equal weighting!
    ALL_M_COLS = list(METRICS_9) + ["mse_common", "mse_contrast"]
    sum_9m_rows = []
    del_9m_rows = []

    for trk_name in ("Track1A_Mean_5models", "Track1B_Mean_6models_1012", "Track2_Cells_3models"):
        trk_specs = sorted([spec for (t, spec) in id_store if t == trk_name])
        anch_3f = float(np.mean([fold_pt_store[(trk_name, "Pooled_baseline", f)]["mse"] for f in FOLDS]))
        anch_10_vec = np.array([id_store[(trk_name, "Pooled_baseline")][idn]["mse"][0] / id_store[(trk_name, "Pooled_baseline")][idn]["mse"][1] for idn in ID10])
        anch_10 = float(anch_10_vec.mean())

        id_vecs: dict[tuple[str, str], np.ndarray] = {}
        f3_vals: dict[tuple[str, str], float] = {}

        for spec in trk_specs:
            r_3f = {"track": trk_name, "weighting": "official_3fold_context_equal", "arm_spec": spec}
            r_10 = {"track": trk_name, "weighting": "identity10_equal", "arm_spec": spec}
            r_pad = {"track": trk_name, "weighting": "F1_PAD_only", "arm_spec": spec}
            r_npad = {"track": trk_name, "weighting": "F1_nonPAD_3identities", "arm_spec": spec}
            for m in ALL_M_COLS:
                v3 = float(np.mean([fold_pt_store[(trk_name, spec, f)][m] for f in FOLDS]))
                f3_vals[(spec, m)] = v3
                r_3f[m] = v3

                vec10 = np.array([id_store[(trk_name, spec)][idn][m][0] / id_store[(trk_name, spec)][idn][m][1] for idn in ID10], dtype=np.float64)
                id_vecs[(spec, m)] = vec10
                b10 = (K10 @ vec10) / 10.0
                r_10[m] = float(vec10.mean())
                r_10[f"{m}_ci95_lo"] = float(np.quantile(b10, 0.025))
                r_10[f"{m}_ci95_hi"] = float(np.quantile(b10, 0.975))

                # F1 PAD vs F1 non-PAD (A549, CD8+, PC3)
                r_pad[m] = float(vec10[ID10.index("PAD")])
                np_nums = sum(id_store[(trk_name, spec)][idn][m][0] for idn in ("A549", "CD8+", "PC3"))
                np_dens = sum(id_store[(trk_name, spec)][idn][m][1] for idn in ("A549", "CD8+", "PC3"))
                r_npad[m] = float(np_nums / np_dens)

            r_3f["mse_pct_anchor"] = 100.0 * r_3f["mse"] / anch_3f
            r_10["mse_pct_anchor"] = 100.0 * r_10["mse"] / anch_10
            r_pad["mse_pct_anchor"] = 100.0 * r_pad["mse"] / float(anch_10_vec[ID10.index("PAD")])
            np_a = sum(id_store[(trk_name, "Pooled_baseline")][idn]["mse"][0] for idn in ("A549", "CD8+", "PC3")) / sum(id_store[(trk_name, "Pooled_baseline")][idn]["mse"][1] for idn in ("A549", "CD8+", "PC3"))
            r_npad["mse_pct_anchor"] = 100.0 * r_npad["mse"] / float(np_a)
            sum_9m_rows.extend([r_3f, r_10, r_pad, r_npad])

        # Key paired contrasts with exact 2^10 = 1,024 sign-flip p-values & B=10,000 identity bootstrap 95% CIs!
        g_prefix = "5mod_mean" if "5models" in trk_name else ("6mod_mean" if "6models" in trk_name else "3mod_mean")
        m_list = MODELS_5_FULL if "5models" in trk_name else (MODELS_6_ALL if "6models" in trk_name else MODELS_3_BUILT)
        pairs = [
            (f"{g_prefix}:unified", f"{g_prefix}:raw"),
            (f"{g_prefix}:unified", f"{g_prefix}:old_genewise"),
            (f"{g_prefix}:unified", f"{g_prefix}:zero"),
            (f"{g_prefix}:unified", f"{g_prefix}:const"),
            (f"{g_prefix}:unified", "Pooled+unified"),
            ("Pooled+unified", "Pooled_baseline"),
            ("Pooled+unified", "Pooled+old_genewise"),
        ] + [(f"{m}:unified", f"{m}:raw") for m in m_list] + [(f"{m}:unified", f"{m}:old_genewise") for m in m_list] + [(f"{m}:unified", "Pooled+unified") for m in m_list]

        for a1, a2 in pairs:
            if (a1, "mse") not in id_vecs or (a2, "mse") not in id_vecs:
                continue
            for m in ALL_M_COLS:
                d_3f = f3_vals[(a1, m)] - f3_vals[(a2, m)]
                d10 = id_vecs[(a1, m)] - id_vecs[(a2, m)]
                b10 = (K10 @ d10) / 10.0
                lo, hi = float(np.quantile(b10, 0.025)), float(np.quantile(b10, 0.975))
                p_sf = exact_signflip_pvalue_10(d10)
                p_sf_cw = exact_signflip_pvalue(d10, weights=id_n_ctx)
                p_sf_ge10 = exact_signflip_pvalue(d10[mask_ge10])
                better_cnt = int(np.sum(d10 < 0.0)) if "mse" in m else int(np.sum(d10 > 0.0))
                better_ge10 = int(np.sum(d10[mask_ge10] < 0.0)) if "mse" in m else int(np.sum(d10[mask_ge10] > 0.0))
                del_9m_rows.append({
                    "track": trk_name, "contrast": f"{a1} - {a2}", "arm_1": a1, "arm_2": a2, "metric": m,
                    "delta_official_3fold": d_3f,
                    "delta_official_pp_anchor": 100.0 * d_3f / anch_3f if "mse" in m else np.nan,
                    "delta_identity10_equal": float(d10.mean()),
                    "delta_id10_pp_anchor": 100.0 * float(d10.mean()) / anch_10 if "mse" in m else np.nan,
                    "id10_ci95_lo": lo, "id10_ci95_hi": hi,
                    "id10_ci95_excludes_0": bool(lo > 0.0 or hi < 0.0),
                    "exact_signflip_p_2sided": p_sf,
                    "exact_signflip_p_ctx_weighted_2sided": p_sf_cw,
                    "exact_signflip_p_ge10ctx_7id_2sided": p_sf_ge10,
                    "identities_improved_of_10": better_cnt,
                    "identities_improved_ge10ctx_of_7": better_ge10,
                })

    pd.DataFrame(sum_9m_rows).to_csv(res_dir / "p2a_gse306429_9metric_summary.csv", index=False)
    pd.DataFrame(del_9m_rows).to_csv(res_dir / "p2a_gse306429_9metric_paired_deltas.csv", index=False)

    # Summarize canonical within-fold Hallmark biological rankings & cross-library split magnitude recovery!
    hm_gse_rows = []
    S_wf_cr = float(np.sum(wf_xlib_cr)) if wf_xlib_cr else np.nan
    S_wf_vm = float(np.sum(wf_xlib_vm)) if wf_xlib_vm else np.nan
    n_wf_xlib_mag = int(sum(len(v) for v in wf_xlib_cr))

    for eval_mode, rho_dict, attach_wf_mag in (
        ("within_fold_across_contexts_ge6", wf_ctx_rhos, False),
        ("within_fold_across_identities_ge3", wf_id_rhos, False),
        ("within_fold_cross_library_split_ge3", wf_xlib_rhos, True),
    ):
        for a in PROG_ARMS_GSE:
            rv = np.array(rho_dict[a], dtype=np.float64)
            fin = rv[np.isfinite(rv)]
            rec_h = {
                "evaluation_mode": eval_mode,
                "n_drug_program_entries": len(fin),
                "arm": a,
                "n_finite_rho": len(fin),
                "mean_spearman_rho": float(np.mean(fin)) if len(fin) else np.nan,
                "pct_rho_gt_0": 100.0 * float(np.mean(fin > 0.0)) if len(fin) else np.nan,
                "pct_rho_lt_0": 100.0 * float(np.mean(fin < 0.0)) if len(fin) else np.nan,
            }
            if attach_wf_mag and wf_xlib_cr and S_wf_cr > 1e-9:
                S_cp = float(np.sum(wf_xlib_cp[a]))
                S_vp = float(np.sum(wf_xlib_vp[a]))
                rec_h["n_split_mag_entries"] = n_wf_xlib_mag
                rec_h["beta_lib_rep"] = S_wf_cr / S_wf_vm
                rec_h["kappa_emp_nat"] = S_cp / S_wf_cr
                rec_h["b_emp_nat"] = float(np.sqrt(max(S_vp, 0.0) / S_wf_cr))
                rec_h["q_bio_ens_nat"] = (2.0 * S_cp - S_vp) / S_wf_cr
            hm_gse_rows.append(rec_h)

    # Also summarize cohort-wide multi-identity (>= 5 split-eligible identities) C_q-referenced split-library magnitude recovery!
    df_sp_all = pd.DataFrame(stitch_split_records)
    if len(df_sp_all) > 0:
        c_rep_10, v_meas_10 = [], []
        cp_10 = {a: [] for a in PROG_ARMS_GSE}
        vp_10 = {a: [] for a in PROG_ARMS_GSE}
        n_mag_10 = 0
        for p_str, df_p in df_sp_all.groupby("p_id"):
            if len(df_p) >= 5:
                yA = np.stack(df_p["yA_ccent"].to_list(), axis=0)
                yB = np.stack(df_p["yB_ccent"].to_list(), axis=0)
                yA = yA - yA.mean(axis=0, keepdims=True)
                yB = yB - yB.mean(axis=0, keepdims=True)
                nd = len(df_p) - 1
                c_rep_10.append(np.sum(yA * yB, axis=0) / nd)
                v_meas_10.append(0.5 * (np.sum(yA * yA, axis=0) + np.sum(yB * yB, axis=0)) / nd)
                n_mag_10 += len(common_hnames)
                for a in PROG_ARMS_GSE:
                    xA = np.stack(df_p[f"xA_ccent__{a}"].to_list(), axis=0)
                    xB = np.stack(df_p[f"xB_ccent__{a}"].to_list(), axis=0)
                    xA = xA - xA.mean(axis=0, keepdims=True)
                    xB = xB - xB.mean(axis=0, keepdims=True)
                    cp_10[a].append(0.5 * (np.sum(xA * yB, axis=0) + np.sum(xB * yA, axis=0)) / nd)
                    vp_10[a].append(0.5 * (np.sum(xA * xA, axis=0) + np.sum(xB * xB, axis=0)) / nd)
        if c_rep_10:
            S_cr10 = float(np.sum(c_rep_10))
            S_vm10 = float(np.sum(v_meas_10))
            for a in PROG_ARMS_GSE:
                S_cp = float(np.sum(cp_10[a]))
                S_vp = float(np.sum(vp_10[a]))
                hm_gse_rows.append({
                    "evaluation_mode": "cohort_multi_identity_split_library_magnitude_ge5",
                    "n_drug_program_entries": n_mag_10,
                    "arm": a,
                    "n_finite_rho": 0,
                    "mean_spearman_rho": np.nan,
                    "pct_rho_gt_0": np.nan,
                    "pct_rho_lt_0": np.nan,
                    "n_split_mag_entries": n_mag_10,
                    "beta_lib_rep": S_cr10 / S_vm10,
                    "kappa_emp_nat": S_cp / S_cr10,
                    "b_emp_nat": float(np.sqrt(max(S_vp, 0.0) / S_cr10)),
                    "q_bio_ens_nat": (2.0 * S_cp - S_vp) / S_cr10,
                })

    pd.DataFrame(hm_gse_rows).to_csv(res_dir / "p2a_gse306429_hallmark_rankings_and_magnitude.csv", index=False)
    checks["gse306429_upstream_80_sha256_verified"] = True
    checks["gse306429_10_identities_partition_verified"] = ID10
    print(f"[Part 2A GSE306429] Complete in {time.monotonic()-t0:.1f}s", flush=True)


# ==============================================================================
# PART 2B: MIX-SEQ 24-HOUR CHEMICAL SCREEN (McFarland et al., Nat Commun 2020; 160 Cell Lines)
# ==============================================================================
def seurat_v3_vst_hvg_indices(X_counts_csr: sp.csr_matrix, n_top: int = 2000) -> np.ndarray:
    """Training-control-only Seurat-v3 style VST highly variable gene selection on raw UMI counts.
    Fits polynomial trend log10(var) ~ poly(log10(mean), deg=2) on expressed genes, standardizes counts
    with clip sqrt(N_cells), and selects top `n_top` genes — zero test-cell exposure!"""
    N, G = X_counts_csr.shape
    mu = np.asarray(X_counts_csr.mean(axis=0)).ravel().astype(np.float64)
    # Var = (sum(x^2) - N*mu^2) / (N - 1)
    sq_sum = np.asarray(X_counts_csr.power(2).sum(axis=0)).ravel().astype(np.float64)
    var = np.maximum((sq_sum - N * mu * mu) / max(N - 1, 1), 0.0)

    # Require gene detected in >= max(10, 0.5% of training control cells) and var > 0
    min_cells = max(10, int(0.005 * N))
    nnz_col = np.bincount(X_counts_csr.indices, minlength=G)
    ok = (nnz_col >= min_cells) & (mu > 1e-8) & (var > 1e-10)
    ok_idx = np.flatnonzero(ok)
    assert len(ok_idx) >= n_top, f"Only {len(ok_idx)} expressed genes >= min_cells={min_cells}"

    lx = np.log10(mu[ok_idx])
    ly = np.log10(var[ok_idx])
    coef = np.polyfit(lx, ly, deg=2)
    exp_std_all = np.zeros(G, dtype=np.float64)
    exp_std_all[ok_idx] = np.power(10.0, 0.5 * np.polyval(coef, lx))

    # Clipped standardized variance across ok_idx (exact algebraic evaluation on sparse CSR!)
    clip_lim = np.sqrt(float(N))
    vst_var = np.full(G, -1.0, dtype=np.float64)
    X_csc = X_counts_csr[:, ok_idx].tocsc()
    for pos, gi in enumerate(ok_idx):
        s_g = exp_std_all[gi]
        if s_g <= 1e-12:
            continue
        m_g = mu[gi]
        vals = X_csc.data[X_csc.indptr[pos]:X_csc.indptr[pos + 1]].astype(np.float64)
        n_nz = len(vals)
        n_z = N - n_nz
        z_nz = np.clip((vals - m_g) / s_g, -clip_lim, clip_lim)
        z_0 = max(-m_g / s_g, -clip_lim)
        s1 = float(np.sum(z_nz)) + n_z * z_0
        s2 = float(np.sum(z_nz * z_nz)) + n_z * (z_0 * z_0)
        vst_var[gi] = (s2 - (s1 * s1) / N) / max(N - 1, 1)

    top_idx = np.argsort(-vst_var, kind="mergesort")[:n_top]
    return np.sort(top_idx)


def run_mixseq_external(res_dir: Path, checks: dict) -> None:
    t0 = time.monotonic()
    print("\n=== [Part 2B] MIX-seq 24h Chemical Screen Frozen Validation (McFarland et al. 2020) ===", flush=True)

    # Record complete local machine dataset audit receipt first
    audit_rows = [
        {"dataset": "GSE306429 (DeMeo et al., Science 2025)", "status": "INCLUDED_PRIMARY_PART_2A", "n_contexts": 140, "n_biological_groups": 10, "reason": "Complete 3-fold zero-cell holdout + 54/54 Mean & 26/27 Cells trained fits; zero unified-estimator development contact"},
        {"dataset": "MIX-seq 24h drug screen (McFarland et al., Nat Commun 2020)", "status": "INCLUDED_SECONDARY_PART_2B", "n_contexts": 200, "n_biological_groups": 160, "reason": "Complete SHA-256-verified raw count matrix on local disk across 4 matched 24h experimental pools, 13 oncology drugs, 160 solid-tumor cell lines (0 CML lines); tests frozen model-free unified estimator in small-control-pool regime"},
        {"dataset": "AissaBenevolenskaya2021.h5ad (scPerturb v1.3)", "status": "EXCLUDED_SINGLE_CONTEXT", "n_contexts": 1, "n_biological_groups": 1, "reason": "Contains only 1 biological background (PC9_xenograft 72h); cross-context zero-cell holdout undefined"},
        {"dataset": "GSE206741 (sci-Plex drug-combination matrix)", "status": "EXCLUDED_SINGLE_CONTEXT", "n_contexts": 1, "n_biological_groups": 1, "reason": "Contains only 1 cell line (A549 / sciPlex_theis); cross-cell-line holdout undefined"},
        {"dataset": "OP3 / GSE279945, sciPlex3, Feng iPSC, Zhu/Dann CD4 (dataset-readiness-20261006)", "status": "EXCLUDED_NO_LOCAL_TREATED_COUNTS", "n_contexts": 0, "n_biological_groups": 0, "reason": "Only observation metadata or 1-donor control pilot downloaded locally during Oct 6 readiness audit; treated count matrices not present on disk"},
    ]
    pd.DataFrame(audit_rows).to_csv(res_dir / "p2_local_dataset_audit.csv", index=False)

    got_sha = sha256_file(MIXSEQ_H5AD)
    assert got_sha == MIXSEQ_EXPECTED_SHA256, f"MIX-seq SHA-256 mismatch: {got_sha}"

    import anndata as ad
    adata = ad.read_h5ad(MIXSEQ_H5AD)
    obs = adata.obs.copy()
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
    # Confirm zero CML/leukemia lines
    assert not any(any(x in cl.upper() for x in ("K562", "KU812", "KCL22", "LAMA84", "MEG01", "BV173", "EM2", "JURL")) for cl in sub["cell_line_str"].unique())

    # Full-matrix raw counts for the 86,907 24h cells & exact full-assay per-cell CP10K + log1p!
    X_raw_24 = adata.X[idx_24].tocsr()
    all_genes = adata.var_names.astype(str).to_numpy()
    del adata
    trim_mem()

    full_depths = np.asarray(X_raw_24.sum(axis=1)).ravel().astype(np.float64)
    assert np.all(full_depths > 0.0)
    # Precompute log1p(1e4 * x_ig / d_i) in sparse CSR once!
    X_log = X_raw_24.astype(np.float64, copy=True)
    row_nnz = np.diff(X_log.indptr)
    X_log.data = np.log1p(1e4 * X_log.data / np.repeat(full_depths, row_nnz))

    hsets = load_hallmark_sets()
    ufit_mix_rows = []
    off_mix_rows = []
    m9_mix_rows = []
    del_mix_rows = []
    hm_mix_rows = []
    fp_diag_rows = []

    for regime_name, min_ctrl, min_trt in (
        ("Primary_minCtrl20_minTrt5", 20, 5),
        ("Sensitivity_minCtrl40_minTrt10", 40, 10),
    ):
        ctrl_df = sub[sub["p"] == "control"]
        ctrl_groups = ctrl_df.groupby(["stratum", "cell_line_str"], observed=True)["row_pos"].apply(np.array)
        ok_ctx_map = {k: v for k, v in ctrl_groups.items() if len(v) >= min_ctrl}

        trt_df = sub[sub["p"] != "control"]
        trt_groups = trt_df.groupby(["stratum", "cell_line_str", "p"], observed=True)["row_pos"].apply(np.array)
        ok_trt_map = {k: v for k, v in trt_groups.items() if (k[0], k[1]) in ok_ctx_map and len(v) >= min_trt}
        # Restrict ok_ctx_map to contexts with >= 1 qualifying treated unit
        active_ctxs = sorted({(s, c) for (s, c, _) in ok_trt_map})
        ok_ctx_map = {k: ok_ctx_map[k] for k in active_ctxs}
        uniq_lines = sorted({c for (_, c) in active_ctxs})

        # Deterministic 50/50 split of each context's DMSO cells into disjoint S_q (input) and C_q (reference)!
        rng_split = np.random.default_rng(20261219)
        ctx_S_rows, ctx_C_rows = {}, {}
        for k in active_ctxs:
            r_arr = np.sort(ok_ctx_map[k])
            perm = rng_split.permutation(len(r_arr))
            half = len(r_arr) // 2
            ctx_S_rows[k] = np.sort(r_arr[perm[:half]])
            ctx_C_rows[k] = np.sort(r_arr[perm[half:]])

        # Deterministic 3-fold zero-cell-line CV stratified by cell-line stratum-membership pattern!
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

        # Verify ZERO cell-line overlap across F1, F2, F3!
        for i1 in range(3):
            for i2 in range(i1 + 1, 3):
                s1 = {cl for cl, f in line_fold.items() if f == fold_names[i1]}
                s2 = {cl for cl, f in line_fold.items() if f == fold_names[i2]}
                assert len(s1 & s2) == 0

        MIX_ARMS = ("no_change", "Pooled_baseline", "Pooled+const", "Pooled+old_genewise", "Pooled+BS_U1_genewise", "Pooled+unified")
        NON_CREF_METRICS = ("mse", "mse_common", "mse_contrast", "weighted_r2", "weighted_r2_contrast")
        FP_DIAG_ARMS = ("Pooled_baseline", "Pooled+old_genewise", "Pooled+unified")
        per_line_9m: dict[str, dict[str, tuple[float, float]]] = {a: {} for a in MIX_ARMS}
        per_line_fp_testonly: dict[str, dict[str, tuple[float, float]]] = {a: {} for a in FP_DIAG_ARMS}
        per_line_fp_direct: dict[str, dict[str, tuple[float, float]]] = {a: {} for a in FP_DIAG_ARMS}
        per_line_off_bio: dict[str, dict[str, tuple[float, float]]] = {a: {} for a in ("zero", "const", "old_genewise", "BS_U1_genewise", "unified")}
        per_line_off_anc: dict[str, dict[str, tuple[float, float]]] = {a: {} for a in ("zero", "const", "old_genewise", "BS_U1_genewise", "unified")}

        hm_rhos = {a: [] for a in ("Pooled_baseline", "Pooled+const", "Pooled+old_genewise", "Pooled+unified")}
        hm_c_sp, hm_v_ref = [], []
        hm_cp = {a: [] for a in ("Pooled_baseline", "Pooled+const", "Pooled+old_genewise", "Pooled+unified")}
        hm_vp = {a: [] for a in ("Pooled_baseline", "Pooled+const", "Pooled+old_genewise", "Pooled+unified")}

        for fold in fold_names:
            tr_ctxs = [k for k in active_ctxs if line_fold[k[1]] != fold]
            te_ctxs = [k for k in active_ctxs if line_fold[k[1]] == fold]
            # Training-only Seurat-v3 VST 2,000 HVGs on ALL training-fold DMSO control cells!
            tr_ctrl_rows = np.sort(np.concatenate([ok_ctx_map[k] for k in tr_ctxs]))
            hvg_idx = seurat_v3_vst_hvg_indices(X_raw_24[tr_ctrl_rows], n_top=2000)
            panel_genes = all_genes[hvg_idx]
            X_panel = X_log[:, hvg_idx].tocsr()

            def mean_rows(r_idx: np.ndarray) -> np.ndarray:
                return np.asarray(X_panel[r_idx].mean(axis=0)).ravel().astype(np.float64)

            X_tr = np.stack([mean_rows(ctx_S_rows[k]) for k in tr_ctxs], axis=0)
            C_tr_map = {i: mean_rows(ctx_C_rows[k]) for i, k in enumerate(tr_ctxs)}
            X_te = np.stack([mean_rows(ctx_S_rows[k]) for k in te_ctxs], axis=0)
            C_te = np.stack([mean_rows(ctx_C_rows[k]) for k in te_ctxs], axis=0)

            groups_tr = np.array([k[1] for k in tr_ctxs])
            strata_tr = np.array([k[0] for k in tr_ctxs])
            groups_te = np.array([k[1] for k in te_ctxs])
            strata_te = np.array([k[0] for k in te_ctxs])

            # Build training & held-out treated units; perturbation code is `(stratum, drug)` so pool-specific chemistry/dose baselines are exact!
            tr_u_keys = sorted([k for k in ok_trt_map if line_fold[k[1]] != fold])
            te_u_keys = sorted([k for k in ok_trt_map if line_fold[k[1]] == fold])
            sp_all = sorted({(k[0], k[2]) for k in tr_u_keys} | {(k[0], k[2]) for k in te_u_keys})
            sp_to_code = {sp_k: i for i, sp_k in enumerate(sp_all)}

            tr_ctx_i = {k: i for i, k in enumerate(tr_ctxs)}
            te_ctx_i = {k: i for i, k in enumerate(te_ctxs)}

            T_tr = np.stack([mean_rows(ok_trt_map[k]) for k in tr_u_keys], axis=0)
            par_tr = np.array([tr_ctx_i[(k[0], k[1])] for k in tr_u_keys], dtype=np.int64)
            pcd_tr = np.array([sp_to_code[(k[0], k[2])] for k in tr_u_keys], dtype=np.int64)
            cnt_tr_ctx = np.bincount(par_tr, minlength=len(tr_ctxs))
            wt_tr = 1.0 / cnt_tr_ctx[par_tr].astype(np.float64)

            T_te = np.stack([mean_rows(ok_trt_map[k]) for k in te_u_keys], axis=0)
            ui_te = np.array([te_ctx_i[(k[0], k[1])] for k in te_u_keys], dtype=np.int64)
            pcd_te = np.array([sp_to_code[(k[0], k[2])] for k in te_u_keys], dtype=np.int64)
            cnt_te_ctx = np.bincount(ui_te, minlength=len(te_ctxs))
            wt_te = 1.0 / cnt_te_ctx[ui_te].astype(np.float64)

            # Stratum-drug mean response r_input (referenced to disjoint S_q) & r_C (referenced to disjoint C_q)
            n_sp = len(sp_all)
            Y_tr, r_C = UO.compute_context_offsets(T_tr, par_tr, pcd_tr, C_tr_map, np.arange(len(tr_ctxs), dtype=np.int64), weights=wt_tr)
            _, r_S = UO.compute_context_offsets(T_tr, par_tr, pcd_tr, {i: X_tr[i] for i in range(len(tr_ctxs))}, np.arange(len(tr_ctxs), dtype=np.int64), weights=wt_tr)

            refit_hook = UO.make_refit_offset_hook(T_tr, par_tr, pcd_tr, C_tr_map, np.arange(len(tr_ctxs), dtype=np.int64), groups_tr, weights=wt_tr)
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
            assert float(np.max(np.abs(preds_bs["U3_shrink0_u1gl_unstd"] - off_uni))) <= 1e-12

            ufit_mix_rows.append({
                "regime": regime_name, "fold": fold,
                "n_train_ctx": ufit.n_train_ctx, "n_groups_train": ufit.n_groups,
                "n_heldout_ctx": len(te_ctxs), "n_heldout_lines": len(set(groups_te)),
                "n_heldout_units": len(te_u_keys),
                "lam_gene": ufit.lam_gene, "lam_global": ufit.lam_global,
                "w_const": ufit.weights[0], "w_gene": ufit.weights[1], "w_global": ufit.weights[2],
                "oof_mse": ufit.oof_mse,
            })

            offs_te = {
                "zero": np.zeros_like(off_uni),
                "const": preds_bs["const"],
                "old_genewise": preds_nob["U1_genewise"],
                "BS_U1_genewise": preds_bs["U1_genewise"],
                "unified": off_uni,
            }

            b_te_u = X_te[ui_te]
            C_te_u = C_te[ui_te]
            A0_te = b_te_u + r_S[pcd_te]
            w_ctx_te = np.bincount(ui_te, weights=wt_te, minlength=len(te_ctxs))
            o_te = np.empty_like(off_uni)
            m_te = np.empty_like(off_uni)
            for ci in range(len(te_ctxs)):
                rr = np.flatnonzero(ui_te == ci)
                o_te[ci] = np.average(T_te[rr] - C_te_u[rr] - r_C[pcd_te[rr]], axis=0, weights=wt_te[rr])
                m_te[ci] = np.average(T_te[rr] - A0_te[rr], axis=0, weights=wt_te[rr])

            for oa, arr in offs_te.items():
                sq_b = np.mean((arr - o_te) ** 2, axis=1)
                sq_a = np.mean((arr - m_te) ** 2, axis=1)
                for cl_u in sorted(set(groups_te)):
                    mc = groups_te == cl_u
                    per_line_off_bio[oa][cl_u] = (float(np.sum(w_ctx_te[mc] * sq_b[mc])), float(np.sum(w_ctx_te[mc])))
                    per_line_off_anc[oa][cl_u] = (float(np.sum(w_ctx_te[mc] * sq_a[mc])), float(np.sum(w_ctx_te[mc])))

            # Score 9-metrics + Common/Contrast MSE per unique held-out cell line!
            ctx_labels_te = np.array([f"{k[0]}|{k[1]}" for k in te_u_keys])
            line_labels_te = np.array([k[1] for k in te_u_keys])
            r_bar_s = r_S[np.unique(pcd_tr)].mean(axis=0)
            u_obj = {"truth": T_te, "weight": wt_te, "context": ctx_labels_te, "p_code": pcd_te}
            ref_obj = build_ref_dict(T_te, wt_te, ctx_labels_te, pcd_te, C_te_u, r_bar_s, line_labels_te)
            tc_obj = FM.prepare_truth_cache(T_te, ref_obj, u=u_obj)

            Qs_mix = {
                "no_change": b_te_u,
                "Pooled_baseline": A0_te,
                "Pooled+const": A0_te + offs_te["const"][ui_te],
                "Pooled+old_genewise": A0_te + offs_te["old_genewise"][ui_te],
                "Pooled+BS_U1_genewise": A0_te + offs_te["BS_U1_genewise"][ui_te],
                "Pooled+unified": A0_te + offs_te["unified"][ui_te],
            }
            for an, Q_m in Qs_mix.items():
                pg_m = per_group_scores(Q_m, u_obj, ref_obj, tc_obj)
                for li, cl_name in enumerate(ref_obj["names"]):
                    per_line_9m[an][str(cl_name)] = {m: (float(pg_m[m][0][li]), float(pg_m[m][1][li])) for m in pg_m}

            # Full-control-pool diagnostic strictly for C_ref-free metrics (`mse`, `mse_common`, `mse_contrast`, `weighted_r2`, `weighted_r2_contrast`)
            # isolating the effect of splitting 20-cell control pools into 10 + 10 single cells:
            #   (i) `SplitTrainedUfit_FullTestCtrlInput`: exact split-trained frozen `ufit` evaluated at full test-time control pool `X_te_full`;
            #   (ii) `FullCtrlPool_DirectFit_NonCrefMetrics`: frozen `fit_unified_offset` fitted and evaluated on full control pools `X_tr_full` / `X_te_full`.
            X_tr_full = np.stack([mean_rows(ok_ctx_map[k]) for k in tr_ctxs], axis=0)
            X_te_full = np.stack([mean_rows(ok_ctx_map[k]) for k in te_ctxs], axis=0)
            C_tr_full_map = {i: X_tr_full[i] for i in range(len(tr_ctxs))}
            Y_tr_full, r_full = UO.compute_context_offsets(T_tr, par_tr, pcd_tr, C_tr_full_map, np.arange(len(tr_ctxs), dtype=np.int64), weights=wt_tr)
            A0_te_full = X_te_full[ui_te] + r_full[pcd_te]

            # (i) Split-trained frozen ufit & split-trained old_genewise evaluated on full test control input X_te_full
            off_uni_testfull = ufit.predict(X_te_full, strata_te=strata_te)
            preds_nob_testfull, _, _ = UO.fit_predict_all_estimators(
                X_tr, Y_tr, groups_tr, strata_tr, X_te_full, strata_te,
                modes=("unstd",), bstrict_fn=None, include_pergene_gate=False,
            )
            Qs_fp_testonly = {
                "Pooled_baseline": A0_te_full,
                "Pooled+old_genewise": A0_te_full + preds_nob_testfull["U1_genewise"][ui_te],
                "Pooled+unified": A0_te_full + off_uni_testfull[ui_te],
            }
            for an, Q_m in Qs_fp_testonly.items():
                pg_m = per_group_scores(Q_m, u_obj, ref_obj, tc_obj)
                for li, cl_name in enumerate(ref_obj["names"]):
                    per_line_fp_testonly[an][str(cl_name)] = {m: (float(pg_m[m][0][li]), float(pg_m[m][1][li])) for m in NON_CREF_METRICS}

            # (ii) Full-control-pool frozen fit_unified_offset & old_genewise evaluated on X_te_full (strictly for C_ref-free metrics)
            refit_hook_full = UO.make_refit_offset_hook(T_tr, par_tr, pcd_tr, C_tr_full_map, np.arange(len(tr_ctxs), dtype=np.int64), groups_tr, weights=wt_tr)
            ufit_full = UO.fit_unified_offset(
                X_tr_full, Y_tr_full, groups_tr, strata_tr,
                refit_hook=refit_hook_full, feature_mode="unstd", min_groups_for_global=4,
            )
            off_uni_full = ufit_full.predict(X_te_full, strata_te=strata_te)
            preds_nob_full, _, _ = UO.fit_predict_all_estimators(
                X_tr_full, Y_tr_full, groups_tr, strata_tr, X_te_full, strata_te,
                modes=("unstd",), bstrict_fn=None, include_pergene_gate=False,
            )
            Qs_fp_direct = {
                "Pooled_baseline": A0_te_full,
                "Pooled+old_genewise": A0_te_full + preds_nob_full["U1_genewise"][ui_te],
                "Pooled+unified": A0_te_full + off_uni_full[ui_te],
            }
            for an, Q_m in Qs_fp_direct.items():
                pg_m = per_group_scores(Q_m, u_obj, ref_obj, tc_obj)
                for li, cl_name in enumerate(ref_obj["names"]):
                    per_line_fp_direct[an][str(cl_name)] = {m: (float(pg_m[m][0][li]), float(pg_m[m][1][li])) for m in NON_CREF_METRICS}

            # Cross-cell-line Hallmark rankings & split-control-debiased magnitude recovery per (stratum, drug, program)!
            W_hm, hm_names_f = build_program_matrix(panel_genes, hsets, min_genes=10)
            Y_ref_W = (T_te - C_te_u) @ W_hm
            Y_in_W = (T_te - b_te_u) @ W_hm
            X_hm = {
                an: np.maximum(Qs_mix[an] - b_te_u, -b_te_u) @ W_hm
                for an in ("Pooled_baseline", "Pooled+const", "Pooled+old_genewise", "Pooled+unified")
            }
            for pc_v in np.unique(pcd_te):
                rr = np.flatnonzero(pcd_te == pc_v)
                if len(rr) < 6:
                    continue
                nd = len(rr) - 1
                yr = Y_ref_W[rr] - Y_ref_W[rr].mean(axis=0, keepdims=True)
                yi = Y_in_W[rr] - Y_in_W[rr].mean(axis=0, keepdims=True)
                hm_c_sp.append(np.sum(yr * yi, axis=0) / nd)
                hm_v_ref.append(np.sum(yr * yr, axis=0) / nd)
                for an, xmat in X_hm.items():
                    xr = xmat[rr] - xmat[rr].mean(axis=0, keepdims=True)
                    hm_cp[an].append(np.sum(xr * yr, axis=0) / nd)
                    hm_vp[an].append(np.sum(xr * xr, axis=0) / nd)
                    for j in range(len(hm_names_f)):
                        xj = xmat[rr, j]
                        if np.ptp(xj) <= 1e-12 * max(1.0, float(np.max(np.abs(xj)))):
                            hm_rhos[an].append(0.0)
                        else:
                            hm_rhos[an].append(float(spearmanr(xj, Y_ref_W[rr, j]).statistic))

        # Paired B=5,000 cell-line cluster bootstrap across all unique lines in this regime!
        n_L = len(uniq_lines)
        rng_mb = np.random.default_rng(BOOT_MIX_SEED)
        K_mix = np.stack([np.bincount(p, minlength=n_L) for p in rng_mb.integers(0, n_L, size=(BOOT_MIX_B, n_L))]).astype(np.float64)

        for oa in ("zero", "const", "old_genewise", "BS_U1_genewise", "unified"):
            nb = np.array([per_line_off_bio[oa][cl][0] for cl in uniq_lines])
            db = np.array([per_line_off_bio[oa][cl][1] for cl in uniq_lines])
            na = np.array([per_line_off_anc[oa][cl][0] for cl in uniq_lines])
            bb = (K_mix @ nb) / (K_mix @ db)
            ba = (K_mix @ na) / (K_mix @ db)
            off_mix_rows.append({
                "regime": regime_name, "n_unique_lines": n_L, "arm": oa,
                "bio_offset_mse": float(nb.sum() / db.sum()),
                "bio_ci95_lo": float(np.quantile(bb, 0.025)), "bio_ci95_hi": float(np.quantile(bb, 0.975)),
                "anchor_common_mse": float(na.sum() / db.sum()),
                "anc_ci95_lo": float(np.quantile(ba, 0.025)), "anc_ci95_hi": float(np.quantile(ba, 0.975)),
            })

        ALL_M_COLS = list(METRICS_9) + ["mse_common", "mse_contrast"]
        boot_9m_curves: dict[tuple[str, str], tuple[float, np.ndarray]] = {}
        anch_pt = float(
            sum(per_line_9m["Pooled_baseline"][cl]["mse"][0] for cl in uniq_lines)
            / sum(per_line_9m["Pooled_baseline"][cl]["mse"][1] for cl in uniq_lines)
        )
        for an in MIX_ARMS:
            rec_m = {"regime": regime_name, "n_unique_lines": n_L, "n_contexts": len(active_ctxs), "arm": an}
            for m in ALL_M_COLS:
                num_v = np.array([per_line_9m[an][cl][m][0] for cl in uniq_lines])
                den_v = np.array([per_line_9m[an][cl][m][1] for cl in uniq_lines])
                pt_v = float(num_v.sum() / den_v.sum())
                bc_v = (K_mix @ num_v) / (K_mix @ den_v)
                boot_9m_curves[(an, m)] = (pt_v, bc_v)
                rec_m[m] = pt_v
                rec_m[f"{m}_ci95_lo"] = float(np.quantile(bc_v, 0.025))
                rec_m[f"{m}_ci95_hi"] = float(np.quantile(bc_v, 0.975))
            rec_m["mse_pct_anchor"] = 100.0 * rec_m["mse"] / anch_pt
            rec_m["common_pct_anchor"] = 100.0 * rec_m["mse_common"] / anch_pt
            rec_m["contrast_pct_anchor"] = 100.0 * rec_m["mse_contrast"] / anch_pt
            m9_mix_rows.append(rec_m)

        for a1, a2 in [
            ("Pooled+unified", "Pooled_baseline"),
            ("Pooled+unified", "Pooled+const"),
            ("Pooled+unified", "Pooled+old_genewise"),
            ("Pooled+unified", "Pooled+BS_U1_genewise"),
        ]:
            for m in ALL_M_COLS:
                p1, b1 = boot_9m_curves[(a1, m)]
                p2, b2 = boot_9m_curves[(a2, m)]
                d_pt = p1 - p2; d_b = b1 - b2
                lo, hi = float(np.quantile(d_b, 0.025)), float(np.quantile(d_b, 0.975))
                del_mix_rows.append({
                    "regime": regime_name, "n_unique_lines": n_L,
                    "contrast": f"{a1} - {a2}", "metric": m,
                    "arm_1_val": p1, "arm_2_val": p2, "delta": d_pt,
                    "delta_pp_anchor": 100.0 * d_pt / anch_pt if "mse" in m else np.nan,
                    "ci95_lo": lo, "ci95_hi": hi,
                    "ci95_excludes_0": bool(lo > 0.0 or hi < 0.0),
                })

        S_cs = float(np.concatenate(hm_c_sp).sum())
        S_vr = float(np.concatenate(hm_v_ref).sum())
        for an in ("Pooled_baseline", "Pooled+const", "Pooled+old_genewise", "Pooled+unified"):
            rv = np.array(hm_rhos[an], dtype=np.float64)
            S_cp = float(np.concatenate(hm_cp[an]).sum())
            S_vp = float(np.concatenate(hm_vp[an]).sum())
            hm_mix_rows.append({
                "regime": regime_name, "n_unique_lines": n_L, "n_entries": len(rv), "arm": an,
                "mean_spearman_rho": float(np.mean(rv)),
                "pct_rho_gt_0": 100.0 * float(np.mean(rv > 0.0)),
                "beta_split_rep": S_cs / max(S_vr, 1e-30),
                "kappa_split_emp": S_cp / max(S_cs, 1e-30),
                "b_split_emp": float(np.sqrt(max(S_vp, 0.0) / max(S_cs, 1e-30))),
                "q_bio_split": (2.0 * S_cp - S_vp) / max(S_cs, 1e-30),
            })

        # Summarize full-control-pool vs 50/50 split-control diagnostic on C_ref-free metrics (`mse`, `mse_common`, `mse_contrast`, `weighted_r2`, `weighted_r2_contrast`)
        for proto_name, pl_dict in (
            ("Split50_50_Primary", {a: per_line_9m[a] for a in FP_DIAG_ARMS}),
            ("SplitTrainedUfit_FullTestCtrlInput", per_line_fp_testonly),
            ("FullCtrlPool_DirectFit_NonCrefMetrics", per_line_fp_direct),
        ):
            anch_fp = float(
                sum(pl_dict["Pooled_baseline"][cl]["mse"][0] for cl in uniq_lines)
                / sum(pl_dict["Pooled_baseline"][cl]["mse"][1] for cl in uniq_lines)
            )
            fp_curves = {}
            for an in FP_DIAG_ARMS:
                for m in NON_CREF_METRICS:
                    nv = np.array([pl_dict[an][cl][m][0] for cl in uniq_lines])
                    dv = np.array([pl_dict[an][cl][m][1] for cl in uniq_lines])
                    fp_curves[(an, m)] = (float(nv.sum() / dv.sum()), (K_mix @ nv) / (K_mix @ dv))
            for a1, a2 in [("Pooled+unified", "Pooled_baseline"), ("Pooled+unified", "Pooled+old_genewise")]:
                for m in NON_CREF_METRICS:
                    p1, b1 = fp_curves[(a1, m)]
                    p2, b2 = fp_curves[(a2, m)]
                    d_pt = p1 - p2
                    d_b = b1 - b2
                    lo, hi = float(np.quantile(d_b, 0.025)), float(np.quantile(d_b, 0.975))
                    fp_diag_rows.append({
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
                    })

    pd.DataFrame(ufit_mix_rows).to_csv(res_dir / "p2b_mixseq_ufit_hyperparams.csv", index=False)
    pd.DataFrame(off_mix_rows).to_csv(res_dir / "p2b_mixseq_pure_offset_mse.csv", index=False)
    pd.DataFrame(m9_mix_rows).to_csv(res_dir / "p2b_mixseq_9metric_summary.csv", index=False)
    pd.DataFrame(del_mix_rows).to_csv(res_dir / "p2b_mixseq_9metric_paired_deltas.csv", index=False)
    pd.DataFrame(hm_mix_rows).to_csv(res_dir / "p2b_mixseq_hallmark_rankings_and_magnitude.csv", index=False)
    pd.DataFrame(fp_diag_rows).to_csv(res_dir / "p2b_mixseq_fullpool_input_diagnostic.csv", index=False)
    checks["mixseq_sha256_verified"] = got_sha
    print(f"[Part 2B MIX-seq] Complete in {time.monotonic()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--gse-cache",
        type=Path,
        default=Path(os.environ.get("SCSAILOR_DATA_ROOT", "data")) / "gse306429-predictions/20261219",
    )
    args = ap.parse_args()
    res_dir = args.out / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    checks: dict = {}
    run_gse306429(res_dir, args.gse_cache, checks)
    run_mixseq_external(res_dir, checks)
    checks["part2_wall_sec"] = float(time.monotonic() - t0)
    checks["part2_peak_rss_mb"] = rss_mb()
    (res_dir / "p2_checks.json").write_text(json.dumps(checks, indent=2))
    print(f"\n=== [Part 2 ALL COMPLETE] wall={checks['part2_wall_sec']:.1f}s, peak_rss={checks['part2_peak_rss_mb']:.1f} MB ===", flush=True)


if __name__ == "__main__":
    main()
