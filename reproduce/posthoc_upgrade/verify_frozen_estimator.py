#!/usr/bin/env python3
"""Automated verification of the frozen five-scalar unified offset estimator and external validation.

Usage:
    # Fast offline check (verifies frozen module SHA-256, default parameters,
    # bundled SHA-256 manifests, CHECKS.json invariants, and synthetic determinism):
    python -m reproduce.posthoc_upgrade.verify_frozen_estimator

    # Full zero-adjustment external validation against extracted Zenodo archives
    # (Record 2 `inputs`, doi:10.5281/zenodo.24210211 -> GSE306429 + MIX-seq 24h):
    python -m reproduce.posthoc_upgrade.verify_frozen_estimator \
        --data-root /path/to/zenodo_extracted --run-external-validation
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from scsailor.resolution import unified_offset as UO

EXPECTED_UNIFIED_OFFSET_SHA256 = (
    "182a19c8f9310e949ee3782bf6bd08901750969372579a5625839e86878d3e5a"
)
PRE_RELEASE_TRACED_SNAPSHOT_SHA256 = (
    "48ccfb8c76a0229171cbf17ec5e66ee9239e68070f4130a19a2e8547fe5f28b1"
)
EXPECTED_INTRO_COMMIT = "b4962ef36efd9b995311eac4a19083f9ecc7c6d2"
EXPECTED_RELEASE_TAG = "v0.2.2"

FORBIDDEN_RE = re.compile(
    r"(/(?:home|Users)/|/mnt/[a-z]/|/g/data/|C:\\Users|DESKTOP-[A-Za-z0-9_-]+|Authorization:|zenodo_token)",
    re.IGNORECASE,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def verify_module_fingerprint_and_defaults() -> dict:
    """Assert exact SHA-256 and default parameter contract of `scsailor.resolution.unified_offset`."""
    uo_path = Path(UO.__file__).resolve()
    actual_sha = sha256_file(uo_path)
    if actual_sha != EXPECTED_UNIFIED_OFFSET_SHA256:
        raise AssertionError(
            f"unified_offset.py SHA-256 mismatch: got {actual_sha}, "
            f"expected {EXPECTED_UNIFIED_OFFSET_SHA256}"
        )

    expected_grid = np.concatenate([np.logspace(-3, 6, 37), [np.inf]])
    if not np.array_equal(UO.LAM_GRID_DEFAULT, expected_grid):
        raise AssertionError("LAM_GRID_DEFAULT drifted from 37 logspace(-3, 6) + [+inf]")

    sig_fit = inspect.signature(UO.fit_unified_offset)
    expected_fit_defaults = {
        "strata_tr": None,
        "lams_global": None,
        "refit_hook": None,
        "weights_tr": None,
        "feature_mode": "unstd",
        "stratum_ridge_penalty": 1.0,
        "min_groups_for_global": 4,
        "warn_on_boundary": True,
    }
    for pname, exp_val in expected_fit_defaults.items():
        got = sig_fit.parameters[pname].default
        if got != exp_val:
            raise AssertionError(f"fit_unified_offset default {pname}={got!r} != {exp_val!r}")
    if not np.array_equal(sig_fit.parameters["lams"].default, expected_grid):
        raise AssertionError("fit_unified_offset default lams drifted")

    sig_pred = inspect.signature(UO.predict_unified_offset)
    assert sig_pred.parameters["strata_te"].default is None
    assert sig_pred.parameters["infer_stratum"].default == "none"

    sig_rep = inspect.signature(UO.replace_shared_offset)
    assert sig_rep.parameters["weights"].default is None
    assert sig_rep.parameters["clip_min"].default is None

    sig_ridge = inspect.signature(UO.infer_stratum_ridge)
    assert sig_ridge.parameters["penalty"].default == 1.0

    sig_shift = inspect.signature(UO.shift_targets_input_relative)
    assert sig_shift.parameters["preserve_dtype"].default is True

    return {
        "module_path": "src/scsailor/resolution/unified_offset.py",
        "sha256": actual_sha,
        "pre_release_traced_snapshot_sha256": PRE_RELEASE_TRACED_SNAPSHOT_SHA256,
        "intro_commit": EXPECTED_INTRO_COMMIT,
        "release_tag": EXPECTED_RELEASE_TAG,
        "lam_grid_len": int(len(UO.LAM_GRID_DEFAULT)),
        "defaults_verified": True,
    }


def verify_bundled_results(posthoc_dir: Path) -> dict:
    """Verify SHA-256 manifests, CHECKS.json invariants, and zero private-path leaks."""
    res_dir = posthoc_dir / "results"
    checked_manifests = {}
    for sub in ("followup_tasks12", "step_further", "jean_three_analyses", "ctrl_size_long", "plot_source_data"):
        sub_dir = res_dir / sub
        mpath = sub_dir / "SHA256_MANIFEST.csv"
        if not mpath.is_file():
            raise AssertionError(f"Missing manifest: {mpath}")
        with mpath.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) > 0, f"Empty manifest: {mpath}"
        for r in rows:
            fpath = sub_dir / r["file"]
            if not fpath.is_file():
                raise AssertionError(f"Missing manifested file: {fpath}")
            if fpath.stat().st_size != int(r["bytes"]):
                raise AssertionError(f"Byte-size mismatch for {fpath}")
            if sha256_file(fpath) != r["sha256"]:
                raise AssertionError(f"SHA-256 mismatch for {fpath}")
            if r["file"].startswith("cc_by_nc_4_0/") and r["licence"] != "CC-BY-NC-4.0":
                raise AssertionError(f"Licence mismatch for Parse file: {fpath}")
            if r["file"].startswith("cc_by_4_0/") and r["licence"] != "CC-BY-4.0":
                raise AssertionError(f"Licence mismatch for CC-BY file: {fpath}")
        checked_manifests[sub] = len(rows)

    # Check key assertions inside CHECKS.json files (tasks12 & step_further live under cc_by_nc_4_0)
    t12_chk = json.loads((res_dir / "followup_tasks12/cc_by_nc_4_0/CHECKS.json").read_text(encoding="utf-8"))
    assert t12_chk["audit"]["unified_offset_py_sha256_verified"] is True
    assert t12_chk["audit"]["zero_unexpected_inf_across_all_csvs"] is True
    assert float(t12_chk["audit"]["task1_r03_overall_max_diff"]) <= 1e-12
    assert float(t12_chk["audit"]["task2_r03_overall_max_diff"]) <= 1e-12
    assert int(t12_chk["task1_checks"]["plate_ridge_acc_84"]) == 84
    assert int(t12_chk["task2_checks"]["parse_ct_ridge_acc_36"]) == 36
    assert int(t12_chk["task2_checks"]["parse_ct_loo_acc_72"]) == 72

    sf_chk = json.loads((res_dir / "step_further/cc_by_nc_4_0/CHECKS.json").read_text(encoding="utf-8"))
    assert sf_chk["audit"]["frozen_inputs_verified"] is True
    assert sf_chk["audit"]["zero_unexpected_inf_across_all_csvs"] is True
    assert int(sf_chk["audit"]["n_result_csvs_checked"]) == 39
    assert float(sf_chk["audit"]["tahoe_r02_overall_max_diff"]) <= 1e-12
    assert float(sf_chk["audit"]["parse_r02_overall_max_diff"]) <= 1e-12
    assert float(sf_chk["audit"]["mixseq_r03_overall_max_diff"]) <= 1e-12

    j3_chk = json.loads((res_dir / "jean_three_analyses/cc_by_4_0/CHECKS.json").read_text(encoding="utf-8"))
    assert j3_chk["audit"]["unified_offset_py_sha256_verified"] is True
    assert j3_chk["audit"]["zero_unexpected_inf_across_all_csvs"] is True
    assert j3_chk["part2_checks"]["gse306429_upstream_80_sha256_verified"] is True
    assert len(j3_chk["part2_checks"]["gse306429_10_identities_partition_verified"]) == 10

    # Zero private-path leaks across results/ and scripts/
    for folder in (res_dir, posthoc_dir / "scripts"):
        if not folder.is_dir():
            continue
        for p in sorted(folder.rglob("*")):
            if not p.is_file():
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            m = FORBIDDEN_RE.search(txt)
            if m:
                raise AssertionError(f"Private path/token pattern {m.group(0)!r} found in {p}")

    return {"manifests_verified": checked_manifests, "checks_json_verified": True, "private_leaks": 0}


def verify_synthetic_determinism() -> dict:
    """Confirm deterministic output and small-sample guard behavior of `fit_unified_offset`."""
    rng = np.random.default_rng(20261219)
    x_tr = rng.normal(size=(20, 40))
    y_tr = 0.25 * x_tr + rng.normal(scale=0.2, size=(20, 40))
    groups = np.repeat(np.arange(10), 2)
    strata = np.tile(np.arange(2), 10)
    x_te = rng.normal(size=(6, 40))
    st_te = np.tile(np.arange(2), 3)

    f1 = UO.fit_unified_offset(x_tr, y_tr, groups, strata)
    f2 = UO.fit_unified_offset(x_tr, y_tr, groups, strata)
    p1 = f1.predict(x_te, st_te)
    p2 = f2.predict(x_te, st_te)
    assert float(np.max(np.abs(p1 - p2))) == 0.0
    assert f1.weights == f2.weights and f1.lam_gene == f2.lam_gene and f1.lam_global == f2.lam_global

    # Small-sample guard (n_groups = 3 < min_groups_for_global=4)
    f_small = UO.fit_unified_offset(x_tr[:3], y_tr[:3], np.array([0, 1, 2]))
    assert math.isinf(f_small.lam_global) and f_small.weights[2] == 0.0
    return {"synthetic_determinism_max_diff": 0.0, "small_sample_guard_verified": True}


def verify_external_gse306429(data_root: Path, ref_dir: Path) -> dict:
    """Re-run frozen `fit_unified_offset` on GSE306429 (F1-F3) and assert exact parity vs deposited tables."""
    gse_root = data_root / "gse306429-inputs"
    ref_hp = pd.read_csv(ref_dir / "p2a_gse306429_ufit_hyperparams.csv", float_precision="round_trip")
    ref_mse = pd.read_csv(ref_dir / "p2a_gse306429_pure_offset_mse.csv", float_precision="round_trip").set_index("arm")

    max_hp_diff = 0.0
    fold_bio_mses: dict[str, list[float]] = {"zero": [], "unified": [], "S1_collapsed": [], "S2_inv_wt": []}
    fold_anc_mses: dict[str, list[float]] = {"zero": [], "unified": [], "S1_collapsed": [], "S2_inv_wt": []}

    for fold in ("F1", "F2", "F3"):
        droot = gse_root / fold / "data"
        with np.load(droot / "training_constants.npz", allow_pickle=False) as zc:
            r_input = zc["r_input"].astype(np.float64)
            tr_keys = [str(x) for x in zc["context_keys"]]
        with np.load(droot / "training_targets.npz", allow_pickle=False) as zt:
            tgt = zt["target"].astype(np.float64)
            par = zt["parent"].astype(np.int64)
            pcd_tr = zt["p_code"].astype(np.int64)
            wt_tr = zt["weight"].astype(np.float64)
        with np.load(gse_root / fold / "HELDOUT_TRUTH.npz", allow_pickle=False) as zh:
            T_he = zh["truth"].astype(np.float64)
            pcd_he = zh["p_code"].astype(np.int64)
            ctx_he = np.array([str(x) for x in zh["context"]])
            wt_he = zh["weight"].astype(np.float64)

        b_tr_map, C_tr_map, b_he_map, C_he_map = {}, {}, {}, {}
        he_keys = sorted(set(ctx_he.tolist()))
        with h5py.File(droot / "evaluation_inputs.h5", "r") as h:
            for i, k in enumerate(tr_keys):
                b_tr_map[i] = h["train"][k]["x"][:].astype(np.float64).mean(axis=0)
                C_tr_map[i] = h["train"][k]["C"][:].astype(np.float64)
            for i, k in enumerate(he_keys):
                b_he_map[i] = h["heldout"][k]["x"][:].astype(np.float64).mean(axis=0)
                C_he_map[i] = h["heldout"][k]["C"][:].astype(np.float64)

        ctx_order = np.unique(par).astype(np.int64)
        he_k_to_i = {k: i for i, k in enumerate(he_keys)}
        ui_he = np.array([he_k_to_i[c] for c in ctx_he], dtype=np.int64)
        X_tr = np.stack([b_tr_map[int(c)] for c in ctx_order], axis=0)
        X_te = np.stack([b_he_map[i] for i in range(len(he_keys))], axis=0)
        C_te_arr = np.stack([C_he_map[i] for i in range(len(he_keys))], axis=0)
        groups_tr = np.array([tr_keys[int(c)].split("|")[0] for c in ctx_order])

        Y_tr, pert_means_C = UO.compute_context_offsets(tgt, par, pcd_tr, C_tr_map, ctx_order, weights=wt_tr)
        refit_hook = UO.make_refit_offset_hook(tgt, par, pcd_tr, C_tr_map, ctx_order, groups_tr, weights=wt_tr)

        ufit = UO.fit_unified_offset(
            X_tr, Y_tr, groups_tr, strata_tr=None,
            refit_hook=refit_hook, feature_mode="unstd", min_groups_for_global=4,
        )
        off_uni = ufit.predict(X_te)

        # Sensitivity S1 (identity-collapsed) & S2 (inverse-group-size weighted)
        uniq_gtr = sorted(set(groups_tr.tolist()))
        X_tr_s1 = np.stack([X_tr[groups_tr == g].mean(axis=0) for g in uniq_gtr], axis=0)
        Y_tr_s1 = np.stack([Y_tr[groups_tr == g].mean(axis=0) for g in uniq_gtr], axis=0)
        ufit_s1 = UO.fit_unified_offset(
            X_tr_s1, Y_tr_s1, np.array(uniq_gtr), strata_tr=None,
            refit_hook=None, feature_mode="unstd", min_groups_for_global=4,
        )
        off_s1 = ufit_s1.predict(X_te)

        grp_cnt_tr = {g: int(np.sum(groups_tr == g)) for g in uniq_gtr}
        w_inv_tr = np.array([1.0 / grp_cnt_tr[g] for g in groups_tr], dtype=np.float64)
        ufit_s2 = UO.fit_unified_offset(
            X_tr, Y_tr, groups_tr, strata_tr=None,
            refit_hook=refit_hook, weights_tr=w_inv_tr, feature_mode="unstd", min_groups_for_global=4,
        )
        off_s2 = ufit_s2.predict(X_te)

        for variant, fit_obj in (
            ("Primary_frozen_unified", ufit),
            ("Sensitivity_S1_identity_collapsed", ufit_s1),
            ("Sensitivity_S2_inv_group_weighted", ufit_s2),
        ):
            row = ref_hp[(ref_hp["fold"] == fold) & (ref_hp["variant"] == variant)].iloc[0]
            for got, exp in (
                (fit_obj.lam_gene, float(row["lam_gene"])),
                (fit_obj.lam_global, float(row["lam_global"])),
                (fit_obj.weights[0], float(row["w_const"])),
                (fit_obj.weights[1], float(row["w_gene"])),
                (fit_obj.weights[2], float(row["w_global"])),
                (fit_obj.oof_mse, float(row["oof_mse"])),
            ):
                if math.isinf(exp):
                    assert math.isinf(got), f"GSE306429 {fold}/{variant}: expected inf, got {got}"
                else:
                    max_hp_diff = max(max_hp_diff, abs(float(got) - exp))

        A0_he = X_te[ui_he] + r_input[pcd_he]
        C_he_u = C_te_arr[ui_he]
        w_ctx_he = np.bincount(ui_he, weights=wt_he, minlength=len(he_keys))
        o_te = np.empty_like(off_uni)
        m_te = np.empty_like(off_uni)
        for ci in range(len(he_keys)):
            rr = np.flatnonzero(ui_he == ci)
            o_te[ci] = np.average(T_he[rr] - C_he_u[rr] - pert_means_C[pcd_he[rr]], axis=0, weights=wt_he[rr])
            m_te[ci] = np.average(T_he[rr] - A0_he[rr], axis=0, weights=wt_he[rr])

        for arm, arr in (
            ("zero", np.zeros_like(off_uni)),
            ("unified", off_uni),
            ("S1_collapsed", off_s1),
            ("S2_inv_wt", off_s2),
        ):
            fold_bio_mses[arm].append(float(np.average(np.mean((arr - o_te) ** 2, axis=1), weights=w_ctx_he)))
            fold_anc_mses[arm].append(float(np.average(np.mean((arr - m_te) ** 2, axis=1), weights=w_ctx_he)))

    max_mse_diff = 0.0
    for arm in ("zero", "unified", "S1_collapsed", "S2_inv_wt"):
        got_bio = float(np.mean(fold_bio_mses[arm]))
        got_anc = float(np.mean(fold_anc_mses[arm]))
        max_mse_diff = max(
            max_mse_diff,
            abs(got_bio - float(ref_mse.loc[arm, "official_3fold_bio_offset_mse"])),
            abs(got_anc - float(ref_mse.loc[arm, "official_3fold_anchor_common_mse"])),
        )

    assert max_hp_diff <= 1e-12, f"GSE306429 hyperparam drift: {max_hp_diff}"
    assert max_mse_diff <= 1e-12, f"GSE306429 offset MSE drift: {max_mse_diff}"
    return {
        "gse306429_folds_verified": 3,
        "gse306429_max_hyperparam_diff": max_hp_diff,
        "gse306429_max_offset_mse_diff": max_mse_diff,
    }


def verify_external_mixseq(data_root: Path, ref_dir: Path) -> dict:
    """Re-run frozen `fit_unified_offset` on MIX-seq 24h derived 3-fold pseudobulk arrays."""
    npz_path = data_root / "mixseq-24h-inputs/mixseq_24h_derived_3fold_pseudobulk.npz"
    ref_hp = pd.read_csv(ref_dir / "p2b_mixseq_ufit_hyperparams.csv", float_precision="round_trip")
    ref_mse = pd.read_csv(ref_dir / "p2b_mixseq_pure_offset_mse.csv", float_precision="round_trip")

    z = np.load(npz_path, allow_pickle=False)
    max_w_diff = 0.0
    max_mse_diff = 0.0
    lam_matches = 0

    for tag, regime_name in (
        ("primary_c20_t5", "Primary_minCtrl20_minTrt5"),
        ("sensitivity_c40_t10", "Sensitivity_minCtrl40_minTrt10"),
    ):
        per_line_bio: dict[str, dict[str, tuple[float, float]]] = {"zero": {}, "unified": {}}
        per_line_anc: dict[str, dict[str, tuple[float, float]]] = {"zero": {}, "unified": {}}
        for fold in ("F1", "F2", "F3"):
            pfx = f"{tag}__{fold}"
            X_tr = z[f"{pfx}__X_tr"].astype(np.float64)
            C_tr = z[f"{pfx}__C_tr"].astype(np.float64)
            X_te = z[f"{pfx}__X_te"].astype(np.float64)
            C_te = z[f"{pfx}__C_te"].astype(np.float64)
            groups_tr = z[f"{pfx}__groups_tr"].astype(str)
            strata_tr = z[f"{pfx}__strata_tr"].astype(str)
            groups_te = z[f"{pfx}__groups_te"].astype(str)
            strata_te = z[f"{pfx}__strata_te"].astype(str)
            T_tr = z[f"{pfx}__T_tr"].astype(np.float64)
            par_tr = z[f"{pfx}__par_tr"].astype(np.int64)
            drug_tr = z[f"{pfx}__drug_tr"].astype(str)
            T_te = z[f"{pfx}__T_te"].astype(np.float64)
            ui_te = z[f"{pfx}__par_te"].astype(np.int64)
            drug_te = z[f"{pfx}__drug_te"].astype(str)

            sp_tr = list(zip(strata_tr[par_tr], drug_tr))
            sp_te = list(zip(strata_te[ui_te], drug_te))
            sp_all = sorted(set(sp_tr) | set(sp_te))
            sp_to_code = {k: i for i, k in enumerate(sp_all)}
            pcd_tr = np.array([sp_to_code[k] for k in sp_tr], dtype=np.int64)
            pcd_te = np.array([sp_to_code[k] for k in sp_te], dtype=np.int64)

            cnt_tr = np.bincount(par_tr, minlength=len(X_tr))
            wt_tr = 1.0 / cnt_tr[par_tr].astype(np.float64)
            cnt_te = np.bincount(ui_te, minlength=len(X_te))
            wt_te = 1.0 / cnt_te[ui_te].astype(np.float64)

            ctx_ord = np.arange(len(X_tr), dtype=np.int64)
            C_tr_map = {i: C_tr[i] for i in range(len(X_tr))}
            X_tr_map = {i: X_tr[i] for i in range(len(X_tr))}
            Y_tr, r_C = UO.compute_context_offsets(T_tr, par_tr, pcd_tr, C_tr_map, ctx_ord, weights=wt_tr)
            _, r_S = UO.compute_context_offsets(T_tr, par_tr, pcd_tr, X_tr_map, ctx_ord, weights=wt_tr)
            refit_hook = UO.make_refit_offset_hook(T_tr, par_tr, pcd_tr, C_tr_map, ctx_ord, groups_tr, weights=wt_tr)

            ufit = UO.fit_unified_offset(
                X_tr, Y_tr, groups_tr, strata_tr,
                refit_hook=refit_hook, feature_mode="unstd", min_groups_for_global=4,
            )
            off_uni = ufit.predict(X_te, strata_te=strata_te)

            row = ref_hp[(ref_hp["regime"] == regime_name) & (ref_hp["fold"] == fold)].iloc[0]
            assert math.isclose(ufit.lam_gene, float(row["lam_gene"]), rel_tol=1e-12)
            assert math.isclose(ufit.lam_global, float(row["lam_global"]), rel_tol=1e-12)
            lam_matches += 1
            for got, exp in (
                (ufit.weights[0], float(row["w_const"])),
                (ufit.weights[1], float(row["w_gene"])),
                (ufit.weights[2], float(row["w_global"])),
                (ufit.oof_mse, float(row["oof_mse"])),
            ):
                max_w_diff = max(max_w_diff, abs(float(got) - exp))

            A0_te = X_te[ui_te] + r_S[pcd_te]
            C_te_u = C_te[ui_te]
            w_ctx_te = np.bincount(ui_te, weights=wt_te, minlength=len(X_te))
            o_te = np.empty_like(off_uni)
            m_te = np.empty_like(off_uni)
            for ci in range(len(X_te)):
                rr = np.flatnonzero(ui_te == ci)
                o_te[ci] = np.average(T_te[rr] - C_te_u[rr] - r_C[pcd_te[rr]], axis=0, weights=wt_te[rr])
                m_te[ci] = np.average(T_te[rr] - A0_te[rr], axis=0, weights=wt_te[rr])

            for arm, arr in (("zero", np.zeros_like(off_uni)), ("unified", off_uni)):
                sq_b = np.mean((arr - o_te) ** 2, axis=1)
                sq_a = np.mean((arr - m_te) ** 2, axis=1)
                for cl_u in sorted(set(groups_te)):
                    mc = groups_te == cl_u
                    per_line_bio[arm][cl_u] = (float(np.sum(w_ctx_te[mc] * sq_b[mc])), float(np.sum(w_ctx_te[mc])))
                    per_line_anc[arm][cl_u] = (float(np.sum(w_ctx_te[mc] * sq_a[mc])), float(np.sum(w_ctx_te[mc])))

        for arm in ("zero", "unified"):
            got_bio = float(
                sum(v[0] for v in per_line_bio[arm].values())
                / sum(v[1] for v in per_line_bio[arm].values())
            )
            got_anc = float(
                sum(v[0] for v in per_line_anc[arm].values())
                / sum(v[1] for v in per_line_anc[arm].values())
            )
            rref = ref_mse[(ref_mse["regime"] == regime_name) & (ref_mse["arm"] == arm)].iloc[0]
            max_mse_diff = max(
                max_mse_diff,
                abs(got_bio - float(rref["bio_offset_mse"])),
                abs(got_anc - float(rref["anchor_common_mse"])),
            )

    # Note: mixseq_24h_derived_3fold_pseudobulk.npz stores pseudobulk matrices in float32 (~1e-7 rounding).
    assert lam_matches == 6
    assert max_w_diff <= 1e-5, f"MIX-seq weight/OOF drift exceeded float32 tolerance: {max_w_diff}"
    assert max_mse_diff <= 1e-6, f"MIX-seq offset MSE drift exceeded float32 tolerance: {max_mse_diff}"
    return {
        "mixseq_regimes_x_folds_verified": lam_matches,
        "mixseq_max_weight_oof_diff_float32": max_w_diff,
        "mixseq_max_offset_mse_diff_float32": max_mse_diff,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Verify frozen scSAILOR unified offset estimator, bundled manifests, and optional external benchmarks."
    )
    ap.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Path to extracted Zenodo archive root (required only with --run-external-validation).",
    )
    ap.add_argument(
        "--run-external-validation",
        action="store_true",
        help="Re-run frozen fit_unified_offset on GSE306429 and MIX-seq 24h inputs from --data-root.",
    )
    args = ap.parse_args()

    posthoc_dir = Path(__file__).resolve().parent
    report: dict = {}
    report["module"] = verify_module_fingerprint_and_defaults()
    report["bundled_results"] = verify_bundled_results(posthoc_dir)
    report["synthetic"] = verify_synthetic_determinism()

    if args.run_external_validation:
        if args.data_root is None:
            raise SystemExit("--data-root is required when --run-external-validation is passed.")
        ref_dir = posthoc_dir / "results/jean_three_analyses/cc_by_4_0"
        report["external_gse306429"] = verify_external_gse306429(args.data_root, ref_dir)
        report["external_mixseq_24h"] = verify_external_mixseq(args.data_root, ref_dir)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
