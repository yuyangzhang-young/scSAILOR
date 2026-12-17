"""Unit tests for ``scsailor.resolution.unified_offset`` (no study data required).

    python -m pytest tests/resolution/test_unified_offset.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import unittest

import numpy as np

from scsailor.resolution.unified_offset import (
    compute_context_offsets,
    fit_predict_all_estimators,
    fit_unified_offset,
    gate_positive_pull,
    infer_stratum_centroid,
    infer_stratum_ridge,
    make_refit_offset_hook,
    replace_shared_offset,
    shift_targets_input_relative,
)


class UnifiedOffsetTests(unittest.TestCase):
    def test_import_has_no_heavy_deps(self) -> None:
        code = (
            "import json, sys; "
            "before = list(sys.path); "
            "import scsailor.resolution.unified_offset as uo; "
            "print(json.dumps({"
            "'torch': 'torch' in sys.modules, "
            "'numba': 'numba' in sys.modules, "
            "'sklearn': 'sklearn' in sys.modules, "
            "'pandas': 'pandas' in sys.modules, "
            "'path_ok': sys.path == before, "
            "'has_fit': hasattr(uo, 'fit_unified_offset')"
            "}))"
        )
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(
            json.loads(done.stdout),
            {"torch": False, "numba": False, "sklearn": False, "pandas": False, "path_ok": True, "has_fit": True},
        )

    def test_fit_unified_matches_benchmark_suite_key(self) -> None:
        rng = np.random.default_rng(20261218)
        n_lines, p = 14, 60
        groups = np.repeat(np.arange(n_lines), 2)
        strata = np.tile(np.array(["plate6", "plate14"]), n_lines)
        x_tr = rng.normal(size=(2 * n_lines, p)) + (strata[:, None] == "plate14") * 0.8
        beta_g = rng.normal(scale=0.3, size=p)
        u_lat = rng.normal(scale=0.2, size=(p, 3))
        v_lat = rng.normal(scale=0.4, size=(3, p))
        y_tr = (
            (strata[:, None] == "plate14") * 0.5
            + x_tr * beta_g[None, :]
            + (x_tr @ u_lat) @ v_lat
            + rng.normal(scale=0.15, size=(2 * n_lines, p))
        )
        x_te = rng.normal(size=(8, p))
        strata_te = np.tile(np.array(["plate6", "plate14"]), 4)
        # Include a constant zero-variance column
        x_tr[:, 7] = 3.0
        x_te[:, 7] = 3.0

        fit = fit_unified_offset(x_tr, y_tr, groups, strata)
        pred = fit.predict(x_te, strata_te)
        preds_all, oofs_all, meta = fit_predict_all_estimators(
            x_tr, y_tr, groups, strata, x_te, strata_te, modes=("unstd",), include_pergene_gate=False
        )
        np.testing.assert_allclose(pred, preds_all["U3_shrink0_u1gl_unstd"], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(fit.oof_predictions, oofs_all["U3_shrink0_u1gl_unstd"], rtol=0.0, atol=1e-12)
        self.assertEqual(fit.lam_gene, meta["U1_global_lam"])
        self.assertEqual(fit.lam_global, meta["U2_unstd_global_lam"])
        np.testing.assert_allclose(fit.weights, meta["U3_shrink0_u1gl_unstd_w"], rtol=0.0, atol=1e-12)
        self.assertTrue(np.all(np.isfinite(pred)))

    def test_zero_test_set_leakage(self) -> None:
        rng = np.random.default_rng(7)
        x_tr = rng.normal(size=(12, 30))
        y_tr = 0.4 + 0.3 * x_tr + rng.normal(scale=0.2, size=(12, 30))
        groups = np.arange(12)
        strata = np.array(["a"] * 6 + ["b"] * 6)
        x_te_1 = rng.normal(size=(4, 30))
        x_te_2 = rng.normal(loc=1e4, scale=1e3, size=(4, 30))
        st_te = np.array(["a", "b", "a", "b"])

        p1, _, m1 = fit_predict_all_estimators(x_tr, y_tr, groups, strata, x_te_1, st_te, modes=("unstd",))
        p2, _, m2 = fit_predict_all_estimators(x_tr, y_tr, groups, strata, x_te_2, st_te, modes=("unstd",))
        self.assertEqual(m1["U1_global_lam"], m2["U1_global_lam"])
        self.assertEqual(m1["U2_unstd_global_lam"], m2["U2_unstd_global_lam"])
        self.assertEqual(m1["U3_shrink0_u1gl_unstd_w"], m2["U3_shrink0_u1gl_unstd_w"])
        self.assertFalse(np.allclose(p1["U3_shrink0_u1gl_unstd"], p2["U3_shrink0_u1gl_unstd"]))

    def test_small_sample_noise_shrinks_toward_zero(self) -> None:
        rng = np.random.default_rng(42)
        x_tr = rng.normal(size=(4, 200))
        y_tr = rng.normal(scale=1.0, size=(4, 200))
        x_te = rng.normal(size=(3, 200))
        groups = np.arange(4)

        fit = fit_unified_offset(x_tr, y_tr, groups)
        pred = fit.predict(x_te)
        w0, w1, w2 = fit.weights
        self.assertTrue(all(0.0 <= w <= 1.0 for w in (w0, w1, w2)))
        self.assertLess(w0, 0.05)
        self.assertLess(np.mean(pred ** 2), 0.15)

    def test_regime_recovery_constant_and_linear(self) -> None:
        rng = np.random.default_rng(11)
        n, p = 24, 50
        groups = np.arange(n)
        strata = np.array(["p1"] * 12 + ["p2"] * 12)
        x_tr = rng.normal(size=(n, p))
        x_te = rng.normal(size=(6, p))
        st_te = np.array(["p1"] * 3 + ["p2"] * 3)

        # Pure constant shift -> high w0, tiny w1/w2
        y_const = np.where(strata[:, None] == "p1", 1.5, -1.5) + rng.normal(scale=0.05, size=(n, p))
        fc = fit_unified_offset(x_tr, y_const, groups, strata)
        self.assertGreater(fc.weights[0], 0.9)
        self.assertLess(fc.weights[1], 0.15)
        self.assertLess(fc.weights[2], 0.15)

        # Pure own-gene shift -> low test MSE vs zero
        y_gene = 0.8 * (x_tr - x_tr.mean(axis=0)) + rng.normal(scale=0.05, size=(n, p))
        y_gene_te = 0.8 * (x_te - x_tr.mean(axis=0))
        fg = fit_unified_offset(x_tr, y_gene, groups, strata)
        pg = fg.predict(x_te, st_te)
        self.assertLess(np.mean((pg - y_gene_te) ** 2), 0.15 * np.mean(y_gene_te ** 2))

    def test_refit_offset_hook_excludes_held_group(self) -> None:
        rng = np.random.default_rng(99)
        n_ctx, n_perts, p = 6, 4, 10
        order = np.arange(10, 10 + n_ctx)
        groups = np.array([0, 0, 1, 1, 2, 2])
        pools = {int(c): rng.normal(size=p) for c in order}
        true_r = rng.normal(size=(n_perts, p))
        true_o = rng.normal(scale=0.3, size=(n_ctx, p))
        rows_c, rows_p, rows_y, rows_w = [], [], [], []
        for i, cid in enumerate(order):
            for pc in range(n_perts):
                rows_c.append(cid)
                rows_p.append(pc)
                rows_y.append(pools[int(cid)] + true_r[pc] + true_o[i] + rng.normal(scale=0.05, size=p))
                rows_w.append(1.0 + 0.5 * ((i + pc) % 3))
        cids = np.array(rows_c)
        pcodes = np.array(rows_p)
        targets = np.stack(rows_y)
        weights = np.array(rows_w)

        y_full, _ = compute_context_offsets(targets, cids, pcodes, pools, order, weights=weights)
        hook = make_refit_offset_hook(targets, cids, pcodes, pools, order, groups, weights=weights)

        # Manual check for holding out group 1
        y_in, y_va = hook(1)
        in_ctx = order[groups != 1]
        in_mask = np.isin(cids, in_ctx)
        _, r_in = compute_context_offsets(
            targets[in_mask], cids[in_mask], pcodes[in_mask], pools, in_ctx, weights=weights[in_mask]
        )
        y_in_expected = []
        for cid in in_ctx:
            m = cids == cid
            ch = targets[m] - pools[int(cid)]
            y_in_expected.append(np.average(ch - r_in[pcodes[m]], axis=0, weights=weights[m]))
        np.testing.assert_allclose(y_in, np.stack(y_in_expected), atol=1e-13)
        self.assertEqual(y_va.shape, (2, p))

        # Verify refit_hook works inside fit_unified_offset and matches fit_predict_all_estimators
        x_tr = rng.normal(size=(n_ctx, p))
        x_te = rng.normal(size=(2, p))
        strata = np.tile(["s0", "s1"], 3)
        fit = fit_unified_offset(
            x_tr, y_full, groups, strata, refit_hook=hook, min_groups_for_global=2, warn_on_boundary=False
        )
        preds_all, _, _ = fit_predict_all_estimators(
            x_tr, y_full, groups, strata, x_te, np.array(["s0", "s1"]), modes=("unstd",), bstrict_fn=hook
        )
        np.testing.assert_allclose(fit.predict(x_te, np.array(["s0", "s1"])), preds_all["U3_shrink0_u1gl_unstd"], atol=1e-12)

    def test_stratum_inference_and_predict_modes(self) -> None:
        rng = np.random.default_rng(123)
        p = 80
        shift = np.zeros(p)
        shift[:10] = 2.5
        x_tr = np.vstack([rng.normal(size=(10, p)), rng.normal(size=(10, p)) + shift])
        strata_tr = np.array(["plate6"] * 10 + ["plate14"] * 10)
        x_te = np.vstack([rng.normal(size=(5, p)), rng.normal(size=(5, p)) + shift])
        strata_te = np.array(["plate6"] * 5 + ["plate14"] * 5)

        np.testing.assert_array_equal(infer_stratum_ridge(x_tr, strata_tr, x_te), strata_te)
        np.testing.assert_array_equal(infer_stratum_centroid(x_tr, strata_tr, x_te), strata_te)

        # Unbalanced binary strata with strong penalty should default to majority class, not arbitrary 0
        x_unb_tr = rng.normal(size=(20, p))
        s_unb_tr = np.array(["maj"] * 18 + ["min"] * 2)
        pred_unb = infer_stratum_ridge(x_unb_tr, s_unb_tr, x_te, penalty=1e6)
        np.testing.assert_array_equal(pred_unb, np.array(["maj"] * len(x_te)))

        # Multi-class (3 strata, unbalanced counts verify intercept handling)
        shift_b = np.zeros(p)
        shift_b[:20] = 4.0
        shift_c = np.zeros(p)
        shift_c[20:40] = 4.0
        x3_tr = np.vstack([
            rng.normal(size=(15, p)),
            rng.normal(size=(8, p)) + shift_b,
            rng.normal(size=(7, p)) + shift_c,
        ])
        s3_tr = np.array(["plate6"] * 15 + ["plate14"] * 8 + ["plate20"] * 7)
        x3_te = np.vstack([
            rng.normal(size=(4, p)),
            rng.normal(size=(4, p)) + shift_b,
            rng.normal(size=(4, p)) + shift_c,
        ])
        s3_te = np.array(["plate6"] * 4 + ["plate14"] * 4 + ["plate20"] * 4)
        np.testing.assert_array_equal(infer_stratum_ridge(x3_tr, s3_tr, x3_te, penalty=10.0), s3_te)

        # Predict requires strata_te unless infer_stratum is enabled
        y_tr = np.where(strata_tr[:, None] == "plate14", 0.5, -0.5) * np.ones((1, p))
        fit = fit_unified_offset(x_tr, y_tr, np.arange(20), strata_tr)
        with self.assertRaises(ValueError):
            fit.predict(x_te)
        np.testing.assert_allclose(
            fit.predict(x_te, strata_te),
            fit.predict(x_te, infer_stratum="ridge"),
            atol=1e-13,
        )

    def test_replace_shared_offset_and_helpers(self) -> None:
        pred = np.array([[1.0, 2.0], [3.0, 4.0], [-1.0, 0.5]])
        anch = np.array([[0.5, 0.5], [1.5, 1.5], [0.0, 0.0]])
        codes = np.array([0, 0, 1])
        repl = np.array([[0.2, -0.3], [0.1, 0.1]])

        out = replace_shared_offset(pred, anch, codes, repl)
        # Context 0 shared correction is mean([[0.5, 1.5], [1.5, 2.5]]) = [1.0, 2.0]
        np.testing.assert_allclose(out[0], [1.0 - 1.0 + 0.2, 2.0 - 2.0 - 0.3], atol=1e-14)
        np.testing.assert_allclose(out[1], [3.0 - 1.0 + 0.2, 4.0 - 2.0 - 0.3], atol=1e-14)
        # Within-context perturbation difference preserved exactly
        np.testing.assert_allclose(out[1] - out[0], pred[1] - pred[0], atol=1e-14)
        # Optional non-negative clipping
        out_clip = replace_shared_offset(pred, anch, codes, repl, clip_min=0.0)
        self.assertTrue(np.all(out_clip >= 0.0))

        # Input-relative target shift
        tgt = np.array([[2.0, 3.0]], dtype=np.float32)
        shifted = shift_targets_input_relative(tgt, np.array([[1.1, 0.9]]), np.array([[1.0, 1.2]]))
        self.assertEqual(shifted.dtype, np.float32)
        np.testing.assert_allclose(shifted, [[2.1, 2.7]], atol=1e-6)

        # Positive-only pull gate
        gated = gate_positive_pull(np.array([-0.2, 0.0, 0.3]), np.array([0.4, 0.5, 0.6]), np.array([0.9, 0.9, 0.2]))
        np.testing.assert_allclose(gated, [0.4, 0.5, 0.2])

    def test_small_group_global_guard_and_boundary_warning(self) -> None:
        import warnings
        rng = np.random.default_rng(55)
        x_tr = rng.normal(size=(3, 40))
        y_tr = 0.5 * x_tr
        x_te = rng.normal(size=(2, 40))
        groups = np.arange(3)

        # Default guard (min_groups_for_global=4) disables the whole-transcriptome term at n=3
        fit_guarded = fit_unified_offset(x_tr, y_tr, groups)
        self.assertTrue(np.isinf(fit_guarded.lam_global))
        self.assertEqual(fit_guarded.weights[2], 0.0)
        self.assertTrue(np.all(np.isfinite(fit_guarded.predict(x_te))))

        # lams_global lets caller raise the U2 lower bound independently of lams
        n, p = 8, 25
        u = rng.normal(size=(n, 2))
        vx = rng.normal(size=(2, p))
        vy = rng.normal(size=(2, p))
        xg = u @ vx
        yg = u @ vy  # noiseless rank-2 global map -> drives lam_global to grid floor
        fit_floor = fit_unified_offset(
            xg, yg, np.arange(n), lams_global=np.array([0.5, 1.0, np.inf]), warn_on_boundary=False
        )
        self.assertGreaterEqual(fit_floor.lam_global, 0.5)

        # Boundary warning fires when lam_global hits the smallest finite grid value with w2 > 0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit_warn = fit_unified_offset(xg, yg, np.arange(n), warn_on_boundary=True)
        self.assertEqual(fit_warn.lam_global, 1e-3)
        self.assertGreater(fit_warn.weights[2], 0.0)
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) and "lower grid boundary" in str(w.message) for w in caught))

        # Suppressible via warn_on_boundary=False
        with warnings.catch_warnings(record=True) as caught_off:
            warnings.simplefilter("always")
            fit_unified_offset(xg, yg, np.arange(n), warn_on_boundary=False)
        self.assertFalse(any("lower grid boundary" in str(w.message) for w in caught_off))

    def test_input_validation_and_unguarded_suite_parity_at_n3(self) -> None:
        rng = np.random.default_rng(77)
        x_tr = rng.normal(size=(6, 20))
        y_tr = rng.normal(size=(6, 20))
        g_ok = np.arange(6)
        for bad_min in (0, 1, -2, True, 2.5):
            with self.assertRaises(ValueError):
                fit_unified_offset(x_tr, y_tr, g_ok, min_groups_for_global=bad_min)  # type: ignore[arg-type]
        for bad_lam in (np.array([-0.1, 1.0]), np.array([np.nan, 1.0])):
            with self.assertRaises(ValueError):
                fit_unified_offset(x_tr, y_tr, g_ok, lams=bad_lam)
            with self.assertRaises(ValueError):
                fit_unified_offset(x_tr, y_tr, g_ok, lams_global=bad_lam)
        with self.assertRaises(ValueError):
            fit_unified_offset(x_tr, y_tr, g_ok, weights_tr=np.zeros(6))
        with self.assertRaises(ValueError):
            fit_unified_offset(x_tr, y_tr, g_ok, weights_tr=np.array([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0]))
        with self.assertRaises(ValueError):
            fit_predict_all_estimators(x_tr, y_tr, np.zeros(6, dtype=int), np.zeros(6, dtype=int), x_tr[:2], np.zeros(2, dtype=int))
        with self.assertRaises(ValueError):
            infer_stratum_centroid(np.empty((0, 4)), np.empty(0, dtype=int), np.zeros((2, 4)))

        # At n_groups=3, fit_predict_all_estimators stays unguarded (matches min_groups_for_global=2)
        u = rng.normal(size=(3, 2))
        x3 = u @ rng.normal(size=(2, 30))
        y3 = u @ rng.normal(size=(2, 30))
        x3_te = rng.normal(size=(2, 30))
        g3 = np.arange(3)
        st3 = np.zeros(3, dtype=int)
        st3_te = np.zeros(2, dtype=int)
        fit_unguarded = fit_unified_offset(x3, y3, g3, st3, min_groups_for_global=2, warn_on_boundary=False)
        fit_guarded = fit_unified_offset(x3, y3, g3, st3)
        preds_all, _, _ = fit_predict_all_estimators(
            x3, y3, g3, st3, x3_te, st3_te, modes=("unstd",), include_pergene_gate=False
        )
        np.testing.assert_allclose(fit_unguarded.predict(x3_te, st3_te), preds_all["U3_shrink0_u1gl_unstd"], atol=1e-12)
        self.assertTrue(np.isinf(fit_guarded.lam_global))
        self.assertEqual(fit_guarded.weights[2], 0.0)

    def test_noncrossed_sparse_stratum_warning_does_not_alter_predictions(self) -> None:
        import warnings
        rng = np.random.default_rng(101)
        # 6 total groups (>= 4), but non-crossed: only 3 groups per stratum
        groups = np.arange(6)
        strata = np.array(["s0", "s0", "s0", "s1", "s1", "s1"])
        x_tr = rng.normal(size=(6, 30))
        y_tr = 0.2 * x_tr + rng.normal(scale=0.1, size=(6, 30))
        x_te = rng.normal(size=(2, 30))
        st_te = np.array(["s0", "s1"])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit_warn = fit_unified_offset(x_tr, y_tr, groups, strata, warn_on_boundary=True)
        self.assertTrue(
            any(issubclass(w.category, RuntimeWarning) and "at least one stratum has only 3" in str(w.message) for w in caught)
        )
        with warnings.catch_warnings(record=True) as caught_off:
            warnings.simplefilter("always")
            fit_quiet = fit_unified_offset(x_tr, y_tr, groups, strata, warn_on_boundary=False)
        self.assertFalse(any("at least one stratum" in str(w.message) for w in caught_off))
        np.testing.assert_allclose(fit_warn.predict(x_te, st_te), fit_quiet.predict(x_te, st_te), rtol=0.0, atol=0.0)


if __name__ == "__main__":
    unittest.main()
