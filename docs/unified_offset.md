# Unified Five-Scalar Shared-Offset Replacement

`scsailor.resolution.unified_offset` implements a single, lineage-free post-hoc estimator that replaces a trained perturbation-response model's context-level (perturbation-shared) correction on held-out biological contexts. It uses only measured untreated control profiles and measured training-context offsets, with zero held-out test-set leakage and no PyTorch, Numba or scikit-learn dependencies.

## Frozen Estimator Specification & Cryptographic Provenance

All post-hoc multi-screen analyses and zero-adjustment external validations (`GSE306429` and `MIX-seq` 24h) target the following frozen specification:

| Field | Locked Value |
|---|---|
| **Module path** | `src/scsailor/resolution/unified_offset.py` (`scsailor.resolution.unified_offset`) |
| **Primary entry point** | `fit_unified_offset` → `UnifiedOffsetFit.predict` (with `replace_shared_offset(..., clip_min=0.0)`) |
| **Estimator introduction commit SHA** | `b4962ef36efd9b995311eac4a19083f9ecc7c6d2` (unchanged in `d2720dadef78eafac4f596cc1415d94196556bc9`, `v0.2.0`, `v0.2.1`, and `v0.2.2`) |
| **Release tag** | `v0.2.2` (`scsailor.__version__ == "0.2.2"`; adds Step-Further Experiments A–C `r04` tables & scripts and strict `CC BY-NC 4.0` `CHECKS.json` isolation, identical `unified_offset.py` SHA-256) |
| **Frozen `unified_offset.py` SHA-256** | `182a19c8f9310e949ee3782bf6bd08901750969372579a5625839e86878d3e5a` |
| **Pre-release traced-run snapshot SHA-256** | `48ccfb8c76a0229171cbf17ec5e66ee9239e68070f4130a19a2e8547fe5f28b1` (recorded in `CHECKS.json` of `jean-three-analyses-20261219-r03`, `jean-followup-tasks12-20261219-r02`, and `jean-step-further-20261219-r04`; differs from `182a19c8...` solely by added input-validation guards, sparse-stratum boundary warning, docstrings, and zero-weight short-circuiting, with **exact `0.0` numerical difference** across all valid inputs and verified `<= 1e-12` parity on live `GSE306429` external validation) |

### Complete Default Parameters

| Symbol / Parameter | Default Value | Role |
|---|---|---|
| `LAM_GRID_DEFAULT` | `np.concatenate([np.logspace(-3, 6, 37), [np.inf]])` (`38` values: $10^{-3}, 10^{-2.75}, \dots, 10^{6}, +\infty$) | Shared candidate penalty grid for $\lambda_1$ (and $\lambda_2$ when `lams_global=None`); $+\infty$ shrinks the slope exactly to the stratum mean |
| `fit_unified_offset(..., strata_tr)` | `None` | Optional stratum labels (plate, cell type, stimulus); defaults to a single shared stratum (`0`) |
| `fit_unified_offset(..., lams)` | `LAM_GRID_DEFAULT` | Candidate ridge penalty grid for $\lambda_1$ (gene-wise standardised 1D ridge) |
| `fit_unified_offset(..., lams_global)` | `None` | Optional separate grid for $\lambda_2$; inherits `lams` when `None` |
| `fit_unified_offset(..., refit_hook)` | `None` | Pass `make_refit_offset_hook(...)` for `B-strict` inner leave-one-group-out perturbation-mean refitting |
| `fit_unified_offset(..., weights_tr)` | `None` | Optional non-negative context weights for the dual kernel ridge term |
| `fit_unified_offset(..., feature_mode)` | `"unstd"` | Feature scaling for the whole-transcriptome term (`"unstd"`, `"std"`, `"cos"`, `"sqrtstd"`) |
| `fit_unified_offset(..., stratum_ridge_penalty)` | `1.0` | Default ridge penalty if `predict(..., infer_stratum="ridge")` is called without explicit held-out strata |
| `fit_unified_offset(..., min_groups_for_global)` | `4` | Minimum total distinct training groups required to enable $\hat{O}_{\text{global}}$; disables it ($\lambda_2 = \infty, w_2 = 0$) at $n_{\text{groups}} \in \{2, 3\}$ |
| `fit_unified_offset(..., warn_on_boundary)` | `True` | Emits `RuntimeWarning` when $\lambda_2$ hits its smallest finite grid value with $w_2 > 0$ or when a non-crossed design has a sparse stratum |
| Box-constrained stacking solver (`_solve_box_nnls`) | `scipy.optimize.minimize(..., method="SLSQP", x0=np.zeros(3), bounds=[(0.0, 1.0)]*3, options={"ftol": 1e-15, "maxiter": 300})` | Fits $(w_0, w_1, w_2) \in [0, 1]^3$ anchored at zero on trace-normalised out-of-fold Gram matrix |
| `predict_unified_offset(..., strata_te, infer_stratum)` | `strata_te=None`, `infer_stratum="none"` | Held-out stratum handling (`"none"`, `"ridge"`, or `"centroid"`) |
| `replace_shared_offset(..., weights, clip_min)` | `weights=None`, `clip_min=None` | Pre-clip removal-then-replacement; pass `clip_min=0.0` for non-negative log-normalised expression |
| `infer_stratum_ridge(..., penalty)` | `1.0` | Intercept-centred ridge classifier trained strictly on training untreated controls |
| `shift_targets_input_relative(..., preserve_dtype)` | `True` | Double-precision shift `targets - (pool_control_mean - sampled_control_mean)` |

## Motivation

Fitting one separate ridge penalty per gene (`reproduce/memorization/readers.py`) with an unshrunk stratum intercept works well on larger screens (Tahoe-100M, Parse PBMC), but inflates MSE on small genetic screens with only 3–5 training **groups** (Replogle–Nadig, Jiang et al.) and relied on a separate manual lineage-tagged estimator for cell-division genes.

Reducing the estimator to five globally shared scalars—anchored at zero so it can abstain cleanly—unifies both regimes under one rule:

- On larger screens, it balances stratum-level, gene-wise and whole-transcriptome terms.
- On intermediate screens, it automatically down-weights noisy terms.
- On small or noisy screens, it shrinks toward zero (pure offset removal).

## Estimator

For a held-out context $q$ with untreated control mean expression $x_q$ in stratum $s_q$ (for example, plate, cell type or stimulus):

$$
\hat{O}_q = w_0 \hat{O}_{\text{const}, q} + w_1 \bigl(\hat{O}_{\text{gene}, q} - \hat{O}_{\text{const}, q}\bigr) + w_2 \bigl(\hat{O}_{\text{global}, q} - \hat{O}_{\text{const}, q}\bigr), \qquad w_0, w_1, w_2 \in [0, 1].
$$

- $\hat{O}_{\text{const}, q}$: training-context mean offset in stratum $s_q$ (falling back to the global training mean for an unseen stratum).
- $\hat{O}_{\text{gene}, q}$: per-gene standardised 1D ridge regression on stratum-centred untreated expression with **one shared scalar penalty** $\lambda_1$.
- $`\hat{O}_{\text{global}, q}`$: unstandardised whole-transcriptome dual kernel ridge regression on stratum-centred untreated expression with **one shared scalar penalty** $`\lambda_2`$, using the trace-normalised linear kernel $`K = Z Z^\top / s`$ where $`s = n_{\text{ctx}}^{-1}\sum_{i=1}^{n_{\text{ctx}}} \|z_i\|_2^2`$ so $`\mathrm{tr}(K) = n_{\text{ctx}}`$.
- **Five scalars total** ($\lambda_1, \lambda_2, w_0, w_1, w_2$): both penalties are chosen by leave-one-group-out cross-validation (LOGO CV) on training contexts, and $(w_0, w_1, w_2)$ are fit by box-constrained non-negative least squares (NNLS) on out-of-fold predictions formed via **single-level LOGO selection coupling** (for each held-out group $g$, $\lambda^{(-g)}$ minimises the cumulative LOGO squared error minus group $g$'s contribution, rather than running a full two-level nested loop).

### Preventing inner-fold perturbation-mean leakage (`B-strict`)

Pass `refit_hook=make_refit_offset_hook(...)` so perturbation means are refit strictly on the remaining $n_{\text{groups}} - 1$ training groups inside every inner fold. This prevents a held-out training group from influencing its own validation offset and avoids negative leave-one-out shrinkage.

## Groups versus contexts across development and external validation screens

The cross-validation unit is the independent biological **group** (`groups_tr`), while each group may contribute multiple **contexts** across crossed strata (`strata_tr`):

| Screen | Role | Folds | Group unit | Stratum (count) | $n_{\text{groups}}$ / fold | $n_{\text{ctx}}$ / fold | Default $\hat{O}_{\text{global}}$ |
|---|---|---:|---|---|---:|---:|---|
| Tahoe-100M | Development | 3 (`F1–F3`) | Cell line | Plate (2) | 28 | 56 | Active |
| Parse PBMC | Development | 3 (`G1–G3`) | Donor | Cell type (3) | 8 | 24 | Active |
| Jiang et al. | Development | 6 (`F1–F6`) | Cell line | Stimulus (5) | 5 | 25 | Active |
| Replogle–Nadig | Development | 4 (`F1–F4`) | Cell line | Global (1) | 3 | 3 | Disabled ($\lambda_2 = \infty, w_2 = 0$) |
| GSE306429 | External validation (zero adjustment) | 3 (`F1–F3`) | Cell identity | Global (1) | 6–7 | 77–104 | Active |
| MIX-seq 24h | External validation (zero adjustment) | 3 (`F1–F3`) | Solid-tumor line | Experimental pool (4) | 80–107 | 91–135 | Active |

## Small-sample guard (`n >= 4`) and boundary warnings

By default, `fit_unified_offset` sets `min_groups_for_global=4`, disabling the whole-transcriptome term ($\lambda_2 = \infty, w_2 = 0$) whenever only 2–3 distinct training groups are available. At $n_{\text{groups}} = 3$, holding one group out leaves only two training groups (one centred degree of freedom per stratum), where single-level LOGO selection coupling can occasionally select the lowest grid penalty ($\lambda_2 = 10^{-3}$) and interpolate noise.

- **At $n_{\text{groups}} = 3$:** On the Tahoe-100M subsampling benchmark ($N = 200$ nested draws per fold, `B-strict`), the unguarded rule hits $\lambda_2 = 10^{-3}$ in `2/600` single-fold draws and spikes to `+8.94%` MSE vs the matched constant (`+4.33%` vs raw); the default `min_groups_for_global=4` guard removes both spikes, capping worst-case MSE at `+0.56%` vs constant (`+0.39%` vs raw).
- **At $n_{\text{groups}} = 5$:** Only `1/600` draws hits the boundary (`+1.66%` vs constant). If you want even tighter tail protection on 4–5-group screens, pass `lams_global=np.concatenate([np.logspace(-1, 6, 29), [np.inf]])` (starting at `0.1` caps worst-case MSE at `+0.80%` for $n = 3$ and `+0.60%` for $n = 5$; starting at `1.0` caps it at `+0.56%` for $n = 3$ and `+0.43%` for $n = 5$).
- **Reproducing the unguarded ablation:** Pass `min_groups_for_global=2` to match `U3_shrink0_u1gl_unstd` at $n_{\text{groups}} \le 3$.
- **Total vs per-stratum groups and warnings:** `min_groups_for_global` checks the **total** number of distinct training groups (`len(np.unique(groups_tr))`), which equals the per-stratum group count in balanced crossed designs such as Tahoe-100M, Parse PBMC and Jiang et al. When `warn_on_boundary=True` (default), `fit_unified_offset` emits a `RuntimeWarning` if (a) `lam_global` lands on the smallest finite value in its grid with `w_global > 0`, or (b) the whole-transcriptome term is active on a **non-crossed** design where at least one stratum has fewer than `min_groups_for_global` distinct groups.

## Usage

Requires only the base package dependencies (NumPy and SciPy):

```python
from scsailor.resolution.unified_offset import (
    compute_context_offsets,
    fit_unified_offset,
    make_refit_offset_hook,
    replace_shared_offset,
)

y_tr, _ = compute_context_offsets(targets_tr, ctx_ids_tr, pert_codes_tr, pools_tr, ctx_order_tr)
hook = make_refit_offset_hook(targets_tr, ctx_ids_tr, pert_codes_tr, pools_tr, ctx_order_tr, groups_tr)

fit = fit_unified_offset(x_tr, y_tr, groups_tr, strata_tr, refit_hook=hook)
offsets_hat = fit.predict(x_te, strata_te)  # or infer_stratum="ridge" when strata_te is omitted
replaced = replace_shared_offset(preds_te, anchors_te, ctx_codes_te, offsets_hat, clip_min=0.0)
```

For a self-contained runnable example covering large, small-noisy and guarded 3-group synthetic screens (under 1 s on CPU, no PyTorch):

```bash
python examples/unified_offset_example.py
```

## Automated External Validation Verification

[`reproduce/posthoc_upgrade/verify_frozen_estimator.py`](../reproduce/posthoc_upgrade/verify_frozen_estimator.py) provides one-command automated verification of both the frozen estimator contract and its zero-adjustment external validations:

```bash
# 1. Fast offline audit (< 2 s, no external downloads):
#    Verifies unified_offset.py SHA-256, all default parameters, bundled SHA-256 manifests,
#    CHECKS.json invariants (r03 + Follow-Up Tasks 1-2), zero private-path leaks, and determinism.
python -m reproduce.posthoc_upgrade.verify_frozen_estimator

# 2. Full zero-adjustment external validation directly against extracted Zenodo Record 2 (`inputs`):
#    Re-fits the frozen estimator on GSE306429 (F1-F3: Primary, S1, S2) and MIX-seq 24h
#    (Primary & Sensitivity x F1-F3) and asserts exact numerical parity against deposited CSVs.
python -m reproduce.posthoc_upgrade.verify_frozen_estimator \
    --data-root /path/to/zenodo_extracted \
    --run-external-validation
```

Unpack the two Zenodo Record 2 (`inputs`, `doi:10.5281/zenodo.24210211`) archives required for `--run-external-validation` into `DATA`:

```bash
zstd -d --long=31 -c inputs-20261219-gse306429-f123-cc-by-4.0.tar.zst | tar -xf - -C DATA
zstd -d --long=31 -c inputs-20261219-external-and-references-cc-by-4.0.tar.zst | tar -xf - -C DATA
```

## Related helpers in the same module

- `infer_stratum_ridge` / `infer_stratum_centroid`: infer held-out stratum labels strictly from training untreated control profiles (`infer_stratum_ridge` uses an intercept-centred response for both binary and multi-class strata; achieves `84/84` on Tahoe-100M plates and `36/36` held-out / `72/72` LOO on Parse PBMC cell types).
- `shift_targets_input_relative`: compute `targets - (pool_control_mean - sampled_control_mean)` in double precision, matching `reproduce.memorization.retraining.input_relative`.
- `gate_positive_pull`: apply the positive-only pull-subtraction diagnostic (`pull_slope > 0`).
- `fit_predict_all_estimators`: reproduce the full family of unified estimator variants and leave-one-group-out gated baselines evaluated in the manuscript. Its `U3_shrink0_u1gl_unstd` key retains the **unguarded** `n_groups >= 2` benchmark, matching `fit_unified_offset(..., min_groups_for_global=2)` for all $n_{\text{groups}} \ge 2$ (and matching the default `fit_unified_offset(...)` whenever $n_{\text{groups}} \ge 4$).
