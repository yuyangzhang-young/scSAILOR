# Unified Five-Scalar Shared-Offset Replacement

`scsailor.resolution.unified_offset` implements a single, lineage-free post-hoc estimator that replaces a trained perturbation-response model's context-level (perturbation-shared) correction on held-out biological contexts. It uses only measured untreated control profiles and measured training-context offsets, with zero held-out test-set leakage and no PyTorch, Numba or scikit-learn dependencies.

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
- $`\hat{O}_{\text{global}, q}`$: unstandardised whole-transcriptome dual kernel ridge regression on stratum-centred untreated expression with **one shared scalar penalty** $`\lambda_2`$, using the trace-normalised linear kernel $`K = Z Z^\top / s`$ where $`s = n_{\text{ctx}}^{-1}\sum_{i=1}^{n_{\text{ctx}}} \|z_i\|_2^2`$ so $`\operatorname{tr}(K) = n_{\text{ctx}}`$.
- **Five scalars total** ($\lambda_1, \lambda_2, w_0, w_1, w_2$): both penalties are chosen by leave-one-group-out cross-validation (LOGO CV) on training contexts, and $(w_0, w_1, w_2)$ are fit by box-constrained non-negative least squares (NNLS) on out-of-fold predictions formed via **single-level LOGO selection coupling** (for each held-out group $g$, $\lambda^{(-g)}$ minimises the cumulative LOGO squared error minus group $g$'s contribution, rather than running a full two-level nested loop).

### Preventing inner-fold perturbation-mean leakage (`B-strict`)

Pass `refit_hook=make_refit_offset_hook(...)` so perturbation means are refit strictly on the remaining $n_{\text{groups}} - 1$ training groups inside every inner fold. This prevents a held-out training group from influencing its own validation offset and avoids negative leave-one-out shrinkage.

## Groups versus contexts across the four screens

The cross-validation unit is the independent biological **group** (`groups_tr`), while each group may contribute multiple **contexts** across crossed strata (`strata_tr`):

| Screen | Folds | Group unit | Stratum (count) | $n_{\text{groups}}$ / fold | $n_{\text{ctx}}$ / fold | Default $\hat{O}_{\text{global}}$ |
|---|---:|---|---|---:|---:|---|
| Tahoe-100M | 3 (`F1–F3`) | Cell line | Plate (2) | 28 | 56 | Active |
| Parse PBMC | 3 (`G1–G3`) | Donor | Cell type (3) | 8 | 24 | Active |
| Jiang et al. | 6 (`F1–F6`) | Cell line | Stimulus (5) | 5 | 25 | Active |
| Replogle–Nadig | 4 (`F1–F4`) | Cell line | Global (1) | 3 | 3 | Disabled ($\lambda_2 = \infty, w_2 = 0$) |

## Small-sample guard (`n >= 4`) and boundary warnings

By default, `fit_unified_offset` sets `min_groups_for_global=4`, disabling the whole-transcriptome term ($\lambda_2 = \infty, w_2 = 0$) whenever only 2–3 distinct training groups are available. At $n_{\text{groups}} = 3$, holding one group out leaves only two training groups (one centred degree of freedom per stratum), where single-level LOGO selection coupling can occasionally select the lowest grid penalty ($\lambda_2 = 10^{-3}$) and interpolate noise.

- **At $n_{\text{groups}} = 3$:** On the Tahoe-100M subsampling benchmark ($N = 200$ nested draws per fold, `B-strict`), the unguarded rule hits $\lambda_2 = 10^{-3}$ in `2/600` single-fold draws and spikes to `+8.94%` MSE vs the matched constant (`+4.33%` vs removal) on fold `F3`, draw `53`. Enabling the default guard removes that spike (`600/600` single-fold wins vs removal, worst `−3.47%`; `579/600` single-fold wins vs constant, 99th percentile `+0.22%`, worst `+0.56%`; `200/200` three-fold-averaged wins vs constant) and yields exact `0.00 pp` abstention ($w_0 = w_1 = w_2 = 0$) on all `4/4` folds of Replogle–Nadig.
- **At $n_{\text{groups}} \ge 4$:** Predictions are bit-identical (`0.00e+00` max difference) to the unguarded benchmark on all `12/12` full-screen folds (Tahoe-100M, Parse PBMC and Jiang et al.). On Tahoe-100M at $n_{\text{groups}} = 5$ ($N = 200$, `B-strict`), the estimator wins `598/600` single-fold draws vs constant (worst `+1.00%` on fold `F3`, draw `187`, $\lambda_2 = 0.562$), and `600/600` at $n = 8, 12, 20$ (`3/3` at $n = 28$).
- **Optional penalty floor (`lams_global`):** Instead of (or alongside) the `n >= 4` guard, callers can raise the lower bound of $\lambda_2$ without changing $\lambda_1$ (for example, `lams_global` starting at `0.1` caps the Tahoe $n = 3$ worst single-fold overshoot vs constant at `+0.99%`; starting at `1.0` caps it at `+0.56%` for $n = 3$ and `+0.43%` for $n = 5$).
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

## Related helpers in the same module

- `infer_stratum_ridge` / `infer_stratum_centroid`: infer held-out stratum labels strictly from training untreated control profiles (`infer_stratum_ridge` uses an intercept-centred response for both binary and multi-class strata).
- `shift_targets_input_relative`: compute `targets - (pool_control_mean - sampled_control_mean)` in double precision, matching `reproduce.memorization.retraining.input_relative`.
- `gate_positive_pull`: apply the positive-only pull-subtraction diagnostic (`pull_slope > 0`).
- `fit_predict_all_estimators`: reproduce the full family of unified estimator variants and leave-one-group-out gated baselines evaluated in the manuscript. Its `U3_shrink0_u1gl_unstd` key retains the **unguarded** `n_groups >= 2` benchmark, matching `fit_unified_offset(..., min_groups_for_global=2)` for all $n_{\text{groups}} \ge 2$ (and matching the default `fit_unified_offset(...)` whenever $n_{\text{groups}} \ge 4$).
