"""Positive-only pull subtraction diagnostic on the 21 dual-criterion Hallmark programs.

Reads the saved ``fig5c_summary.csv``, ``fig5c_by_fold.csv`` and ``fig5c_by_seed.csv``
tables produced for State (+Var) across the 21 dual-criterion Hallmark programs and
applies the positive-only gate (subtracting the estimated pull only when
``pull_slope > 0``) at the program-mean, fold and seed levels.

Usage:

    python -m reproduce.posthoc_upgrade.positive_pull \\
        --fig5c-dir /path/to/fig5c-state-pull-run \\
        --out-dir /path/to/output
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from scsailor.resolution.unified_offset import gate_positive_pull


def summarize_group(df: pd.DataFrame, label: str, rule: str, rev_col: str, rho_col: str) -> dict:
    """Compute reversal-fraction and rank-correlation summary statistics for one slice."""
    drev = df[rev_col] - df["reversal_fraction_original"]
    drho = df[rho_col] - df["rho_original"]
    r_p, p_p = pearsonr(df["pull_slope"], df["delta_reversal_fraction"]) if len(df) >= 3 else (np.nan, np.nan)
    r_s, p_s = spearmanr(df["pull_slope"], df["delta_reversal_fraction"]) if len(df) >= 3 else (np.nan, np.nan)
    r_prho, _ = pearsonr(df["pull_slope"], df["delta_rho"]) if len(df) >= 3 else (np.nan, np.nan)
    tol = 1e-15
    return {
        "group": label,
        "n": int(len(df)),
        "rule": rule,
        "rev_orig_mean": float(df["reversal_fraction_original"].mean()),
        "rev_new_mean": float(df[rev_col].mean()),
        "delta_rev_mean": float(drev.mean()),
        "delta_rev_median": float(drev.median()),
        "rev_improved": int((drev < -tol).sum()),
        "rev_unchanged": int((drev.abs() <= tol).sum()),
        "rev_worsened": int((drev > tol).sum()),
        "rev_worst_delta": float(drev.max()),
        "rev_best_delta": float(drev.min()),
        "rho_orig_mean": float(df["rho_original"].mean()),
        "rho_new_mean": float(df[rho_col].mean()),
        "delta_rho_mean": float(drho.mean()),
        "rho_improved": int((drho > tol).sum()),
        "rho_unchanged": int((drho.abs() <= tol).sum()),
        "rho_worsened": int((drho < -tol).sum()),
        "pearson_r_slope_drev_signed": float(r_p),
        "pearson_p_slope_drev_signed": float(p_p),
        "spearman_r_slope_drev_signed": float(r_s),
        "spearman_p_slope_drev_signed": float(p_s),
        "pearson_r_slope_drho_signed": float(r_prho),
    }


def run(fig5c_dir: Path, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the positive-only pull diagnostic and write the two output CSV tables."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df_sum = pd.read_csv(fig5c_dir / "fig5c_summary.csv", float_precision="round_trip")
    df_fold = pd.read_csv(fig5c_dir / "fig5c_by_fold.csv", float_precision="round_trip")
    df_seed = pd.read_csv(fig5c_dir / "fig5c_by_seed.csv", float_precision="round_trip")

    if len(df_sum) != 21 or len(df_fold) != 63 or len(df_seed) != 189:
        raise ValueError(
            f"Unexpected row counts: summary={len(df_sum)}, fold={len(df_fold)}, seed={len(df_seed)}"
        )
    cd_map = dict(zip(df_sum["program"], df_sum["cell_division"].astype(bool)))

    # 1. Program-mean level gating
    df_sum["rev_pos_only_prog"] = gate_positive_pull(
        df_sum["pull_slope"], df_sum["reversal_fraction_original"], df_sum["reversal_fraction_without_pull"]
    )
    df_sum["rho_pos_only_prog"] = gate_positive_pull(
        df_sum["pull_slope"], df_sum["rho_original"], df_sum["rho_without_pull"]
    )

    # 2. Fold-level gating (reported as primary in the manuscript)
    df_fold["cell_division"] = df_fold["program"].map(cd_map)
    df_fold["rev_pos_only_fold"] = gate_positive_pull(
        df_fold["pull_slope"], df_fold["reversal_fraction_original"], df_fold["reversal_fraction_without_pull"]
    )
    df_fold["rho_pos_only_fold"] = gate_positive_pull(
        df_fold["pull_slope"], df_fold["rho_original"], df_fold["rho_without_pull"]
    )
    fold_agg = df_fold.groupby("program", as_index=False)[["rev_pos_only_fold", "rho_pos_only_fold"]].mean()
    df_sum = df_sum.merge(fold_agg, on="program", how="left")

    # 3. Seed-level gating
    df_seed["cell_division"] = df_seed["program"].map(cd_map)
    df_seed["rev_pos_only_seed"] = gate_positive_pull(
        df_seed["pull_slope"], df_seed["reversal_fraction_original"], df_seed["reversal_fraction_without_pull"]
    )
    df_seed["rho_pos_only_seed"] = gate_positive_pull(
        df_seed["pull_slope"], df_seed["rho_original"], df_seed["rho_without_pull"]
    )
    seed_agg = (
        df_seed.groupby(["program", "fold"], as_index=False)[["rev_pos_only_seed", "rho_pos_only_seed"]]
        .mean()
        .groupby("program", as_index=False)[["rev_pos_only_seed", "rho_pos_only_seed"]]
        .mean()
    )
    df_sum = df_sum.merge(seed_agg, on="program", how="left")

    df_sum["n_folds_slope_pos"] = df_sum["program"].map(
        df_fold.assign(pos=df_fold["pull_slope"] > 0.0).groupby("program")["pos"].sum()
    )
    df_sum["delta_rev_pos_prog"] = df_sum["rev_pos_only_prog"] - df_sum["reversal_fraction_original"]
    df_sum["delta_rev_pos_fold"] = df_sum["rev_pos_only_fold"] - df_sum["reversal_fraction_original"]
    df_sum["delta_rev_pos_seed"] = df_sum["rev_pos_only_seed"] - df_sum["reversal_fraction_original"]

    rows = []
    for glabel, gdf in [
        ("cell_division_3", df_sum[df_sum["cell_division"]]),
        ("other_18", df_sum[~df_sum["cell_division"]]),
        ("all_21", df_sum),
    ]:
        for rname, rvc, rhc in [
            ("orig", "reversal_fraction_original", "rho_original"),
            ("sub_signed", "reversal_fraction_without_pull", "rho_without_pull"),
            ("sub_pos_only_prog", "rev_pos_only_prog", "rho_pos_only_prog"),
            ("sub_pos_only_fold", "rev_pos_only_fold", "rho_pos_only_fold"),
            ("sub_pos_only_seed", "rev_pos_only_seed", "rho_pos_only_seed"),
        ]:
            rows.append(summarize_group(gdf, glabel, rname, rvc, rhc))

    for glabel, gdf in [
        ("cell_division_9fold", df_fold[df_fold["cell_division"]]),
        ("other_54fold", df_fold[~df_fold["cell_division"]]),
        ("all_63fold", df_fold),
    ]:
        for rname, rvc, rhc in [
            ("orig", "reversal_fraction_original", "rho_original"),
            ("sub_signed", "reversal_fraction_without_pull", "rho_without_pull"),
            ("sub_pos_only_fold", "rev_pos_only_fold", "rho_pos_only_fold"),
        ]:
            rows.append(summarize_group(gdf, glabel, rname, rvc, rhc))

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "expA_summary.csv", index=False)
    df_sum.to_csv(out_dir / "expA_per_program_21.csv", index=False)
    return res, df_sum


def main() -> None:
    parser = argparse.ArgumentParser(description="Positive-only pull subtraction diagnostic.")
    parser.add_argument("--fig5c-dir", type=Path, required=True, help="Directory holding fig5c_*.csv files.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory where output CSVs are written.")
    args = parser.parse_args()
    run(args.fig5c_dir, args.out_dir)


if __name__ == "__main__":
    main()
