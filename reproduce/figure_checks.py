"""Recompute selected December figure summaries from processed tables, without fitting models."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = [31002, 31003, 31004]
TILE = ["screen", "model", "level", "cue", "effect"]


def read(path):
    return pd.read_csv(path, sep="," if path.suffix == ".csv" else "\t", float_precision="round_trip")


def compare(computed, reference, tolerance=1e-10):
    """Require the same keys and numeric values, allowing for rounding in the source files."""
    pd.testing.assert_frame_equal(computed.sort_index(), reference[computed.columns].sort_index(),
                                  check_dtype=False, rtol=0, atol=tolerance)


def check_lines(source):
    units = read(source / "Fig1ab_units.tsv")
    available = units.loc[units.available == 1].copy()
    columns = [f"State_plate{plate}_seed{seed}" for plate in (6, 14) for seed in SEEDS]
    available["State"] = available[columns].mean(axis=1, skipna=False)
    available = available.rename(columns={"measured_plate6": "plate6", "measured_plate14": "plate14"})
    keys = ["fold", "cell_line_id"]
    values = ["plate6", "plate14", "State"]
    if available[values].isna().any().any() or available.duplicated(keys + ["program", "p_code"]).any():
        raise ValueError("Missing measurement or duplicate drug–program pair in Fig1ab_units")
    lines = available.groupby(keys)[values].mean()
    ranks = lines.groupby(level="fold").rank(ascending=False).add_prefix("rank_")
    compare(lines.join(ranks), read(source / "Fig1b.tsv").set_index(keys))
    paired = available[available.fold == "F1"].set_index(["cell_line", "program", "p_code"])[values]
    delta = paired.loc["SW480"] - paired.loc["HepG2/C3A"]
    compare(delta.add_prefix("difference_"), read(source / "Fig1a.tsv").set_index(["program", "p_code"]))
    reversed_pairs = (delta.plate6 > 0) & (delta.plate14 > 0) & (delta.State < 0)
    print(f"Fig. 1a,b  {reversed_pairs.sum()}/{len(delta)} reversals for SW480 vs HepG2/C3A, {len(lines)} lines")


def original_fits(table, keys):
    if table.empty or table[keys].isna().any().any():
        raise ValueError("Expected rows with complete grouping keys")
    grouped = table.groupby(keys)
    if not grouped.seed.apply(lambda values: sorted(values) == SEEDS).all():
        raise ValueError(f"Each fold must contain the original seeds {SEEDS} exactly once")
    return grouped


def check_cpa(folder):
    fits = read(folder / "CPA_fixed_weights.tsv")
    keys = ["lines", "substitution"]
    metrics = ["prediction_change_pct", "total_pct", "common_pct", "contrast_pct"]
    if not np.isfinite(fits[metrics]).all().all():
        raise ValueError("Expected finite CPA changes")
    folds = original_fits(fits, keys + ["fold"])[metrics].mean()
    if not (folds.groupby(level=keys).size() == 3).all():
        raise ValueError("Expected three folds per CPA substitution and split")
    summary = folds.groupby(level=keys).mean()
    # Per-fit changes are given to three decimals and summary changes to four.
    compare(summary, read(folder / "CPA_summary.tsv").set_index(keys), tolerance=0.00055)
    print("Fig. 2g  CPA with fixed weights, held-out changes (% of total baseline MSE)")
    print(summary.loc["Held-out"].round(5).to_string())


def assay_tiles(scores):
    """Use each original seed once, including flagged runs, then give each available fold equal weight."""
    if (scores.true_energy <= 0).any() or not np.isfinite(scores[["true_energy", "squared_error", "Q"]]).all().all():
        raise ValueError("Expected finite scores and positive target energy")
    q = 1 - scores.squared_error / scores.true_energy
    np.testing.assert_allclose(q, scores.Q, rtol=0, atol=1e-10)
    grouped = original_fits(scores.assign(Q=q), TILE + ["fold"])
    folds = grouped.Q.mean().reset_index()
    return folds.groupby(TILE).agg(Q=("Q", "mean"), folds=("fold", " ".join))


def pooled_increases(changes):
    """Pool normalized MSE increases across selected changes. Negative controls are excluded."""
    selected = changes[changes.role == "selected"]
    if not np.isfinite(selected[["common_pct", "total_pct"]]).all().all():
        raise ValueError("Expected finite common and total MSE changes")
    increases = selected[selected.total_pct > 0]
    return dict(selected=len(selected), increased=len(increases),
                common_at_least_half=int((increases.common_pct >= increases.total_pct / 2).sum()),
                pooled_common_share_from_rows=increases.common_pct.sum() / increases.total_pct.sum()
                if len(increases) else np.nan)


def check_data(data):
    source = data / "Source_Data"
    check_lines(source)
    check_cpa(data / "Supplementary_Data_1")
    for panel in ("Fig3c", "FigS3b"):
        scores = read(source / f"{panel}.tsv")
        tiles = assay_tiles(scores)
        compare(tiles, read(source / f"{panel}_tiles.tsv").set_index(TILE))
        print(f"{panel}  {len(scores)} scores, {len(tiles)} half-tiles")
    folder = data / "Supplementary_Data_3"
    changes = read(folder / "Fig4d_changes.tsv")
    rows = {screen: pooled_increases(group) for screen, group in changes.groupby("screen")}
    rows["All screens"] = pooled_increases(changes)
    result = pd.DataFrame.from_dict(rows, orient="index").rename_axis("screen")
    compare(result, read(folder / "Fig4d_summary.tsv").set_index("screen"))
    print("Fig. 4d")
    print(result.to_string())


def target_ranks(targets, reference=None):
    """Summarize the individual fits before any reader is applied."""
    ranking = targets[targets.metric == "Test A ranking"]
    wide = ranking.set_index(["model", "fold", "target"], verify_integrity=True)[list(map(str, SEEDS))]
    if wide.empty or not np.isfinite(wide).all().all():
        raise ValueError("Missing rank correlation for a training seed")
    if reference is not None:
        # Supplementary Fig. 6 lists each fit separately, with manuscript labels.
        ref = reference[reference.reader == "No reader"].copy()
        ref["model"] = ref.model.replace({"Summary": "Summary-statistics"})
        ref["target"] = ref.training_target.str.lower().replace({"original": "original recipe"})
        ref["seed"] = ref.seed.astype(str)
        expected = ref.pivot(index=["model", "fold", "target"], columns="seed", values="cross_plate_rho")
        compare(wide.rename_axis(columns="seed"), expected)
    return wide.stack().groupby(level="target").agg(mean_rho="mean", positive=lambda x: (x > 0).sum(), fits="size")


def check_rankings(scripts):
    ranks = target_ranks(read(scripts / "fig5/source_data/d_targets.csv"),
                         read(scripts / "supplement/s1268/data/s6.csv"))
    print("Fig. 5f  Cross-plate ranks by training target")
    print(ranks.to_string())
    folder = scripts / "fig6/sources"
    matched = read(folder / "bce_matched.tsv").set_index(["fold", "model"], verify_integrity=True)
    columns = {"rho_calibrated": "C", "rho_cal_expression": "CX", "rho_cal_expression_lineage": "CR"}
    if not (matched.groupby(level="fold").size() == 4).all() or not np.isfinite(matched[list(columns)]).all().all():
        raise ValueError("Expected four matched models with finite ranks per fold")
    by_fold = matched[list(columns)].rename(columns=columns).groupby(level="fold").mean()
    by_fold.loc["mean"] = by_fold.mean()
    # The model-level correlations were saved to six significant figures.
    compare(by_fold, read(folder / "e_by_fold.tsv").set_index("fold"), tolerance=1e-6)
    print("Fig. 6e  Calibration, expression reader, expression and lineage reader")
    print(by_fold.to_string())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="processed Data directory for Figs. 1–4 and S3b")
    parser.add_argument("--figures", type=Path, help="figure scripts directory for Figs. 5f and 6e")
    args = parser.parse_args(argv)
    if not (args.data or args.figures):
        parser.error("supply --data, --figures or both")
    if args.data:
        check_data(args.data)
    if args.figures:
        check_rankings(args.figures)


if __name__ == "__main__":
    main()
