"""Small examples for the processed-data checks. No study files are needed."""
import pandas as pd
import pytest

from reproduce.figure_checks import assay_tiles, check_cpa, pooled_increases, target_ranks


def scores():
    return pd.DataFrame([
        dict(screen="example", model="Attention", level="+Var", cue="shift", effect="shared",
             fold=fold, seed=seed, true_energy=2., squared_error=error, Q=1 - error / 2)
        for fold, error in [("F1", 0.), ("F2", 2.)] for seed in [31002, 31003, 31004]
    ])


def test_tiles_use_all_original_seeds_including_zero_recovery():
    table = scores()
    table.loc[0, ["squared_error", "Q"]] = [4., -1.]
    tile = assay_tiles(table).iloc[0]
    assert tile["Q"] == pytest.approx(1 / 6)
    assert tile["folds"] == "F1 F2"


@pytest.mark.parametrize("seed", [31003, 31005])
def test_reject_duplicate_or_replaced_seed(seed):
    table = scores()
    table.loc[0, "seed"] = seed
    with pytest.raises(ValueError, match="seeds"):
        assay_tiles(table)


def test_reject_inconsistent_recovery():
    table = scores()
    table.loc[1, "Q"] = .8
    with pytest.raises(AssertionError):
        assay_tiles(table)


def test_pool_only_selected_increases_as_ratio_of_sums():
    table = pd.DataFrame({"role": ["selected"] * 3 + ["negative control"],
                          "total_pct": [1., 3., -1., 4.], "common_pct": [0., 3., -1., 0.]})
    result = pooled_increases(table)
    assert result["selected"] == 3
    assert result["increased"] == 2
    assert result["common_at_least_half"] == 1
    assert result["pooled_common_share_from_rows"] == .75


def test_target_rank_counts_individual_seeds():
    table = pd.DataFrame([dict(model="Summary", fold="F1", target="original recipe",
                               metric="Test A ranking", **{"31002": -.5, "31003": 0., "31004": .2})])
    result = target_ranks(table).iloc[0]
    assert result["positive"] == 1
    assert result["mean_rho"] == pytest.approx(-.1)


def test_reject_missing_cpa_seed(tmp_path):
    rows = [dict(lines="Training", substitution="Identical rows", fold="F1", seed=s,
                 prediction_change_pct=1., total_pct=1., common_pct=1., contrast_pct=0.)
            for s in (31002, 31003)]
    pd.DataFrame(rows).to_csv(tmp_path / "CPA_fixed_weights.tsv", sep="\t", index=False)
    with pytest.raises(ValueError, match="seeds"):
        check_cpa(tmp_path)


def test_reject_missing_change_component():
    changes = pd.DataFrame({"role": ["selected"], "total_pct": [1.], "common_pct": [float("nan")]})
    with pytest.raises(ValueError, match="finite"):
        pooled_increases(changes)
