# Reproducing scSAILOR analyses

Run these commands from the repository root. The Python package lives in `src/scsailor/`. The example and the analysis commands live alongside it in the checkout.

## December figure checks

[`figure_checks.py`](figure_checks.py) recomputes selected summaries from processed scores. It prints the results and compares them to reference tables where available. It runs on a CPU with the base package dependencies. Either input directory can be used independently.

```bash
python -m pip install -e .
python -m reproduce.figure_checks --data /path/to/Data
python -m reproduce.figure_checks --figures /path/to/figure-project/scripts
```

Use the **processed supporting data** directory containing `Source_Data/`, `Supplementary_Data_1/` and `Supplementary_Data_3/` for `--data`. Use the **figure project's scripts** directory containing `fig5/`, `fig6/` and `supplement/` for `--figures`. These directories come from the 16 December 2026 supporting data and figure project. They are outside this checkout. The archive command below does not create them. The checks read existing files and leave the inputs unchanged. Model training, prediction and rendering are separate steps.

| Panel | Inputs relative to the indicated directory | What is recomputed |
|---|---|---|
| 1a,b | `--data` · `Source_Data/Fig1ab_units.tsv` | Average six State predictions per available line and pair. Compare SW480 with HepG2/C3A and rank lines within each fold. Check against `Fig1a.tsv` and `Fig1b.tsv`. |
| 2g | `--data` · `Supplementary_Data_1/CPA_fixed_weights.tsv` | Average seeds within fold, then folds, for the two fixed-weight substitutions. Check `CPA_summary.tsv` allowing for independent rounding. The separate-fits comparison is outside this check. |
| 3c, S3b | `--data` · `Source_Data/Fig3c.tsv` and `FigS3b.tsv` | Recalculate Q for each seed, average within fold and then across available folds, and check Q and fold membership in the corresponding `*_tiles.tsv` files. |
| 4d | `--data` · `Supplementary_Data_3/Fig4d_changes.tsv` | For selected changes with increased MSE, divide the sum of common changes by the sum of total changes. Check the counts and the share calculated from archived rows in `Fig4d_summary.tsv`. |
| 5f | `--figures` · `fig5/source_data/d_targets.csv` | Check individual correlations against `supplement/s1268/data/s6.csv`. Report mean cross-plate Spearman correlation and the count of positive correlations across individual fits for each training target. Compare the printed values with the no-reader rows of Supplementary Table 8. |
| 6e | `--figures` · `fig6/sources/bce_matched.tsv` | Average matched model results within each fold for calibration and both readers. Check fold means and their overall mean against `e_by_fold.tsv`. |

**Assay conventions.** The primary comparison retains all three original seeds (31002, 31003, 31004), including low-amplitude fits. Retries belong to the sensitivity analysis. Parse PBMC includes G1–G3 for Summary and DeepSets and G1 alone for Attention, State and CPA. The two genetic screens each contribute two selected folds. An unavailable combination has no score.

## Post-hoc upgrade diagnostics & follow-up verification

[`posthoc_upgrade/README.md`](posthoc_upgrade/README.md) documents:

- `python -m reproduce.posthoc_upgrade.verify_frozen_estimator` — automated verification of the frozen five-scalar estimator (`scsailor.resolution.unified_offset`, release `v0.2.1`), bundled SHA-256 manifests, `CHECKS.json` invariants, and optional live re-execution against Zenodo Record 2 (`GSE306429` and `MIX-seq` 24h);
- `python -m reproduce.posthoc_upgrade.positive_pull` — the positive-only pull-subtraction diagnostic on the 21 dual-criterion Hallmark programs;
- licence-partitioned result tables, point-level plotting source CSVs, and path-scrubbed public analysis scripts in `reproduce/posthoc_upgrade/results/` and `reproduce/posthoc_upgrade/scripts/`.

## November archive

The archived workflows below preserve the [November analysis snapshot](https://github.com/yuyangzhang-young/scSAILOR/tree/d14739051e5d42fb3d4c6b8180a3211246eab593). Results, panel and supplementary table numbers inside those workflows refer to that snapshot. In particular, the archived assay excludes some low-amplitude fits and uses lower-rate retries where available.

### Inputs

The [data manifest](data/MANIFEST.tsv) lists file names, byte sizes, SHA-256 checksums, archives, record IDs and licences. The [folder index](data/FOLDERS.tsv) describes the extracted layout. See [data sources](../docs/data_sources.md) for raw dataset references and the six Zenodo identifiers.

Use Python 3.11 for the archived [analysis environment](../requirements/analysis.txt). Install `tar` and `zstd` (1.4 or later) for extraction. Full extraction needs about **385 GB** for distinct files, plus space for archives and outputs. Start with one case (18 files, about 0.62 GB extracted).

```bash
python -m pip install -e ".[test]" -r requirements/analysis.txt
python -m reproduce.fetch --root DATA --records inputs --archives replogle-nadig-jiang-one-case
python -m reproduce.origin_resolution.one_case --data DATA --out OUT
```

Online fetching requires a publicly accessible record. If you have the archives, append `--local /path/to/archives` to the fetch command to unpack them offline. The local route checks extracted files against the manifest. A fresh online download also checks the archive MD5 supplied by Zenodo. The one-case command compares its outputs against [the bundled reference files](origin_resolution/one_case_expected/).

### Table workflows

For the full archive, use `python -m reproduce.fetch --root DATA` only when all six records are accessible and there is sufficient disk space. Limit records with `--records` and archive name prefixes with `--archives`. Keep the input and output directories separate.

| Archived analysis | Command from the repository root |
|---|---|
| [Information ladder](ladder/README.md) | `python -m reproduce.ladder.tables --data DATA --out OUT --compare DATA` |
| [Synthetic-answer assay](assay/README.md) | `python -m reproduce.assay.tables --data DATA --out OUT --compare DATA` |
| [Information localization](information_localization/README.md) | `python -m reproduce.information_localization.tables --data DATA --out OUT --compare DATA` |
| [Origin resolution](origin_resolution/README.md) | `python -m reproduce.origin_resolution.results --row all --data DATA --out OUT --compare DATA` |
| [Memorization and readers](memorization/README.md) | `python -m reproduce.memorization.tables --data DATA --out OUT --compare DATA` |

The comparison reports `equal`, `DIFFERS` or `not deposited` for each output. Investigate differences numerically, since floating-point results may vary by CPU. To train models, see the [model environment](../requirements/models.txt), [assay settings](assay/study.py), [published model adapters](published_models/README.md) and [retraining workflow](memorization/README.md). GPU runs can differ across executions.
