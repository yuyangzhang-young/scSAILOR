# scSAILOR

[![Tests](https://github.com/yuyangzhang-young/scSAILOR/actions/workflows/tests.yml/badge.svg)](https://github.com/yuyangzhang-young/scSAILOR/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

**How can a model predict the right direction of a drug response in two cell lines and still rank them in the wrong order?**

scSAILOR traces how single-cell perturbation models use baseline gene expression from untreated cells. It tests which features a model learns, separates errors shared across perturbations from errors in the differences between them, and measures how changes to training affect predictions on held-out cell populations.

[![scSAILOR compares input statistics, tests recovery on paired inputs, and measures common and contrast errors on held-out data.](docs/images/scsailor-overview.svg)](docs/images/scsailor-overview.svg)

[Run the example](#run-the-cpu-example) · [Use your own model](examples/README.md) · [Explore the methods](docs/components.md) · [Check the figures](reproduce/README.md)

## What scSAILOR measures

A model can add the same erroneous correction to every drug response in a cell line. That error cancels when comparing two drugs within the line. When the correction differs between lines, it can reverse their ranking for the same drug. Overall mean squared error (MSE) can hide this distinction.

| Question | How to test it |
|---|---|
| Which baseline features are available to the model? | Use the [information ladder](docs/components.md#the-information-ladder) to represent the same cells by gene means, means and variances, marginal distributions, depth-stratified distributions or intact profiles. |
| Can the model learn a specified response to a feature? | In the [synthetic-answer assay](docs/components.md#the-synthetic-answer-assay), change one feature in paired inputs. Compare the predicted change with the prescribed change, separately for effects shared across perturbations and effects specific to individual perturbations. |
| Where does learning fail? | Use [information localization](docs/components.md#information-localization) to retrain selected parts of the model from different starting points and measure recovery. |
| Does better recovery help on measured data? | Test the same training change in separate fits to measured responses. Compare [common and contrast errors](src/scsailor/natural/score.py), calibration and rankings on held-out populations. |
| Can a model's shared offset be replaced post hoc? | Use the [unified five-scalar offset estimator](docs/unified_offset.md) (`scsailor.resolution.unified_offset`) to swap perturbation-shared corrections using only untreated profiles and training offsets, with no lineage labels or PyTorch. |

The assay reports recovery **Q = 1 − squared error / target energy** for the paired half-differences. Exact recovery gives 1, predicting no change gives 0, and reversing a change at its original magnitude gives −3.

## Run the CPU example

Use Python 3.11 or later. The example generates its own inputs and runs a small PyTorch network. It needs no study data, pretrained weights or GPU.

```bash
git clone https://github.com/yuyangzhang-young/scSAILOR.git
cd scSAILOR
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[torch,test]"
python examples/quickstart.py --out quickstart-run
```

Use a fresh output directory for each run. The example writes recovery scores to `quickstart-run/assay/scores/SCORES.json`, records two training curves under `quickstart-run/localization/`, and prints which changes pass a calibration rule. The short training budget and simulated data illustrate the workflow. Recovery can stay close to zero.

For a faster installation check, run `python -m pytest -q tests/test_quickstart.py`. Run the full test suite with `python -m pytest -q`. For analysis alone, `python -m pip install -e .` installs NumPy, SciPy, pandas and h5py without PyTorch, and `python examples/unified_offset_example.py` runs the PyTorch-free shared-offset example in under a second.

## Use your own data

Start with the [example guide](examples/README.md) and [input formats](docs/data_contract.md). Replace the control cells and measured responses, implement the model interface, and supply predictions for calibration and held-out populations. Keep those populations separate when selecting a change.

The package includes [Summary, DeepSets and Attention](src/scsailor/models/). The [State, CPA and PrePR-CT adapters](reproduce/published_models/README.md) use separate, versioned upstream code. Attention and State are distinct models.

## Reproduce the analyses

The December 2026 manuscript *Tracing how single-cell perturbation models use and misuse untreated gene expression with scSAILOR* uses six main figures. The [reproduction guide](reproduce/README.md) maps them to inputs, commands and checks.

| Goal | Start here |
|---|---|
| Recalculate selected panel summaries from processed data | [December figure checks](reproduce/README.md#december-figure-checks) for Figs. 1–6 and Supplementary Fig. 3b |
| Verify the frozen five-scalar estimator & follow-up tables | [Frozen estimator specification](docs/unified_offset.md) (`v0.2.2`) and [post-hoc upgrade bundle](reproduce/posthoc_upgrade/README.md) (`verify_frozen_estimator.py`, `positive_pull.py`, licence-partitioned result & plot source tables, and cleaned public scripts) |
| Rebuild the earlier analysis tables from saved scores and predictions | [November archive](reproduce/README.md#november-archive) with the original commands, record identifiers and checksums |
| Find source datasets and attribution | [Data sources and licences](docs/data_sources.md) |

The processed tables and figure inputs are separate from this repository. The November archive uses an earlier Results numbering and a different rule for flagged assay fits. Its six records alone cannot regenerate all December panels. The figure checks start from processed values and cover selected comparisons.

## Licence and citation

The original scSAILOR code is distributed under the [Apache License 2.0](LICENSE). [Third-party files](third_party/README.md) retain their own licences, including State's non-commercial terms and PrePR-CT's GPL v3.0. Dataset terms apply separately.

To cite the software, include the [repository URL](https://github.com/yuyangzhang-young/scSAILOR) and the exact revision used. Run `git rev-parse HEAD` in your checkout to obtain the commit ID.
