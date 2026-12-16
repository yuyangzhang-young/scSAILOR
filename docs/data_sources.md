# Data sources and licences

## Source datasets

The repository does not redistribute the raw screens. The references and licence labels below follow the study records.

| Dataset | Source | Licence |
|---|---|---|
| Tahoe-100M | Hugging Face `tahoebio/Tahoe-100M`; Zhang et al., Cell 2026, doi:10.1016/j.cell.2026.08.035 | CC0 1.0 |
| GSE306429 | GEO GSE306429; DeMeo et al., Science 2025, doi:10.1126/science.adi8577 | GEO terms |
| Parse PBMC | Parse Biosciences, "10 million human PBMCs in a single experiment"; Oesinghaus et al., bioRxiv 2025, doi:10.64898/2025.12.12.693897 | CC BY-NC 4.0 |
| Replogle–Nadig | figshare+ doi:10.25452/figshare.plus.20029387.v1 (K562, RPE1; Replogle et al., Cell 2022, doi:10.1016/j.cell.2022.05.013); GEO GSE264667 (HepG2, Jurkat; Nadig et al., Nat Genet 2025, doi:10.1038/s41588-025-02169-3) | CC BY 4.0; GEO terms |
| Jiang et al. | Zenodo doi:10.5281/zenodo.14035992 (v2.0); Jiang et al., Nat Cell Biol 2025, doi:10.1038/s41556-025-01622-z | CC BY 4.0 |

## Archived analysis data

These identifiers correspond to the November [file manifest](../reproduce/data/MANIFEST.tsv) and the record names accepted by [the fetch command](../reproduce/README.md#inputs). A listed identifier does not guarantee anonymous access. The separate [December figure inputs](../reproduce/README.md#december-figure-checks) have different layouts and coverage.

| Record | Contents | DOI |
|---|---|---|
| `tables` | Reference tables for the archived workflows | [10.5281/zenodo.23997774](https://doi.org/10.5281/zenodo.23997774) |
| `inputs` | The inputs drawn from each dataset's control cells, the measured targets, the synthetic-answer instances, the saved per-fit scores and the run records | [10.5281/zenodo.24210211](https://doi.org/10.5281/zenodo.24210211) |
| `other-screens` | The models' saved predictions on GSE306429, Parse PBMC and the genetic screens | [10.5281/zenodo.24212188](https://doi.org/10.5281/zenodo.24212188) |
| `tahoe-100m-control-use-and-probes` | The models' saved predictions on Tahoe-100M: control use and fixed-weight probes | [10.5281/zenodo.24212190](https://doi.org/10.5281/zenodo.24212190) |
| `tahoe-100m-repairs` | The models' saved predictions on Tahoe-100M: the restoring changes | [10.5281/zenodo.24212192](https://doi.org/10.5281/zenodo.24212192) |
| `tahoe-100m-retraining` | The models' saved predictions on Tahoe-100M: retraining with replaced targets | [10.5281/zenodo.24238767](https://doi.org/10.5281/zenodo.24238767) |

The archive assigns CC BY-NC 4.0 to Parse PBMC derivatives and CC BY 4.0 to the remaining files. The records for State predictions cite Adduri et al., Cell 2026, doi:10.1016/j.cell.2026.07.052. The gene sets are MSigDB Hallmark 2025.1.Hs (Liberzon et al., Cell Systems 2015, doi:10.1016/j.cels.2015.12.004; CC BY 4.0), and the gene symbols are from HGNC (CC0).

For the upstream model code, see [third-party licences and notices](../third_party/README.md).
