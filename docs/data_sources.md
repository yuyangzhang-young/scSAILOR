# Data sources and licences

## Source datasets

The repository does not redistribute the raw screens. The references and licence labels below follow the study records.

| Dataset | Source | Licence |
|---|---|---|
| Tahoe-100M | Hugging Face `tahoebio/Tahoe-100M`; Zhang et al., Cell 2026, doi:10.1016/j.cell.2026.08.035 | CC0 1.0 |
| GSE306429 | GEO GSE306429; DeMeo et al., Science 2025, doi:10.1126/science.adi8577 | GEO terms |
| MIX-seq 24h | McFarland et al., Nat Commun 2020, doi:10.1038/s41467-020-17440-w; scPerturb harmonised `.h5ad` on Zenodo doi:10.5281/zenodo.10044268 (`McFarlandTsherniak2020.h5ad`, `SHA-256: 94a7240047b9ce6822dc2aa1e7a66c1fd8b00be842e5a95fc72cbeb6f2834d2c`) | CC BY 4.0 |
| Parse PBMC | Parse Biosciences, "10 million human PBMCs in a single experiment"; Oesinghaus et al., bioRxiv 2025, doi:10.64898/2025.12.12.693897 | CC BY-NC 4.0 |
| Replogle–Nadig | figshare+ doi:10.25452/figshare.plus.20029387.v1 (K562, RPE1; Replogle et al., Cell 2022, doi:10.1016/j.cell.2022.05.013); GEO GSE264667 (HepG2, Jurkat; Nadig et al., Nat Genet 2025, doi:10.1038/s41588-025-02169-3) | CC BY 4.0; GEO terms |
| Jiang et al. | Zenodo doi:10.5281/zenodo.14035992 (v2.0); Jiang et al., Nat Cell Biol 2025, doi:10.1038/s41556-025-01622-z | CC BY 4.0 |

## Archived analysis data

The six reserved Zenodo records hold both the November baseline archive ([`reproduce/data/MANIFEST.tsv`](../reproduce/data/MANIFEST.tsv)) and the additive December 2026 pre-submission supplements (`2026-12-16`, `2026-12-18`, `2026-12-19`, Follow-Up Tasks 1–2 `r02`, and Step-Further Experiments A–C `r04` of 20 December 2026, indexed together in `MANIFEST_ALL_RECORDS_THROUGH_20261220.tsv` inside Record 1 `tables`). A listed DOI does not guarantee anonymous access while drafts remain unpublished for peer review.

| Record | Contents | DOI |
|---|---|---|
| `tables` | Reference tables for archived workflows plus December 2026 post-hoc upgrade, extended-training (`Supplementary Table 18b`), three pre-submission analyses, Follow-Up Tasks 1–2 (`r02`), Step-Further Experiments A–C (`r04`, strictly partitioned `CC BY 4.0` vs `CC BY-NC 4.0`), and cumulative manifests | [10.5281/zenodo.23997774](https://doi.org/10.5281/zenodo.23997774) |
| `inputs` | Control-cell inputs, measured targets, synthetic-answer instances, run records, GSE306429 Fold 1–3 inputs & held-out truths, deterministic 3-fold MIX-seq 24h derived pseudobulk arrays, and Parse PBMC donor-arm references (`CC BY-NC 4.0`) | [10.5281/zenodo.24210211](https://doi.org/10.5281/zenodo.24210211) |
| `other-screens` | Saved predictions on GSE306429 (including all 80 Fold 1–3 held-out unit prediction slices across 6 architectures), Parse PBMC, Replogle–Nadig, and Jiang et al. | [10.5281/zenodo.24212188](https://doi.org/10.5281/zenodo.24212188) |
| `tahoe-100m-control-use-and-probes` | Saved predictions on Tahoe-100M: control use and fixed-weight probes | [10.5281/zenodo.24212190](https://doi.org/10.5281/zenodo.24212190) |
| `tahoe-100m-repairs` | Saved predictions on Tahoe-100M: restoring changes | [10.5281/zenodo.24212192](https://doi.org/10.5281/zenodo.24212192) |
| `tahoe-100m-retraining` | Saved predictions on Tahoe-100M: retraining with replaced targets, control-size sweep, and extended-training (`2x`–`4x` updates) grids | [10.5281/zenodo.24238767](https://doi.org/10.5281/zenodo.24238767) |

The archive and repository strictly isolate Parse PBMC derivatives under **CC BY-NC 4.0** and assign **CC BY 4.0** to all other analysis tables and non-Parse archives. The records for State predictions cite Adduri et al., Cell 2026, doi:10.1016/j.cell.2026.07.052. The gene sets are MSigDB Hallmark 2025.1.Hs (Liberzon et al., Cell Systems 2015, doi:10.1016/j.cels.2015.12.004; CC BY 4.0), and the gene symbols are from HGNC (CC0).

For the upstream model code, see [third-party licences and notices](../third_party/README.md).
