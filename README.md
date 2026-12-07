# scMetaBasin

**Mapping Competing Single-Cell Partitions and Boundaries via Exact Multi-View Consensus**

`scMetaBasin` is a Python framework for multi-view single-cell clustering that organises competing partitions into within-view basins and cross-view meta-basins, derives an exact quotient-space consensus partition, and localises ambiguous boundary cells at exact disagreement atoms.

---

## Repository Structure

This repository contains **pure source code** for two MIT-licensed Python packages:

- **`scmetabasin/`** — Core `scMetaBasin` (`v0.4.0`) library, five-view builder, command-line entry points (`scmetabasin`, `scmetabasin-build-fiveview`), usage examples (`examples/`), and unit tests (`tests/`).
- **`scmetabasin_extensions/`** — Companion scaling, multi-omic, and end-to-end command-line package (`scmetabasin-ext`) providing lean `.h5ad` streaming, approximate nearest-neighbour five-view graph construction, integrated-embedding (`--obsm`) input support, uniform PCA-anchored canonical ordering, uncapped exact-rational quotient-atom UPGMA consensus, local *K* + 1 boundary refinement, post-selection parametric negative-binomial split-null adjudication, bundled canonical seed-42 GAT weights, and unit tests (`tests/`).

> Full benchmark data, source data tables, and manuscript figure/table reproducibility scripts are archived separately at Zenodo (`https://doi.org/10.5281/zenodo.24002287`).

---

## Installation

Python 3.10 or later is required. Install both packages directly from source:

```bash
git clone https://github.com/wzygc/scMetaBasin.git
cd scMetaBasin

# 1. Core algorithm package (add [fiveview] for PyTorch-based GAT view construction)
pip install "./scmetabasin[fiveview]"

# 2. Companion large-atlas & end-to-end CLI package
pip install "./scmetabasin_extensions[all]"
```

For minimal installations without PyTorch (using bundled canonical GAT weights or deterministic five-view graphs), run:

```bash
pip install ./scmetabasin
pip install "./scmetabasin_extensions[scrna]"
```

---

## Quick Start

### Command-Line Interface (End-to-End `.h5ad`)

```bash
# Unsupervised primary partition + qualifying boundary alternatives and quotient atoms
scmetabasin-ext sample.h5ad -o results/ --layer counts

# Clustering on a pre-computed batch-integrated embedding (e.g., Harmony or scVI in adata.obsm)
scmetabasin-ext cohort.h5ad --obsm X_pca_harmony -o results_integrated/

# Deterministic five-view mode (seed-free, zero-PyTorch) at specified K
scmetabasin-ext sample.h5ad -o results_det/ --view-mode det5 -k 15
```

Outputs written to `results/`:
- `cluster_labels.csv` — Primary partition labels (and local *K* + 1 refined labels when supported by split-null adjudication)
- `cell_partitions_and_boundaries.csv` — Cell-level primary/alternative assignments and exact quotient-atom IDs
- `eligible_metabasins.csv` — Cross-view meta-basin ranking table
- `qualifying_boundaries_summary.csv` — Summary of competing boundary alternatives and split-null statistics
- `extension_run_summary.json` and `file_hashes.csv` — Run metadata and SHA-256 output manifest

### Python API

```python
from scmetabasin import scMetaBasin
import scmetabasin_extensions as ext

x_hvg, z_pca = ext.preprocess_scrna(counts_csr)
views = ext.build_fiveview_ann(x_hvg, z_pca, use_ann_global=True)

with ext.recommended_extensions_context(n_jobs=5):
    model = scMetaBasin(n_clusters=None)
    labels = model.fit_predict(views, cell_ids=cell_ids)
    diagnostics = ext.export_qualifying_alternatives_and_atoms(model)
```

Additional standalone scripts are provided in `scmetabasin/examples/`.

---

## Running Unit Tests

```bash
# Core package test suite (69 tests)
pytest scmetabasin/tests

# Companion extensions test suite (20 tests)
cd scmetabasin_extensions && python -m unittest discover -s tests -v
```

---

## Citation & Licence

Released under the [MIT License](LICENSE).

If you use `scMetaBasin` in your research, please cite:

> Wu, Z., Wang, Y., Teng, P., Yan, T., Hu, Z., Li, Z., Zhang, Q. & Huang, D.-S. *scMetaBasin: Mapping Competing Single-Cell Partitions and Boundaries via Exact Multi-View Consensus.* (2026). Zenodo archive: https://doi.org/10.5281/zenodo.24002287.
