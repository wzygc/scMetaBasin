# scMetaBasin 0.4.0

scMetaBasin groups repeated single-cell clustering partitions into within-view
basins and cross-view meta-basins. It selects a consensus partition and exposes
competing solutions and disagreement atoms for inspection. Version 0.4.0 packages
the frozen R170B algorithm. See `PROVENANCE.json` for the release evidence.

## Install

Use Python 3.10 or later. Install the local wheel or source distribution:

```sh
python -m pip install scmetabasin-0.4.0-py3-none-any.whl
python -m pip install scmetabasin-0.4.0.tar.gz
```

From the source directory, use `python -m pip install .`. Use
`python -m pip install ".[fiveview]"` to include PyTorch for constructing graph
views. Clustering existing views requires only the core dependencies.

## Construct the five views

Supply aligned, preprocessed expression and a latent embedding as NPY files.
The builder retains the embedding and constructs GAT, PF-batch, PF-mutual and
PF-union views. This workflow starts from processed features and performs no
encoder training. For new data, initialize attention with an explicit seed:

```sh
scmetabasin-build-fiveview --expression expression.npy --embedding embedding.npy --gat-seed 42 --output views.npz
```

For historical reproduction, use the original aligned inputs and the matching
`--gat-weights frozen_gat_parameters/MacParland.npz` from
`Frozen_fiveview_GAT_parameters.zip`. To preserve cell identities, supply
`--cell-ids cell_ids.npy`. Defaults include consecutive batches of 128 cells,
30 cosine neighbors including self, one propagation hop, float32 CPU arithmetic,
and a GAT attention negative slope of 0.3.

## Cluster

```sh
scmetabasin --representations views.npz --output results_auto
scmetabasin --representations views.npz --k 15 --output results_K15
```

Inputs can also be directories of NPY matrices. Supply at least two finite,
real, two-dimensional views with the same ordered cell rows. Feature dimensions
may differ. Choose a new output path.

Each view uses 100 K-means++ runs by default, with a minimum local basin size of
five runs and a cross-view meta-basin threshold of 0.85. Where a selectable
meta-basin meets the 0.20 mean basin prevalence gate, the gate restricts the
pool to qualifying basins. Ranking adds 0.05 times mean basin prevalence to the
mean cross-view agreement. AutoK searches K from 2 through 19, subject to sample
size, using the eigengap of the mean normalized graph Laplacian. AutoK assumes
separable structure. A returned K alone provides no evidence of clusterability.
Merge-height ties can produce fewer clusters than requested.

With default average linkage and at most 4,096 atoms, exact consensus constructs
a G-by-G distance matrix for G atoms. Above that threshold or with another
linkage, consensus uses cell-level distances, with a memmap path for larger
problems.

## Inspect alternative solutions and disagreement atoms

```python
from scmetabasin import load_representations, scMetaBasin

views, cell_ids = load_representations("views.npz")
model = scMetaBasin()  # use n_clusters=15 to supply K
default_labels = model.fit_predict(views, cell_ids=cell_ids)
candidate_labels = model.meta_labels_
meta_table = model.meta_table_
atom_labels = model.atom_labels_
```

`meta_labels_` contains generated consensus partitions, including eligible
alternatives. Use the example to apply the R170B eligibility rules to
`meta_table_` and export the eligibility flag with each partition. Atom labels
identify groups of cells with identical membership signatures in the selected
consensus votes. The example aligns the highest-ranked eligible alternative
to the default by maximum cell overlap and counts disagreements per atom.

```sh
python examples/export_alternatives_and_atoms.py --input views.npz --output audit
```

The input must carry ordered cell IDs. Add `--k 15` for fixed K. The example
exports ordered IDs, default labels, the meta-basin table, all generated
partition labels with eligibility flags, atom labels, per-atom disagreement
counts, and fingerprints and file hashes.

The CLI also writes `selected_labels.npy`, `cluster_labels.csv`,
`basin_table.csv`, `meta_basin_table.csv`, `selected_meta.json` and
`scmetabasin_summary.json`, plus AutoK diagnostics when applicable.

Run the source tests with `python -m pytest tests`. The package is MIT licensed.
