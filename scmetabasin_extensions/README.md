# scMetaBasin Companion Extensions (`scmetabasin_extensions v0.4.0-ext8` / PEP 440 `0.4.0.post8`)

This self-contained MIT-licensed companion package (PEP 440 version `0.4.0.post8`, release `v0.4.0-ext8`) accompanies the frozen benchmark wheel `scMetaBasin v0.4.0` (`scmetabasin-0.4.0-py3-none-any.whl` and source archive `scmetabasin-0.4.0.tar.gz`) without modifying the frozen package. It provides a single uniform, hash-uncoupled workflow across all cell counts `N` alongside optional historical `v0.4.0` replay:

1. **`preprocess.py`** (`preprocess_scrna`): Lean-memory scRNA-seq count preprocessing (`normalize_total(1e4)` -> `log1p` -> Seurat 2,000 HVG subsetting prior to densification -> unit-variance scaling -> 32-PC randomized SVD) with immediate intermediate buffer release.
2. **`fiveview_ann.py`** (`build_fiveview_ann`, `build_det5_views`): Single-threaded 2,000-D cosine `PyNNDescent` global graph five-view builder (`use_ann_global = True` by default in both `build_fiveview_ann` and `build_det5_views`) with automatic exact-search crossover guard (`ann_min_cells = 10,000`, using exact L2-normalised cosine search at `N < 10,000` and `PyNNDescent` at `N >= 10,000`), automatic bundled `gat_weights_dim32_seed42.npz` resolution or pure-NumPy Xavier fallback when PyTorch is absent (`~5e-6` `float32` forward-pass agreement), and seed-free zero-PyTorch `Det5` (`pf_global_sym_k1`, which confines 128-cell mini-batch smoothing to 1 of 5 views).
3. **`pure_order.py`** (`canonical_bank_pure_anchored`, `pure_anchored_context`): Uniform PCA-anchored canonical ordering (`SHA-256(float32(Z_Pure))`) active by default across all cell counts `N` (`mode = True` / `"auto"`), decoupling `AutoK` subsampling from downstream graph perturbations (`PyNNDescent`, zero-PyTorch `LocalGAT`, `Det5`, or `4-view No-GAT`) with zero `N < 50,000` regime split. Pass `mode = False` (or `--v040-legacy` / `--fiveview-hash-order`) to replay frozen `v0.4.0` five-view byte hashing.
4. **`autok_stab5.py`** (`resolve_max_subsample`, `estimate_k_stab5`, `autok_options_context`): Uniform `max_subsample = 4,000` (`min(4000, N)`) AutoK context manager (retaining `k_nn <= 15` by default so `<1.5%` subtypes are not over-smoothed at `n_sub = 4,000` [retaining unshifted ARPACK `which='SM'` when `n_sub <= 1,000` for bit-exact `v0.4.0` parity], with optional `scale_knn = True` scaling `k_nn = round(15 * n_sub / 1000)`), exact spectral shift `2I - L_bar` (`which = 'LA'`), automatic dense `scipy.linalg.eigvalsh` fallback on `ArpackNoConvergence`, configurable `max_k` (default `19`), and optional multi-draw `seeds`.
5. **`solvers_uncapped.py`** (`exact_canonical_heap_upgma` / alias `exact_canonical_row_cached_upgma`, `exact_rational_canonical_upgma`, `nn_chain_upgma_full`, `uncapped_consensus_context`, `select_dominant_fallback_dedup`): Exact benchmarked uncapped (`G > 4,096`) quotient-atom weighted UPGMA solvers (`16 * G^2` exact-rational canonical lazy-heap with arbitrary-precision Python `int` cross-multiplication within a relative `8e-15 * max(1, d)` near-tie band up to the `N <= 1.92 x 10^9` signed `int64` mismatch ceiling, moderate-`G` exact rational verification oracle, and `8 * G^2` `O(G^2)` nearest-neighbour chain) plus view-deduplicated dominant-basin fallback with consensus `effective_k >= 1.5` guard.
6. **`parallel_fit.py`** (`parallel_fit_context`, `recommended_extensions_context`): Deterministic multi-worker view-level `k`-means++ executor (`n_jobs = 5` concurrent single-threaded view workers with exact BLAS-chunked `float32` pairwise ARI, 100% bit-identical to sequential execution), plus unified `recommended_extensions_context` (note: context managers patch module-level symbols for the duration of a `with` block and are intended for single-flight outer `fit_predict` calls per process).
7. **`export_qualifying.py` & `cli_ext.py`** (`primary_split_and_kplus1`, `parametric_nb_split_null_test`, `adjudicate_boundary_split`, `export_qualifying_alternatives_and_atoms`, `run_scmetabasin_end_to_end`, CLI `scmetabasin-ext`): One-step Python and command-line workflow with lean `h5py` `.h5ad` CSR/CSC/dense/`--layer`/`--obsm` streaming (avoiding loading unrelated `AnnData` layers; when `--obsm` is supplied, local and global cosine `k`-NN graphs are built directly on the integrated embedding, projecting `> 32`-D unordered embeddings via 32-PC SVD and retaining `.h5ad` expression counts for unimodal boundary adjudication), local `K + 1` disagreement-atom refinement (`recommended_kplus1_cluster`), post-selection single-cluster parametric Negative Binomial split-null adjudication (`M >= 3` views, `n >= 25` cells, `P_null < 0.05`), bundled `gat_weights_dim32_seed42.npz`, and complete SHA-256 `file_hashes.csv`.

## Usage Profiles

### 1. Uniform Uncoupled End-to-End CLI (`AnnData` / Count Matrix / Integrated Embedding -> Default + Qualifying Boundaries)
```bash
# Recommended uniform uncoupled workflow across all N (Pure-anchored SHA-256(Z_Pure) + min(4000, N) AutoK; bundled GAT weights load automatically):
scmetabasin-ext sample.h5ad -o results_dir/

# Multi-patient batch-integrated embedding (e.g. Harmony or scVI stored in adata.obsm):
scmetabasin-ext integrated_cohort.h5ad --obsm X_pca_harmony -o results_integrated/

# Replay archived frozen scMetaBasin v0.4.0 bit-for-bit (exact k-NN, 5-view hash order, 1,000-cell AutoK; requires PyTorch 2.0.1):
scmetabasin-ext sample.h5ad -o results_v040/ --v040-legacy

# Deterministic 5-view (Det5) for <3% minor subsets: supply a sufficiently granular -k budget (e.g. -k 12..19)
# or pair with matched-K Leiden, as blind Det5 AutoK alone can select smaller K and merge minor (<3%) subsets
# while trading off primary-organ AutoK accuracy (0.681 vs 0.852):
scmetabasin-ext sample.h5ad -o results_det5/ --view-mode det5 -k 15
```

### 2. Recommended Uniform Python API (All Cell Counts `N`)
```python
from scmetabasin import scMetaBasin
import scmetabasin_extensions as ext

x_hvg, z_pca = ext.preprocess_scrna(counts_csr)
views = ext.build_fiveview_ann(x_hvg, z_pca, gat_weights="gat_weights_dim32_seed42.npz", use_ann_global=True)
with ext.recommended_extensions_context(n_jobs=5):  # pure_anchored=True, max_subsample=4000, max_k=19
    model = scMetaBasin(n_clusters=None)
    labels = model.fit_predict(views, cell_ids=cell_ids)
    diag = ext.export_qualifying_alternatives_and_atoms(model)
```

## Five-View PCA32 & Untrained Seed-42 GAT Weight Provenance
All 24 Core-24 benchmark atlases, all 15 External-15 atlases, all 6 deduplicated TISCH2 pan-cancer cohorts, and all 3 prospective human cohorts used 32-dimensional PCA embeddings (`Z_dim = 32`) paired with the identical untrained Xavier-uniform float32 projection `initialize_gat_weights(32, seed=42)` archived alongside this package as `gat_weights_dim32_seed42.npz` (24/24 bit-exact replay verified in `Table_S5d_Core24_Provenance.csv`).

## Installation & Verification
```bash
pip install "scmetabasin-0.4.0-py3-none-any.whl[fiveview]"
pip install ".[all]"
python -B -m unittest discover -s tests -v
```
