"""Exact scRNA-seq count preprocessing matching the scMetaBasin manuscript pipeline."""
from __future__ import annotations

import gc

import anndata as ad
import numpy as np
import scanpy as sc
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def preprocess_scrna(
    counts: sparse.spmatrix | np.ndarray,
    *,
    target_sum: float = 1e4,
    n_top_genes: int = 2000,
    n_pcs: int = 32,
    random_state: int = 42,
    already_log_normalized: bool = False,
    copy_counts: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Return dense float32 (X_hvg, Z_pca32) from raw counts (or pre-log-normalised matrix).

    Follows the lean-memory order used for atlas-scale benchmarks: HVG subsetting
    precedes densification to avoid dense N x P_all allocation, and intermediate
    AnnData and z-scored buffers are released immediately after use.
    """
    if sparse.issparse(counts):
        mat = counts.tocsr(copy=True) if copy_counts else counts.tocsr(copy=False)
        if mat.dtype != np.float32:
            mat = mat.astype(np.float32)
    else:
        arr = np.asarray(counts, dtype=np.float32)
        mat = arr.copy() if copy_counts else arr
    adata = ad.AnnData(mat)
    del mat
    if not already_log_normalized:
        sc.pp.normalize_total(adata, target_sum=target_sum)
        sc.pp.log1p(adata)
    n_hvg = min(int(n_top_genes), adata.n_vars)
    if adata.n_vars > n_hvg:
        sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg, flavor="seurat", subset=True)
    x_hvg = adata.X.toarray() if sparse.issparse(adata.X) else np.asarray(adata.X)
    del adata
    x_hvg = np.ascontiguousarray(x_hvg, dtype=np.float32)
    scaled = StandardScaler(copy=False).fit_transform(x_hvg.copy())
    n_comp = min(int(n_pcs), x_hvg.shape[0] - 1, x_hvg.shape[1])
    z_pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=int(random_state)).fit_transform(scaled)
    del scaled
    gc.collect()
    z_pca = np.ascontiguousarray(z_pca, dtype=np.float32)
    return x_hvg, z_pca
