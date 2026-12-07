"""Automatic K from the mean multiview normalized graph Laplacian."""
import hashlib
import numpy as np
import pandas as pd
from scipy.linalg import eigvalsh
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
from .io import canonical_bank


def estimate_k(representations, *, cell_ids=None):
    from .clusterer import deduplicate_exact_inputs
    representations, _, _ = deduplicate_exact_inputs(representations)
    bank, _ = canonical_bank(representations, cell_ids)
    return _estimate_canonical(bank)


def _estimate_canonical(representations):
    names = sorted(representations)
    n = len(representations[names[0]])
    if n < 10:
        raise ValueError('Automatic K requires >=10 cells; specify n_clusters for smaller inputs.')
    n_sub = min(n, 1000)
    indices = np.sort(np.random.default_rng(41).choice(n, n_sub, replace=False))
    k_nn = max(5, min(15, n_sub // 40))
    if k_nn >= n_sub:
        k_nn = max(1, n_sub - 1)
    k_max = min(20, n_sub - 1)
    with threadpool_limits(limits=1):
        L = None
        for name in names:
            nn = NearestNeighbors(n_neighbors=k_nn + 1).fit(representations[name][indices])
            a = nn.kneighbors_graph(None, n_neighbors=k_nn, mode='connectivity')
            a = a.maximum(a.T)
            a.data[:] = 1
            lm = laplacian(a, normed=True)
            L = lm if L is None else L + lm
        L_bar = L / len(names)
        if n_sub > k_max + 2:
            evals = np.sort(eigsh(L_bar, k=k_max, which='SM',
                                  v0=np.random.default_rng(41).standard_normal(n_sub),
                                  return_eigenvectors=False))
        else:
            evals = eigvalsh(L_bar.toarray())[:k_max]
    gaps = np.diff(evals[:k_max])
    target = int(np.argmax(gaps[1:k_max - 1]) + 2) if k_max > 2 else 2
    ranking = pd.DataFrame([dict(K=k, eigengap=float(gaps[k-1]), eigenvalue=float(evals[k-1]),
                                 next_eigenvalue=float(evals[k])) for k in range(2, k_max)])
    ranking = ranking.sort_values('eigengap', ascending=False, kind='stable').reset_index(drop=True)
    max_gap = float(gaps[target-1]) if k_max > 2 else 0.0
    second_gap = float(ranking['eigengap'].iat[1]) if len(ranking) >= 2 else 0.0
    margin = max_gap - second_gap
    info = dict(method='mv_laplacian_eigengap', scaling='graph_knn_scale_invariant',
                screening_cells=n_sub, screening_seed=41, k_nn=k_nn,
                search_cap=max(2, k_max - 1), max_eigengap=max_gap,
                second_eigengap=second_gap, eigengap_margin=margin, weyl_stability_radius=margin / 4.0,
                representation_order=names, screening_indices_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
                status='estimated', search_boundary_hit=(target == k_max - 1))
    eigenvalues_df = pd.DataFrame({'index': np.arange(len(evals)), 'eigenvalue': evals})
    return dict(target_K=target, info=info, ranking=ranking, eigenvalues=eigenvalues_df)
