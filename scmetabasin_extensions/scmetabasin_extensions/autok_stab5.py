"""Uniform 4,000-cell and five-draw variance-reduced normalised-Laplacian eigengap estimator (stab5)."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from typing import Dict, Sequence
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import eigvalsh
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import ArpackNoConvergence, eigsh
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits


def resolve_max_subsample(max_subsample: int | str, n_cells: int) -> int:
    """Resolve ``max_subsample`` ('auto' -> uniform 4,000 across all N, i.e. min(4000, N))."""
    if isinstance(max_subsample, str):
        if max_subsample.strip().lower() != "auto":
            raise ValueError("max_subsample string mode must be 'auto'.")
        return 4000
    if isinstance(max_subsample, bool) or not isinstance(max_subsample, (int, np.integer)) or max_subsample < 10:
        raise ValueError("max_subsample must be 'auto' or an integer >= 10.")
    return int(max_subsample)


def _eval_canonical_laplacian_draws(
    bank: Dict[str, np.ndarray],
    *,
    seeds: Sequence[int] = (41,),
    max_subsample: int | str = 4000,
    max_k: int = 19,
    dense_fallback: bool = True,
    scale_knn: bool = False,
) -> dict:
    """Evaluate single- or multi-draw normalised-Laplacian eigengaps on a canonicalised bank.

    Matches ``scmetabasin.automatic._estimate_canonical`` bit-for-bit when called with
    ``seeds=(41,)``, ``max_subsample=1000``, and ``max_k=19`` (whenever ARPACK converges),
    while using exact spectral shift ``2I - L_bar`` (``which='LA'``, equivalent to ``1e-14``
    machine precision in sub-second time) at ``n_sub > 1,000`` and falling back cleanly to
    ``scipy.linalg.eigvalsh(..., subset_by_index=[0, k_max - 1])`` on ``ArpackNoConvergence``.
    """
    if isinstance(max_k, bool) or not isinstance(max_k, (int, np.integer)) or max_k < 2:
        raise ValueError("max_k must be an integer >= 2.")
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("seeds must contain at least one integer seed.")

    names = sorted(bank)
    n_cells = len(bank[names[0]])
    if n_cells < 10:
        raise ValueError("Automatic K requires >=10 cells; specify n_clusters for smaller inputs.")
    eff_max_sub = resolve_max_subsample(max_subsample, n_cells)
    n_sub = min(eff_max_sub, n_cells)
    if scale_knn and n_sub > 1000:
        k_nn = max(15, int(round(15.0 * n_sub / 1000.0)))
    else:
        k_nn = max(5, min(15, n_sub // 40))
    if k_nn >= n_sub:
        k_nn = max(1, n_sub - 1)
    k_max = min(int(max_k) + 1, n_sub - 1)

    eval_curves = []
    idx_hashes = []
    fallback_used = False
    with threadpool_limits(limits=1):
        for s_int in seed_list:
            indices = np.sort(np.random.default_rng(s_int).choice(n_cells, n_sub, replace=False))
            idx_hashes.append(hashlib.sha256(indices.tobytes()).hexdigest())
            l_sum = None
            for name in names:
                nn = NearestNeighbors(n_neighbors=k_nn + 1, n_jobs=1).fit(bank[name][indices])
                adj = nn.kneighbors_graph(None, n_neighbors=k_nn, mode="connectivity")
                adj = adj.maximum(adj.T)
                adj.data[:] = 1
                lm = laplacian(adj, normed=True)
                l_sum = lm if l_sum is None else (l_sum + lm)
            l_bar = l_sum / len(names)
            if n_sub > k_max + 2:
                v0 = np.random.default_rng(s_int).standard_normal(n_sub)
                if n_sub <= 1000 and len(seed_list) == 1 and int(max_k) == 19:
                    if dense_fallback:
                        try:
                            evals = np.sort(eigsh(l_bar, k=k_max, which="SM", v0=v0, return_eigenvectors=False))
                        except ArpackNoConvergence:
                            fallback_used = True
                            evals = eigvalsh(l_bar.toarray(), subset_by_index=[0, k_max - 1])
                    else:
                        evals = np.sort(eigsh(l_bar, k=k_max, which="SM", v0=v0, return_eigenvectors=False))
                else:
                    m_shift = 2.0 * sparse.eye(n_sub, format="csr") - l_bar
                    if dense_fallback:
                        try:
                            ev_la = eigsh(m_shift, k=k_max, which="LA", v0=v0, return_eigenvectors=False)
                            evals = np.sort(np.maximum(0.0, 2.0 - ev_la))
                        except ArpackNoConvergence:
                            fallback_used = True
                            evals = eigvalsh(l_bar.toarray(), subset_by_index=[0, k_max - 1])
                    else:
                        ev_la = eigsh(m_shift, k=k_max, which="LA", v0=v0, return_eigenvectors=False)
                        evals = np.sort(np.maximum(0.0, 2.0 - ev_la))
            else:
                evals = eigvalsh(l_bar.toarray())[:k_max]
            eval_curves.append(np.asarray(evals[:k_max], dtype=np.float64))

    mean_evals = eval_curves[0] if len(eval_curves) == 1 else np.mean(eval_curves, axis=0)
    gaps = np.diff(mean_evals[:k_max])
    target = int(np.argmax(gaps[1 : k_max - 1]) + 2) if k_max > 2 else 2
    ranking = pd.DataFrame(
        [
            dict(
                K=k,
                eigengap=float(gaps[k - 1]),
                eigenvalue=float(mean_evals[k - 1]),
                next_eigenvalue=float(mean_evals[k]),
            )
            for k in range(2, k_max)
        ]
    )
    ranking = ranking.sort_values("eigengap", ascending=False, kind="stable").reset_index(drop=True)
    max_gap = float(gaps[target - 1]) if k_max > 2 else 0.0
    second_gap = float(ranking["eigengap"].iat[1]) if len(ranking) >= 2 else 0.0
    margin = max_gap - second_gap
    info = dict(
        method="mv_laplacian_eigengap" if len(seed_list) == 1 else "mv_laplacian_eigengap_multidraw",
        scaling="graph_knn_density_invariant" if (scale_knn and n_sub > 1000) else "v040_knn_cap15",
        screening_cells=n_sub,
        screening_seed=seed_list[0],
        screening_seeds=seed_list,
        k_nn=k_nn,
        search_cap=max(2, k_max - 1),
        max_eigengap=max_gap,
        second_eigengap=second_gap,
        eigengap_margin=margin,
        weyl_stability_radius=margin / 4.0,
        representation_order=names,
        screening_indices_sha256=idx_hashes[0] if len(idx_hashes) == 1 else "|".join(idx_hashes),
        dense_arpack_fallback_used=fallback_used,
        status="estimated",
        search_boundary_hit=bool(target == k_max - 1),
    )
    eigenvalues_df = pd.DataFrame({"index": np.arange(len(mean_evals)), "eigenvalue": mean_evals})
    return dict(target_K=target, info=info, ranking=ranking, eigenvalues=eigenvalues_df)


def estimate_k_stab5(
    representations: Dict[str, np.ndarray],
    *,
    cell_ids=None,
    seeds: Sequence[int] = (41, 42, 43, 44, 45),
    max_subsample: int | str = 4000,
    max_k: int = 19,
    pure_anchored: bool = True,
    scale_knn: bool = False,
) -> tuple[int, np.ndarray, bool]:
    """Average five-view normalised-Laplacian eigengap curves across deterministic draws.

    Matches frozen ``scmetabasin.automatic.estimate_k`` bit-for-bit when called with
    ``seeds=(41,)``, ``max_subsample=1000``, and ``pure_anchored=False``.
    """
    from scmetabasin.clusterer import deduplicate_exact_inputs
    from scmetabasin.io import canonical_bank
    from .pure_order import canonical_bank_pure_anchored

    reps, _, _ = deduplicate_exact_inputs(representations)
    if pure_anchored:
        if "pure_latent" not in reps:
            raise KeyError("pure_anchored=True requires 'pure_latent' in representations.")
        bank, _ = canonical_bank_pure_anchored(reps, cell_ids=cell_ids)
    else:
        bank, _ = canonical_bank(reps, cell_ids=cell_ids)

    n_cells = len(bank[sorted(bank)[0]])
    eff_max_sub = resolve_max_subsample(max_subsample, n_cells)
    n_sub = min(eff_max_sub, n_cells)
    k_max = min(int(max_k) + 1, n_sub - 1)
    if k_max <= 2:
        if n_cells < 10:
            raise ValueError("Automatic K requires >=10 cells; specify n_clusters for smaller inputs.")
        return 2, np.zeros(1, dtype=np.float64), True

    res = _eval_canonical_laplacian_draws(
        bank,
        seeds=seeds,
        max_subsample=max_subsample,
        max_k=max_k,
        dense_fallback=True,
        scale_knn=bool(scale_knn),
    )
    rk_sorted = res["ranking"].sort_values("K")["eigengap"].to_numpy(dtype=np.float64)
    return int(res["target_K"]), rk_sorted, bool(res["info"]["search_boundary_hit"])


@contextmanager
def autok_options_context(
    *,
    max_subsample: int | str = 4000,
    max_k: int = 19,
    seeds: Sequence[int] = (41,),
    dense_fallback: bool = True,
    scale_knn: bool = False,
):
    """Wire uniform ``max_subsample=4000`` (``'auto'`` -> ``min(4000, N)``), ``max_k``,
    optional linear degree scaling ``scale_knn`` (default ``False``, retaining ``k_nn <= 15`` so
    <1.5% subtypes are not over-smoothed at ``n_sub = 4,000``), multi-seed ``seeds``, and
    ``ArpackNoConvergence`` dense ``eigvalsh`` fallback into ``scMetaBasin(n_clusters=None)``.
    """
    _ = resolve_max_subsample(max_subsample, 100)
    if isinstance(max_k, bool) or not isinstance(max_k, (int, np.integer)) or max_k < 2:
        raise ValueError("max_k must be an integer >= 2.")
    seed_tuple = tuple(int(s) for s in seeds)
    if not seed_tuple:
        raise ValueError("seeds must contain at least one integer seed.")

    import scmetabasin.automatic as smb_auto

    orig_est_canon = smb_auto._estimate_canonical

    def _patched_estimate_canonical(representations):
        return _eval_canonical_laplacian_draws(
            representations,
            seeds=seed_tuple,
            max_subsample=max_subsample,
            max_k=int(max_k),
            dense_fallback=bool(dense_fallback),
            scale_knn=bool(scale_knn),
        )

    smb_auto._estimate_canonical = _patched_estimate_canonical
    try:
        yield
    finally:
        smb_auto._estimate_canonical = orig_est_canon
