"""Deterministic multi-worker view-level k-means++ executor and unified extension context."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import hashlib
from typing import Dict, List

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


def _fast_exact_pairwise_partition_ari(partitions, fallback_fn):
    """Exact BLAS-chunked contingency-Gram evaluator bit-identical to ``pairwise_partition_ari``.

    Uses the exact integer identity ``sum_{a,b} C(n_ab, 2) = (sum_{a,b} n_ab^2 - N) // 2``
    via chunked ``float64`` ``B_chunk @ B_chunk.T`` (releasing the Python GIL inside BLAS
    ``dgemm``) whenever total clusters across runs ``<= 4096`` and ``N <= 90,000,000``.
    """
    arr = np.asarray(partitions)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0 or arr.shape[1] > 90_000_000:
        return fallback_fn(arr)
    n_runs, n_cells = int(arr.shape[0]), int(arr.shape[1])

    def _choose(a):
        return int(np.sum(a * (a - 1) // 2, dtype=np.int64))

    encoded = []
    counts = np.empty(n_runs, dtype=np.int64)
    margins = []
    is_int = np.issubdtype(arr.dtype, np.integer)
    for idx in range(n_runs):
        row = arr[idx]
        if is_int:
            rmin = int(row.min())
            rmax = int(row.max())
            if rmin >= 0 and rmax < 4096:
                bc = np.bincount(row, minlength=rmax + 1)
                if np.all(bc > 0):
                    encoded.append(np.asarray(row, dtype=np.int32))
                    counts[idx] = rmax + 1
                    margins.append(_choose(bc))
                    continue
                present = np.flatnonzero(bc)
                remap = np.empty(rmax + 1, dtype=np.int32)
                remap[present] = np.arange(len(present), dtype=np.int32)
                encoded.append(remap[row])
                counts[idx] = len(present)
                margins.append(_choose(bc[present]))
                continue
        _, inv = np.unique(row, return_inverse=True)
        inv32 = inv.reshape(-1).astype(np.int32, copy=False)
        encoded.append(inv32)
        c_i = int(inv32.max()) + 1
        counts[idx] = c_i
        margins.append(_choose(np.bincount(inv32, minlength=c_i)))

    offsets = np.zeros(n_runs + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)
    c_tot = int(offsets[-1])
    if c_tot > 4096:
        return fallback_fn(arr)

    enc_mat = np.stack(encoded, axis=0) + offsets[:-1, None]
    gram = np.zeros((c_tot, c_tot), dtype=np.float64)
    chunk_size = 8192
    buf = np.empty((c_tot, min(chunk_size, n_cells)), dtype=np.float64)
    col_arange = np.arange(min(chunk_size, n_cells), dtype=np.intp)
    for lo in range(0, n_cells, chunk_size):
        hi = min(lo + chunk_size, n_cells)
        w = hi - lo
        b_sub = buf[:, :w]
        b_sub.fill(0.0)
        b_sub[enc_mat[:, lo:hi], col_arange[:w][None, :]] = 1.0
        gram += b_sub @ b_sub.T

    total = n_cells * (n_cells - 1) // 2
    m_mat = np.eye(n_runs, dtype=np.float32)
    gram_i64 = np.rint(gram).astype(np.int64)
    for i in range(n_runs):
        r_margin = margins[i]
        oi0, oi1 = int(offsets[i]), int(offsets[i + 1])
        row_block = gram_i64[oi0:oi1]
        for j in range(i + 1, n_runs):
            sub = row_block[:, int(offsets[j]) : int(offsets[j + 1])]
            sq_sum = int(np.sum(sub * sub, dtype=np.int64))
            both = (sq_sum - n_cells) // 2
            c_margin = margins[j]
            denom = (r_margin + c_margin) * total - 2 * r_margin * c_margin
            val = 1.0 if denom == 0 else 2 * (both * total - r_margin * c_margin) / denom
            m_mat[i, j] = m_mat[j, i] = np.float32(val)
    return m_mat


@contextmanager
def parallel_fit_context(n_jobs: int = 5, *, dedup_dominant_fallback: bool = False):
    """Execute per-view 100-seed k-means++ landscapes concurrently across up to ``n_jobs`` threads.

    Each view's deterministic seed sequence is evaluated with single-threaded BLAS/OpenMP
    (``threadpool_limits(1)``) and reassembled in sorted ``rep_names`` order, producing outputs
    100% bit-for-bit identical to sequential ``scMetaBasin v0.4.0`` while matching the 5-worker
    execution schedule evaluated in scaling benchmarks.

    Also persists ``model.basin_nodes_`` on fitted ``scMetaBasin`` instances and optionally
    applies ``select_dominant_fallback_dedup`` when ``dedup_dominant_fallback=True``.
    """
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer)) or n_jobs < 1:
        raise ValueError("n_jobs must be a positive integer.")

    import scmetabasin.clusterer as smb_clust
    from .solvers_uncapped import select_dominant_fallback_dedup

    cls = smb_clust.scMetaBasin
    orig_fit_known_k = cls._fit_known_k

    def _patched_fit_known_k(self, representations: Dict[str, np.ndarray]):
        if len(representations) < 2:
            raise ValueError("MetaBasin requires at least two representations.")
        representations, aliases, groups = smb_clust.deduplicate_exact_inputs(representations)
        if not getattr(self, "_preserve_input_provenance", False):
            self.input_aliases_, self.duplicate_groups_ = aliases, groups
        if len(representations) < 2:
            raise ValueError("MetaBasin requires at least two distinct representations.")
        rep_names = sorted(representations)
        n_cells = None
        arrays: dict[str, np.ndarray] = {}
        for rep in rep_names:
            X = np.asarray(representations[rep])
            if X.ndim != 2:
                raise ValueError(f"{rep}: representation must be 2-D.")
            if n_cells is None:
                n_cells = X.shape[0]
            elif X.shape[0] != n_cells:
                raise ValueError("All representations must contain the same cells.")
            arrays[rep] = X

        def _run_one_view(rep: str):
            with threadpool_limits(limits=1):
                parts = self._solution_landscape(arrays[rep])
                m_mat = _fast_exact_pairwise_partition_ari(parts, smb_clust.pairwise_partition_ari)
                bsol = smb_clust.discover_basins(
                    m_mat,
                    max_basins=self.max_basins,
                    min_basin_size=self.min_basin_size,
                    method=self.basin_linkage,
                )
                return rep, parts, m_mat, bsol

        workers = min(int(n_jobs), len(rep_names))
        if workers <= 1:
            per_view = [_run_one_view(r) for r in rep_names]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_one_view, r) for r in rep_names]
                per_view = [f.result() for f in futs]

        nodes: List = []
        basin_rows = []
        for rep, partitions, m_mat, basin_solution in per_view:
            assignment = basin_solution["labels"]
            for basin_id in sorted(np.unique(assignment)):
                members = np.flatnonzero(assignment == basin_id)
                medoid_index, medoid_stability = smb_clust.basin_medoid(m_mat, members)
                labels = partitions[medoid_index].copy()
                medoid_seed = int(self.seeds[medoid_index])
                fraction = float(len(members) / len(self.seeds))
                node_id = len(nodes)
                nodes.append(
                    smb_clust.BasinNode(
                        node_id=node_id,
                        representation=rep,
                        basin_id=int(basin_id),
                        basin_fraction=fraction,
                        medoid_seed=medoid_seed,
                        medoid_stability=medoid_stability,
                        labels=labels,
                    )
                )
                basin_rows.append(
                    {
                        "node_id": node_id,
                        "representation": rep,
                        "basin_id": int(basin_id),
                        "basin_size": int(len(members)),
                        "basin_fraction": fraction,
                        "medoid_seed": medoid_seed,
                        "medoid_stability": medoid_stability,
                        "selected_n_basins": int(basin_solution["k"]),
                        "partition_silhouette": float(basin_solution["silhouette"]),
                    }
                )
        self.basin_nodes_ = list(nodes)
        node_partitions = np.stack([x.labels for x in nodes])
        node_m = _fast_exact_pairwise_partition_ari(node_partitions, smb_clust.pairwise_partition_ari)
        components = smb_clust.make_meta_components(nodes, node_m, threshold=self.meta_threshold)
        meta_rows = []
        meta_labels = {}
        meta_atoms = {}

        def consensus(meta_id, parts):
            atoms = []
            labels = smb_clust.consensus_partition(
                parts, known_k=self.n_clusters, method=self.meta_linkage, _atoms=atoms
            )
            meta_atoms[meta_id] = atoms or parts
            return labels

        def set_atoms(meta_id):
            atoms = meta_atoms[meta_id]
            if isinstance(atoms, np.ndarray):
                _, inverse, counts = smb_clust._joint_atoms(atoms)
            else:
                inverse, counts = atoms
            self.atom_labels_ = inverse
            self.atom_sizes_ = counts
            self.n_atoms_ = int(len(counts))

        for meta_id, component in enumerate(components):
            balanced = smb_clust.balanced_representatives(component, nodes, node_m)
            reps = sorted({nodes[i].representation for i in component})
            candidate_count = len(reps)
            candidate_fraction = float(candidate_count / len(rep_names))
            pair_values = [
                float(node_m[balanced[a], balanced[b]])
                for a in range(len(balanced))
                for b in range(a + 1, len(balanced))
            ]
            crossrep_mean = float(np.mean(pair_values)) if pair_values else np.nan
            mean_basin_fraction = float(np.mean([nodes[i].basin_fraction for i in balanced]))
            frozen_score = (
                crossrep_mean + self.prevalence_weight * mean_basin_fraction
                if np.isfinite(crossrep_mean)
                else np.nan
            )
            effective_k = np.nan
            if candidate_count >= 2:
                parts = np.stack([nodes[i].labels for i in balanced])
                meta_labels[meta_id] = consensus(meta_id, parts)
                counts = np.unique(meta_labels[meta_id], return_counts=True)[1]
                probs = counts / counts.sum()
                effective_k = float(np.exp(-np.sum(probs * np.log(probs))))
            sigs = sorted(
                hashlib.md5(np.ascontiguousarray(nodes[i].labels).tobytes()).hexdigest()
                for i in component
            )
            stable_signature = hashlib.md5("|".join(sigs).encode("utf8")).hexdigest()
            meta_rows.append(
                {
                    "stable_signature": stable_signature,
                    "effective_k": effective_k,
                    "meta_id": meta_id,
                    "node_count": len(component),
                    "candidate_count": candidate_count,
                    "candidate_fraction": candidate_fraction,
                    "representations": "|".join(reps),
                    "balanced_nodes": "|".join(
                        [f"{nodes[i].representation}::basin{nodes[i].basin_id}" for i in balanced]
                    ),
                    "crossrep_mean_ARI": crossrep_mean,
                    "mean_basin_fraction": mean_basin_fraction,
                    "frozen_score": frozen_score,
                }
            )
        meta_df = pd.DataFrame(meta_rows)
        selectable = meta_df[
            (meta_df["candidate_count"] >= 2) & np.isfinite(meta_df["crossrep_mean_ARI"])
        ].copy()
        self.s1b_fallback_ = False
        self.collapse_guard_fallback_ = False

        def _try_s1b_dominant_fallback():
            if dedup_dominant_fallback:
                dom_nodes = select_dominant_fallback_dedup(nodes)
            else:
                dom_nodes = []
                for node in nodes:
                    if node.basin_fraction < 0.50:
                        continue
                    counts = np.unique(node.labels, return_counts=True)[1]
                    probs = counts / counts.sum()
                    node_eff_k = float(np.exp(-np.sum(probs * np.log(probs))))
                    if node_eff_k >= 1.5:
                        dom_nodes.append(node)
            dom_parts = [node.labels for node in dom_nodes]
            if len(dom_parts) < 2:
                return None
            cons = consensus(-1, np.stack(dom_parts))
            counts = np.unique(cons, return_counts=True)[1]
            probs = counts / counts.sum()
            cons_eff_k = float(np.exp(-np.sum(probs * np.log(probs))))
            if dedup_dominant_fallback and cons_eff_k < 1.5:
                return None
            meta_labels[-1] = cons
            self.s1b_fallback_ = True
            self.basin_table_ = pd.DataFrame(basin_rows)
            self.meta_table_ = meta_df
            self.selection_mode_ = "S1b_dom_consensus"
            self.selected_meta_id_ = -1
            self.selected_meta_ = {
                "meta_id": -1,
                "candidate_count": len(dom_parts),
                "mean_basin_fraction": float(np.mean([n.basin_fraction for n in dom_nodes])),
                "effective_k": cons_eff_k,
            }
            self.meta_labels_ = meta_labels
            self.labels_ = cons
            set_atoms(-1)
            return cons

        if not len(selectable):
            s1b_res = _try_s1b_dominant_fallback()
            if s1b_res is not None:
                return s1b_res
            raise RuntimeError("No selectable meta-basin with >=2 representations.")
        non_collapsed = selectable[selectable["effective_k"] >= 1.5].copy()
        self.collapse_guard_fallback_ = not bool(len(non_collapsed))
        if len(non_collapsed):
            selectable = non_collapsed
        prevalent = selectable[selectable["mean_basin_fraction"] >= 0.20].copy()
        if len(prevalent):
            selectable = prevalent
        else:
            s1b_res = _try_s1b_dominant_fallback()
            if s1b_res is not None:
                return s1b_res
        eligible = selectable[selectable["candidate_count"] >= 3].copy()
        if len(eligible):
            selection_mode = "V2"
        else:
            eligible = selectable
            selection_mode = "V1_fallback"
        eligible = eligible.sort_values(
            ["frozen_score", "crossrep_mean_ARI", "candidate_count", "stable_signature", "meta_id"],
            ascending=[False, False, False, True, True],
        )
        selected_meta_id = int(eligible.iloc[0]["meta_id"])
        if selected_meta_id not in meta_labels:
            raise RuntimeError("Selected meta-basin has no consensus.")
        self.basin_table_ = pd.DataFrame(basin_rows)
        self.meta_table_ = meta_df
        self.selection_mode_ = selection_mode
        self.selected_meta_id_ = selected_meta_id
        self.selected_meta_ = eligible.iloc[0].to_dict()
        self.meta_labels_ = meta_labels
        self.labels_ = meta_labels[selected_meta_id]
        set_atoms(selected_meta_id)
        return self.labels_

    cls._fit_known_k = _patched_fit_known_k
    try:
        yield
    finally:
        cls._fit_known_k = orig_fit_known_k


@contextmanager
def recommended_extensions_context(
    *,
    n_jobs: int = 5,
    solver: str = "exact_canonical_heap",
    pure_anchored: bool | str = True,
    dedup_dominant_fallback: bool = True,
    max_subsample: int | str = 4000,
    max_k: int = 19,
    autok_seeds: tuple[int, ...] | list[int] = (41,),
    autok_dense_fallback: bool = True,
    autok_scale_knn: bool = False,
):
    """Unified context activating uniform Pure-anchored canonical ordering (``SHA-256(float32(Z_Pure))``
    across all ``N`` with zero regime split, preventing graph perturbations in ``PyNNDescent`` or
    alternative view banks from altering AutoK subsampling), uniform 4,000-cell AutoK screening
    (``min(4000, N)`` with ``k_nn <= 15`` default and optional ``autok_scale_knn``, ``max_k=19``,
    ``autok_seeds=(41,)``, and dense ``eigvalsh`` fallback on ``ArpackNoConvergence``), uncapped
    consensus, view-deduplicated dominant-basin fallback with consensus ``effective_k >= 1.5``
    guard, and deterministic parallel view k-means++ execution.
    """
    from .autok_stab5 import autok_options_context
    from .pure_order import pure_anchored_context
    from .solvers_uncapped import uncapped_consensus_context

    with ExitStack() as stack:
        stack.enter_context(pure_anchored_context(mode=pure_anchored))
        stack.enter_context(
            autok_options_context(
                max_subsample=max_subsample,
                max_k=max_k,
                seeds=autok_seeds,
                dense_fallback=autok_dense_fallback,
                scale_knn=autok_scale_knn,
            )
        )
        stack.enter_context(uncapped_consensus_context(solver))
        stack.enter_context(
            parallel_fit_context(n_jobs=n_jobs, dedup_dominant_fallback=dedup_dominant_fallback)
        )
        yield
