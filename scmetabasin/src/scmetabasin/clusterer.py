from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster, cut_tree, _LINKAGE_METHODS
from threadpoolctl import threadpool_limits
import hashlib
import tempfile
from pathlib import Path
from scipy.cluster import _hierarchy
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

def matrices_exactly_equal(A, B):
    """Exact numerical equality of two arrays.

    Equal iff identical shape AND element-wise equal values. Comparison is LOSSLESS:
    same-dtype arrays use ``np.array_equal`` directly (no promotion); different-dtype
    arrays are compared element-wise through Python objects, so integer precision is
    never silently lost to float promotion (e.g. int64 ``2**53 + 1`` and float64 ``2**53``
    are DIFFERENT values and are NOT merged, while int64 ``2`` and float64 ``2.0`` ARE).
    Memory layout (C- vs F-order) does not matter. ``NaN != NaN`` under the strict
    default, so a NaN entry prevents two inputs from being merged. No approximate or
    similarity test is used; dtype combinations that cannot be compared losslessly are
    simply never merged (conservative), never silently mis-merged.
    """
    A = np.asarray(A)
    B = np.asarray(B)
    if A.shape != B.shape:
        return False
    if A.dtype == B.dtype:
        return bool(np.array_equal(A, B))
    # Different dtypes: compare through Python objects. Python's int/float ``==`` is
    # exact, unlike a numpy promotion to float64 which drops integer precision past 2**53.
    return bool(np.array_equal(A.astype(object), B.astype(object)))


def deduplicate_exact_inputs(name_to_array):
    """Collapse named inputs that are exactly the same array into one effective input.

    A named input that is an exact copy of another contributes no independent support:
    it is dropped *before* basin discovery, meta-basin construction, eligibility
    counting, scoring and consensus, so a renamed duplicate cannot add a vote.

    Parameters
    ----------
    name_to_array : Mapping[str, array-like]
        e.g. representations ``{name: [n_cells, n_features]}`` or frozen candidate-pool
        partitions ``{name: [n_runs, n_cells]}``. The same routine serves both: the
        caller records which evidence source (representation matrix vs frozen pool with
        a known copy provenance) the equality was applied to.

    Returns
    -------
    effective : dict
        ``{canonical_name: array}``, one entry per distinct input. ``canonical_name`` is
        the first name in its equality group in input iteration order.
    alias_map : dict
        ``{original_name: canonical_name}`` for every input name (traceability).
    groups : dict
        ``{canonical_name: [all names equal to it]}``; singletons included.

    Appending copies preserves the first name; placing a copy first can change it.
    """
    names = list(name_to_array)
    arrays = {n: np.asarray(name_to_array[n]) for n in names}
    order = []          # canonical names, in first-seen order
    members = {}        # canonical -> [names equal to it]
    for n in names:
        X = arrays[n]
        placed = False
        for c in order:
            if matrices_exactly_equal(arrays[c], X):
                members[c].append(n)
                placed = True
                break
        if not placed:
            order.append(n)
            members[n] = [n]
    effective = {c: arrays[c] for c in order}
    alias_map = {}
    for c, ms in members.items():
        for m in ms:
            alias_map[m] = c
    return effective, alias_map, {c: list(members[c]) for c in order}



@dataclass
class BasinNode:
    node_id: int
    representation: str
    basin_id: int
    basin_fraction: float
    medoid_seed: int
    medoid_stability: float
    labels: np.ndarray

def pairwise_partition_ari(partitions):
    partitions = np.asarray(partitions)
    encoded = [np.unique(row, return_inverse=True)[1] for row in partitions]
    counts = [int(x.max()) + 1 for x in encoded]

    def choose(a):
        return int(np.sum(a * (a - 1) // 2, dtype=np.int64))

    margins = [choose(np.bincount(row)) for row in encoded]
    n = len(partitions)
    cells_per_partition = len(encoded[0]) if n else 0
    total = cells_per_partition * (cells_per_partition - 1) // 2
    M = np.eye(n, dtype=np.float32)
    for i in range(n):
        x = encoded[i]
        row = margins[i]
        for j in range(i + 1, n):
            y = encoded[j]
            keys = x * counts[j] + y
            if counts[i] * counts[j] > 4 * len(x):
                cells = np.unique(keys, return_counts=True)[1]
            else:
                cells = np.bincount(keys, minlength=counts[i] * counts[j])
            both = choose(cells)
            col = margins[j]
            denominator = (row + col) * total - 2 * row * col
            value = 1.0 if denominator == 0 else 2 * (both * total - row * col) / denominator
            M[i, j] = M[j, i] = np.float32(value)
    return M


def discover_basins(pairwise_ari, max_basins=5, min_basin_size=5, method='average'):
    """
    Historical frozen basin rule:

        distance = 1 - partition ARI
        hierarchical clustering
        K_basin in [2, max_basins]
        min basin size >= 5
        choose maximum silhouette
        exact tie -> smaller K_basin

    If no candidate satisfies min_basin_size:
        fallback to K_basin=2.
    """
    D = 1.0 - pairwise_ari.astype(np.float64)
    D = np.maximum(D, 0.0)
    np.fill_diagonal(D, 0.0)
    condensed = squareform(D, checks=False)
    Z = linkage(condensed, method=method)
    n_runs = len(pairwise_ari)
    max_k = min(int(max_basins), n_runs - 1)
    candidates = []
    for k in range(2, max_k + 1):
        labels = fcluster(Z, t=k, criterion='maxclust') - 1
        unique, counts = np.unique(labels, return_counts=True)
        if len(unique) < 2:
            continue
        if counts.min() < min_basin_size:
            continue
        sil = float(silhouette_score(D, labels, metric='precomputed'))
        candidates.append({'k': int(len(unique)), 'silhouette': sil, 'min_size': int(counts.min()), 'max_size': int(counts.max()), 'labels': labels.copy()})
    if not candidates:
        labels = fcluster(Z, t=2, criterion='maxclust') - 1
        counts = np.bincount(labels)
        sil = float(silhouette_score(D, labels, metric='precomputed')) if len(np.unique(labels)) > 1 else float('nan')
        candidates = [{'k': int(len(np.unique(labels))), 'silhouette': sil, 'min_size': int(counts.min()), 'max_size': int(counts.max()), 'labels': labels.copy()}]
    best = sorted(candidates, key=lambda x: (-x['silhouette'], x['k']))[0]
    return best

def basin_medoid(M, members):
    """
    Select partition with maximum mean ARI
    to other members of the same basin.
    """
    members = np.asarray(members, dtype=int)
    sub = M[np.ix_(members, members)]
    n = len(members)
    if n == 1:
        return (int(members[0]), 1.0)
    stability = (sub.sum(axis=1) - 1.0) / (n - 1)
    local = int(np.argmax(stability))
    return (int(members[local]), float(stability[local]))

def _compressed_average(tags, inverse, counts, known_k):
    size = len(tags)
    if size == known_k:
        return inverse.astype(np.int32)

    # Sum of Hamming mismatch counts across all cross-cluster cell pairs.
    mismatch = np.zeros((size, size), dtype=np.int64)
    for column in tags.T:
        mismatch += column[:, None] != column
    mismatch *= counts[:, None]
    mismatch *= counts

    distances = mismatch / (counts[:, None] * counts)
    distances[np.tril_indices(size)] = np.inf
    rows = np.arange(size)
    nearest = distances.argmin(axis=1)
    best = distances[rows, nearest]
    parent = rows.copy()
    active = np.ones(size, dtype=bool)

    for _ in range(size - known_k):
        left = int(best.argmin())
        right = nearest[left]
        parent[right] = left
        active[right] = False
        counts[left] += counts[right]
        mismatch[left] += mismatch[right]
        mismatch[:, left] = mismatch[left]
        distances[:, right] = np.inf
        distances[right] = np.inf

        others = rows[active & (rows != left)]
        updated = mismatch[left, others] / (counts[left] * counts[others])
        lower = others < left
        distances[others[lower], left] = updated[lower]
        distances[left, others[~lower]] = updated[~lower]

        # A row can change only if its old minimum was removed or updated,
        # or if its distance to the surviving cluster became smaller.
        refresh = active & ((nearest == left) | (nearest == right))
        before_left = rows[:left]
        new = distances[:left, left]
        improve = (new < best[:left]) | ((new == best[:left]) & (left < nearest[:left]))
        nearest[before_left[improve]] = left
        best[before_left[improve]] = new[improve]
        refresh[left] = True
        selected = rows[refresh]
        nearest[selected] = distances[selected].argmin(axis=1)
        best[selected] = distances[selected, nearest[selected]]
        best[right] = np.inf

    # Every removed index points to a smaller index, so roots resolve in order.
    for i in range(size):
        parent[i] = parent[parent[i]]
    labels = np.empty(size, dtype=np.int32)
    labels[active] = np.arange(known_k, dtype=np.int32)
    return labels[parent[inverse]]


def _joint_atoms(partitions):
    tags, inverse, counts = np.unique(
        np.ascontiguousarray(partitions.T), axis=0, return_inverse=True, return_counts=True
    )
    return tags, inverse.reshape(-1), counts.astype(np.int64, copy=False)


def consensus_partition(partitions, known_k, method='average', *, _atoms=None):
    """
    Exact co-assignment consensus.

    known_k is predeclared and does not come
    from ground truth during clustering.
    """
    partitions = np.asarray(partitions)
    n_runs, n_cells = partitions.shape
    realized = [len(np.unique(p)) for p in partitions]
    if any((k != known_k for k in realized)):
        raise RuntimeError('A source partition does not match predeclared known K.')
    if method == 'average' and n_runs:
        tags, inverse, counts = _joint_atoms(partitions)
        if _atoms is not None:
            _atoms.extend((inverse, counts))
        if len(tags) < known_k:
            raise RuntimeError('Cannot produce the requested number of clusters.')
        if len(tags) <= 4096:
            return _compressed_average(tags, inverse, counts.copy(), known_k)
    dtype = np.uint8 if n_runs <= 255 else np.uint16 if n_runs <= 65535 else np.uint32
    total = n_cells * (n_cells - 1) // 2
    methods = {name: _LINKAGE_METHODS[name] for name in ('complete', 'average', 'ward', 'weighted')}
    if n_cells >= 8192 and (method in methods or method == 'single'):
        with tempfile.TemporaryDirectory(prefix='scmetabasin-consensus-') as temp:
            dist = np.memmap(Path(temp) / 'distance.bin', dtype=np.float64, mode='w+', shape=(total,))
            try:
                for lo in range(0, n_cells, 128):
                    hi = min(lo + 128, n_cells)
                    block = np.zeros((hi - lo, n_cells), dtype=dtype)
                    for pred in partitions:
                        block += pred[lo:hi, None] == pred
                    for i in range(lo, hi):
                        pos = i * (2 * n_cells - i - 1) // 2
                        dist[pos:pos + n_cells - i - 1] = 1.0 - block[i - lo, i + 1:].astype(np.float32) / float(n_runs)
                dist.flush()
                try:
                    if method == 'single':
                        Z = _hierarchy.mst_single_linkage(dist, n_cells)
                    else:
                        Z = _hierarchy.nn_chain(dist, n_cells, methods[method])
                except AttributeError:
                    Z = linkage(dist, method=method, optimal_ordering=False)
            finally:
                dist._mmap.close()
                del dist
    else:
        condensed = np.empty(total, dtype=dtype)
        for lo in range(0, n_cells, 128):
            hi = min(lo + 128, n_cells)
            block = np.zeros((hi - lo, n_cells), dtype=dtype)
            for pred in partitions:
                block += pred[lo:hi, None] == pred
            for i in range(lo, hi):
                pos = i * (2 * n_cells - i - 1) // 2
                condensed[pos:pos + n_cells - i - 1] = block[i - lo, i + 1:]
        dist = 1.0 - condensed.astype(np.float32) / float(n_runs)
        del condensed
        Z = linkage(dist, method=method, optimal_ordering=False)
    labels = fcluster(Z, t=known_k, criterion='maxclust') - 1
    if len(np.unique(labels)) != known_k:
        labels = cut_tree(Z, n_clusters=[known_k]).reshape(-1)
    if len(np.unique(labels)) != known_k:
        raise RuntimeError('Cannot produce the requested number of clusters.')
    return labels.astype(np.int32)


def atomic_f1_ceiling(atom_labels, final_labels, reference_labels):
    """Report per-type F1 for the best output cluster and best union of atoms.

    All labels must refer to the same cells in the same order. The merge loss
    measures the gap to the ceiling when each output cluster is a union of atoms.
    """
    atoms, final, reference = map(np.asarray, (atom_labels, final_labels, reference_labels))
    if (any(labels.ndim != 1 for labels in (atoms, final, reference))
            or not len(atoms) or len(atoms) != len(final) or len(atoms) != len(reference)):
        raise ValueError('atom_labels, final_labels and reference_labels must be nonempty, one-dimensional and equally sized.')

    _, atom_ids, atom_sizes = np.unique(atoms, return_inverse=True, return_counts=True)
    _, final_ids, final_sizes = np.unique(final, return_inverse=True, return_counts=True)
    types, type_ids, type_sizes = np.unique(reference, return_inverse=True, return_counts=True)
    rows = []
    for i, (reference_type, size) in enumerate(zip(types, type_sizes)):
        mask = type_ids == i
        hits = np.bincount(atom_ids[mask], minlength=len(atom_sizes))
        order = np.argsort(-(hits / atom_sizes), kind='stable')
        ceiling = np.max(2.0 * np.cumsum(hits[order]) / (size + np.cumsum(atom_sizes[order])))
        final_hits = np.bincount(final_ids[mask], minlength=len(final_sizes))
        best = np.max(2.0 * final_hits / (size + final_sizes))
        rows.append((reference_type, size, best, ceiling, 1.0 - ceiling, ceiling - best))
    return pd.DataFrame(rows, columns=[
        'reference_type', 'n_cells', 'output_best_f1', 'atomic_f1_ceiling', 'upstream_loss', 'merge_loss',
    ])


class DSU:

    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0 for _ in range(n)]

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = (rb, ra)
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

def make_meta_components(nodes, M, threshold=0.85):
    """
    High-ARI edges are permitted only between
    different representations.
    """
    n = len(nodes)
    dsu = DSU(n)
    for i in range(n):
        for j in range(i + 1, n):
            if nodes[i].representation == nodes[j].representation:
                continue
            if M[i, j] >= threshold:
                dsu.union(i, j)
    groups = {}
    for i in range(n):
        r = dsu.find(i)
        groups.setdefault(r, []).append(i)
    return sorted(groups.values(), key=lambda x: (-len(x), min(x)))

def balanced_representatives(component, nodes, M):
    """
    One basin node per representation.

    If one representation contributes multiple basins
    to a connected component, retain the basin with the
    largest mean ARI to nodes from other representations.
    """
    by_rep = {}
    for i in component:
        rep = nodes[i].representation
        by_rep.setdefault(rep, []).append(i)
    selected = []
    for rep, idxs in by_rep.items():
        other = [j for j in component if nodes[j].representation != rep]
        if not other:
            selected.append(idxs[0])
            continue
        best_i = None
        best_score = -np.inf
        for i in idxs:
            score = float(M[i, other].mean())
            if score > best_score:
                best_score = score
                best_i = i
        selected.append(best_i)
    return sorted(selected)

class scMetaBasin:
    """
    scMetaBasin: solution-landscape meta-basin consensus
    for model-agnostic single-cell clustering with optional K.

    Input
    -----
    representations:
        {
            representation_name:
                ndarray [n_cells, n_features]
        }

    Selector
    --------
    Prefer candidate partitions with effective_k >= 1.5; if none pass,
    retain all selectable candidates. Then apply the original V2/V1 tiers.

    V2 eligible:
        candidate_count >= 3

    score:
        CrossRepMean
        + prevalence_weight * MeanBasinFraction (paper default: 0.05)

    If no V2 eligible meta-basin:
        Frozen V1 fallback:
        candidate_count >= 2

    Ground truth is never used.
    """

    def __init__(self, n_clusters=None, seeds=range(100), max_basins=5, min_basin_size=5, basin_linkage='average', meta_threshold=0.85, meta_linkage='average', prevalence_weight=0.05):
        if n_clusters is not None and (isinstance(n_clusters, (bool, np.bool_)) or not isinstance(n_clusters, (int, np.integer)) or n_clusters < 2):
            raise ValueError('n_clusters must be None or an integer >=2.')
        self.requested_n_clusters = None if n_clusters is None else int(n_clusters)
        self.n_clusters = self.requested_n_clusters
        self.estimated_K_ = None
        self.realized_K_ = None
        self.status_ = 'not_fitted'
        self.seeds = np.asarray(list(seeds), dtype=int)
        self.max_basins = int(max_basins)
        self.min_basin_size = int(min_basin_size)
        self.basin_linkage = basin_linkage
        self.meta_threshold = float(meta_threshold)
        self.meta_linkage = meta_linkage
        self.prevalence_weight = float(prevalence_weight)
        if not np.isfinite(self.prevalence_weight) or self.prevalence_weight < 0:
            raise ValueError('prevalence_weight must be finite and non-negative.')

    def _solution_landscape(self, X):
        preds = []
        with threadpool_limits(limits=1):
            for seed in self.seeds:
                p = KMeans(n_clusters=self.n_clusters, n_init=1, init='k-means++', random_state=int(seed), max_iter=300).fit_predict(X)
                preds.append(p.astype(np.int32))
        return np.stack(preds)

    def fit_predict(self, representations: Dict[str, np.ndarray], *, cell_ids=None):
        from .io import canonical_bank, validate_representations
        for name in ('atom_labels_', 'atom_sizes_', 'n_atoms_'):
            if hasattr(self, name):
                delattr(self, name)
        n_raw = validate_representations(representations)
        if self.requested_n_clusters is None and n_raw < 10:
            raise ValueError('Automatic K requires >=10 cells.')
        representations, pre_aliases, pre_groups = deduplicate_exact_inputs(representations)
        self.input_aliases_, self.duplicate_groups_ = pre_aliases, pre_groups
        representations, restore = canonical_bank(representations, cell_ids)
        n_cells = len(restore)
        for name in ['labels_', 'basin_table_', 'meta_table_', 'meta_labels_', 'selected_meta_',
                     'selected_meta_id_', 'selection_mode_', 'auto_k_info_', 'auto_k_ranking_',
                     'auto_k_eigenvalues_', 'collapse_guard_fallback_',
                     's1b_fallback_']:
            if hasattr(self, name):
                delattr(self, name)
        self.s1b_fallback_ = False
        self.estimated_K_ = None
        self.realized_K_ = None
        self.n_clusters = self.requested_n_clusters
        self.k_mode_ = 'auto' if self.requested_n_clusters is None else 'manual'
        self.status_ = 'fitting'
        if self.requested_n_clusters is None:
            from .automatic import _estimate_canonical
            decision = _estimate_canonical(representations)
            self.n_clusters = decision['target_K']
            self.estimated_K_ = self.n_clusters
            self.auto_k_info_ = decision['info']
            self.auto_k_ranking_ = decision['ranking']
            self.auto_k_eigenvalues_ = decision['eigenvalues']
        elif self.n_clusters > n_cells:
            raise ValueError('n_clusters exceeds the number of cells.')
        self._preserve_input_provenance = True
        try:
            labels = self._fit_known_k(representations)
        except RuntimeError as error:
            self.status_ = 'failed'
            if str(error) == 'No selectable meta-basin with >=2 representations.':
                self.status_ = 'no_supported_state'
            raise
        finally:
            del self._preserve_input_provenance
        self.atom_labels_ = self.atom_labels_[restore].astype(np.int32, copy=False)
        self.meta_labels_ = {mid: part[restore] for mid, part in self.meta_labels_.items()}
        self.labels_ = labels = self.meta_labels_[self.selected_meta_id_]
        self.realized_K_ = int(len(np.unique(labels)))
        self.status_ = 'completed' if self.realized_K_ == self.n_clusters else 'completed_K_mismatch'
        return labels

    def _fit_known_k(self, representations: Dict[str, np.ndarray]):
        if len(representations) < 2:
            raise ValueError('MetaBasin requires at least two representations.')
        representations, aliases, groups = deduplicate_exact_inputs(representations)
        if not getattr(self, '_preserve_input_provenance', False):
            self.input_aliases_, self.duplicate_groups_ = aliases, groups
        if len(representations) < 2:
            raise ValueError('MetaBasin requires at least two distinct representations.')
        rep_names = sorted(representations)
        n_cells = None
        nodes: List[BasinNode] = []
        basin_rows = []
        for rep in rep_names:
            X = np.asarray(representations[rep])
            if X.ndim != 2:
                raise ValueError(f'{rep}: representation must be 2-D.')
            if n_cells is None:
                n_cells = X.shape[0]
            elif X.shape[0] != n_cells:
                raise ValueError('All representations must contain the same cells.')
            partitions = self._solution_landscape(X)
            M = pairwise_partition_ari(partitions)
            basin_solution = discover_basins(M, max_basins=self.max_basins, min_basin_size=self.min_basin_size, method=self.basin_linkage)
            assignment = basin_solution['labels']
            for basin_id in sorted(np.unique(assignment)):
                members = np.flatnonzero(assignment == basin_id)
                medoid_index, medoid_stability = basin_medoid(M, members)
                labels = partitions[medoid_index].copy()
                medoid_seed = int(self.seeds[medoid_index])
                fraction = float(len(members) / len(self.seeds))
                node_id = len(nodes)
                nodes.append(BasinNode(node_id=node_id, representation=rep, basin_id=int(basin_id), basin_fraction=fraction, medoid_seed=medoid_seed, medoid_stability=medoid_stability, labels=labels))
                basin_rows.append({'node_id': node_id, 'representation': rep, 'basin_id': int(basin_id), 'basin_size': int(len(members)), 'basin_fraction': fraction, 'medoid_seed': medoid_seed, 'medoid_stability': medoid_stability, 'selected_n_basins': int(basin_solution['k']), 'partition_silhouette': float(basin_solution['silhouette'])})
        node_partitions = np.stack([x.labels for x in nodes])
        node_M = pairwise_partition_ari(node_partitions)
        components = make_meta_components(nodes, node_M, threshold=self.meta_threshold)
        meta_rows = []
        meta_labels = {}
        meta_atoms = {}

        def consensus(meta_id, parts):
            atoms = []
            labels = consensus_partition(parts, known_k=self.n_clusters, method=self.meta_linkage, _atoms=atoms)
            meta_atoms[meta_id] = atoms or parts
            return labels

        def set_atoms(meta_id):
            atoms = meta_atoms[meta_id]
            if isinstance(atoms, np.ndarray):
                _, inverse, counts = _joint_atoms(atoms)
            else:
                inverse, counts = atoms
            self.atom_labels_ = inverse
            self.atom_sizes_ = counts
            self.n_atoms_ = int(len(counts))

        for meta_id, component in enumerate(components):
            balanced = balanced_representatives(component, nodes, node_M)
            reps = sorted({nodes[i].representation for i in component})
            candidate_count = len(reps)
            candidate_fraction = float(candidate_count / len(rep_names))
            pair_values = []
            for a in range(len(balanced)):
                for b in range(a + 1, len(balanced)):
                    i = balanced[a]
                    j = balanced[b]
                    pair_values.append(float(node_M[i, j]))
            crossrep_mean = float(np.mean(pair_values)) if pair_values else np.nan
            mean_basin_fraction = float(np.mean([nodes[i].basin_fraction for i in balanced]))
            frozen_score = crossrep_mean + self.prevalence_weight * mean_basin_fraction if np.isfinite(crossrep_mean) else np.nan
            effective_k = np.nan
            if candidate_count >= 2:
                parts = np.stack([nodes[i].labels for i in balanced])
                meta_labels[meta_id] = consensus(meta_id, parts)
                counts = np.unique(meta_labels[meta_id], return_counts=True)[1]
                probs = counts / counts.sum()
                effective_k = float(np.exp(-np.sum(probs * np.log(probs))))
            sigs = sorted(hashlib.md5(np.ascontiguousarray(nodes[i].labels).tobytes()).hexdigest() for i in component)
            stable_signature = hashlib.md5('|'.join(sigs).encode('utf8')).hexdigest()
            meta_rows.append({'stable_signature': stable_signature, 'effective_k': effective_k, 'meta_id': meta_id, 'node_count': len(component), 'candidate_count': candidate_count, 'candidate_fraction': candidate_fraction, 'representations': '|'.join(reps), 'balanced_nodes': '|'.join([f'{nodes[i].representation}::basin{nodes[i].basin_id}' for i in balanced]), 'crossrep_mean_ARI': crossrep_mean, 'mean_basin_fraction': mean_basin_fraction, 'frozen_score': frozen_score})
        meta_df = pd.DataFrame(meta_rows)
        selectable = meta_df[(meta_df['candidate_count'] >= 2) & np.isfinite(meta_df['crossrep_mean_ARI'])].copy()
        self.s1b_fallback_ = False
        self.collapse_guard_fallback_ = False

        def _try_s1b_dominant_fallback():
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
            meta_labels[-1] = cons
            self.s1b_fallback_ = True
            self.basin_table_ = pd.DataFrame(basin_rows)
            self.meta_table_ = meta_df
            self.selection_mode_ = 'S1b_dom_consensus'
            self.selected_meta_id_ = -1
            self.selected_meta_ = {
                'meta_id': -1,
                'candidate_count': len(dom_parts),
                'mean_basin_fraction': float(np.mean([n.basin_fraction for n in dom_nodes])),
                'effective_k': cons_eff_k,
            }
            self.meta_labels_ = meta_labels
            self.labels_ = cons
            set_atoms(-1)
            return cons

        if not len(selectable):
            s1b_res = _try_s1b_dominant_fallback()
            if s1b_res is not None:
                return s1b_res
            raise RuntimeError('No selectable meta-basin with >=2 representations.')
        non_collapsed = selectable[selectable['effective_k'] >= 1.5].copy()
        self.collapse_guard_fallback_ = not bool(len(non_collapsed))
        if len(non_collapsed):
            selectable = non_collapsed
        prevalent = selectable[selectable['mean_basin_fraction'] >= 0.20].copy()
        if len(prevalent):
            selectable = prevalent
        else:
            s1b_res = _try_s1b_dominant_fallback()
            if s1b_res is not None:
                return s1b_res
        eligible = selectable[selectable['candidate_count'] >= 3].copy()
        if len(eligible):
            selection_mode = 'V2'
        else:
            eligible = selectable
            selection_mode = 'V1_fallback'
        eligible = eligible.sort_values(['frozen_score', 'crossrep_mean_ARI', 'candidate_count', 'stable_signature', 'meta_id'], ascending=[False, False, False, True, True])
        selected_meta_id = int(eligible.iloc[0]['meta_id'])
        if selected_meta_id not in meta_labels:
            raise RuntimeError('Selected meta-basin has no consensus.')
        self.basin_table_ = pd.DataFrame(basin_rows)
        self.meta_table_ = meta_df
        self.selection_mode_ = selection_mode
        self.selected_meta_id_ = selected_meta_id
        self.selected_meta_ = eligible.iloc[0].to_dict()
        self.meta_labels_ = meta_labels
        self.labels_ = meta_labels[selected_meta_id]
        set_atoms(selected_meta_id)
        return self.labels_
