"""Uncapped (G > 4,096) quotient-atom weighted UPGMA solvers and view-deduplicated fallback fix."""
from __future__ import annotations

from contextlib import contextmanager
import heapq
import numpy as np


def _weighted_mismatches(tags: np.ndarray, counts: np.ndarray) -> np.ndarray:
    g = len(tags)
    mism = np.zeros((g, g), dtype=np.int64)
    for col in tags.T:
        mism += col[:, None] != col[None, :]
    mism *= counts[:, None]
    mism *= counts
    return mism


def _pick_row_min_rational(mism_row: np.ndarray, d_row: np.ndarray, c: np.ndarray, row_i: int) -> tuple[int, float]:
    j0 = int(np.argmin(d_row))
    d0 = float(d_row[j0])
    if not np.isfinite(d0):
        return j0, d0
    tol = 8e-15 * max(1.0, d0)
    cands = np.flatnonzero(d_row <= d0 + tol)
    if len(cands) <= 1:
        return j0, d0
    best_j = int(cands[0])
    best_num = int(mism_row[best_j])
    best_den = int(c[best_j])
    for jj_raw in cands[1:]:
        jj = int(jj_raw)
        num = int(mism_row[jj])
        den = int(c[jj])
        lhs = num * best_den
        rhs = best_num * den
        if lhs < rhs or (lhs == rhs and jj < best_j):
            best_j, best_num, best_den = jj, num, den
    return best_j, float(d_row[best_j])


def exact_canonical_heap_upgma(
    tags: np.ndarray, inverse: np.ndarray, counts: np.ndarray, known_k: int
) -> np.ndarray:
    """Uncapped exact-rational canonical row-cached / lazy-heap weighted UPGMA.

    Maintains dual G x G matrices (int64 weighted mismatch sums ``mism`` + float64 upper-triangle
    distances ``D``) with a lazy min-heap of per-row canonical minima and exact arbitrary-precision
    Python ``int`` cross-multiplication tie-breaking within an 8e-15 near-tie band. Removes
    scMetaBasin v0.4.0's G <= 4,096 cell-level fallback cap and eliminates even theoretical
    N > 23,170 float64 1-ULP distinct-rational rounding collisions (O(G^2) typical on sparse
    row invalidations, Theta(G^3) worst-case on adversarial hubs).
    """
    g = len(tags)
    if g < known_k:
        raise ValueError(f"G={g} < known_k={known_k}")
    if g == known_k:
        return inverse.astype(np.int32)
    c = counts.astype(np.int64).copy()
    mism = _weighted_mismatches(tags, c)
    d_mat = np.full((g, g), np.inf, dtype=np.float64)
    for i in range(g - 1):
        d_mat[i, i + 1 :] = mism[i, i + 1 :] / (c[i] * c[i + 1 :])

    active = np.ones(g, dtype=bool)
    best_j = np.full(g, -1, dtype=np.int32)
    best_d = np.full(g, np.inf, dtype=np.float64)
    heap: list[tuple[float, int, int]] = []
    rows = np.arange(g, dtype=np.int32)

    for i in range(g - 1):
        j, d = _pick_row_min_rational(mism[i], d_mat[i], c, i)
        best_j[i] = j
        best_d[i] = d
        heapq.heappush(heap, (d, i, j))

    parent = rows.copy()
    for _ in range(g - known_k):
        while True:
            d_pop, u_pop, v_pop = heapq.heappop(heap)
            if active[u_pop] and active[v_pop] and best_j[u_pop] == v_pop and best_d[u_pop] == d_pop:
                break
        tol_g = 8e-15 * max(1.0, d_pop)
        near_rows = np.flatnonzero(active[: g - 1] & (best_d[: g - 1] <= d_pop + tol_g))
        if len(near_rows) <= 1:
            u, v = u_pop, v_pop
        else:
            u = int(near_rows[0])
            v = int(best_j[u])
            b_num = int(mism[u, v])
            b_den = int(c[u]) * int(c[v])
            for rr_raw in near_rows[1:]:
                rr = int(rr_raw)
                jj = int(best_j[rr])
                if not active[jj]:
                    continue
                num = int(mism[rr, jj])
                den = int(c[rr]) * int(c[jj])
                lhs = num * b_den
                rhs = b_num * den
                if lhs < rhs or (lhs == rhs and (rr < u or (rr == u and jj < v))):
                    u, v, b_num, b_den = rr, jj, num, den
            if (u, v) != (u_pop, v_pop):
                heapq.heappush(heap, (d_pop, u_pop, v_pop))
        parent[v] = u
        active[v] = False
        c[u] += c[v]
        mism[u] += mism[v]
        mism[:, u] = mism[u]
        d_mat[:, v] = np.inf
        d_mat[v] = np.inf

        others = rows[active & (rows != u)]
        updated = mism[u, others] / (c[u] * c[others])
        lower = others < u
        d_mat[others[lower], u] = updated[lower]
        d_mat[u, others[~lower]] = updated[~lower]

        refresh = active & ((best_j == u) | (best_j == v))
        if u > 0:
            new_col = d_mat[:u, u]
            tol_col = 8e-15 * np.maximum(1.0, best_d[:u])
            near_or_better = active[:u] & (~refresh[:u]) & (new_col <= best_d[:u] + tol_col)
            for i in np.flatnonzero(near_or_better):
                ii = int(i)
                jj_cur = int(best_j[ii])
                lhs = int(mism[ii, u]) * int(c[jj_cur])
                rhs = int(mism[ii, jj_cur]) * int(c[u])
                if lhs < rhs or (lhs == rhs and u < jj_cur):
                    di = float(new_col[ii])
                    best_j[ii] = u
                    best_d[ii] = di
                    heapq.heappush(heap, (di, ii, u))
        refresh[u] = True
        for i in np.flatnonzero(refresh):
            ii = int(i)
            ji, di = _pick_row_min_rational(mism[ii], d_mat[ii], c, ii)
            best_j[ii] = ji
            best_d[ii] = di
            if np.isfinite(di):
                heapq.heappush(heap, (di, ii, ji))
        best_d[v] = np.inf

    for i in range(g):
        r = i
        while parent[r] != r:
            r = parent[r]
        parent[i] = r
    labels = np.empty(g, dtype=np.int32)
    labels[active] = np.arange(known_k, dtype=np.int32)
    return labels[parent[inverse]]


# Backward-compatible alias matching the manuscript's row-cached/heap naming
exact_canonical_row_cached_upgma = exact_canonical_heap_upgma


def exact_rational_canonical_upgma(
    tags: np.ndarray, inverse: np.ndarray, counts: np.ndarray, known_k: int
) -> np.ndarray:
    """Arbitrary-precision Python int cross-multiplied canonical (i < j) weighted UPGMA.

    Eliminates even theoretical IEEE 754 float64 distinct-rational tie collisions for four
    disjoint active clusters above N > (256 * 2^50)^(1/4) ~= 23,170 in [4, 5] (32,768 in [1, 2)).
    Implemented as an unaccelerated pure-Python O(G^3) exact verification oracle intended for
    moderate atom counts (e.g. G <= 600); for large G > 4,096 use ``exact_canonical_heap_upgma``
    or ``nn_chain_upgma_full``.
    """
    g = len(tags)
    if g < known_k:
        raise ValueError(f"G={g} < known_k={known_k}")
    if g == known_k:
        return inverse.astype(np.int32)
    mism = _weighted_mismatches(tags, counts)
    active = list(range(g))
    w = [int(c) for c in counts]
    m_mat = [[int(mism[i, j]) for j in range(g)] for i in range(g)]
    members = [[i] for i in range(g)]

    while len(active) > known_k:
        best_num = None
        best_den = 1
        best_pair = (-1, -1)
        na = len(active)
        for ia in range(na):
            u = active[ia]
            wu = w[u]
            mu = m_mat[u]
            for ib in range(ia + 1, na):
                v = active[ib]
                num = mu[v]
                den = wu * w[v]
                if best_num is None or num * best_den < best_num * den:
                    best_num = num
                    best_den = den
                    best_pair = (ia, ib)
        ia, ib = best_pair
        u, v = active[ia], active[ib]
        for idx in active:
            if idx != u and idx != v:
                s = m_mat[u][idx] + m_mat[v][idx]
                m_mat[u][idx] = s
                m_mat[idx][u] = s
        w[u] += w[v]
        members[u].extend(members[v])
        active.pop(ib)

    atom_lab = np.empty(g, dtype=np.int32)
    for cid, u in enumerate(active):
        for a in members[u]:
            atom_lab[a] = cid
    return atom_lab[inverse]


def nn_chain_upgma_full(
    tags: np.ndarray,
    inverse: np.ndarray,
    counts: np.ndarray,
    known_k: int,
    *,
    return_diagnostics: bool = False,
) -> np.ndarray | tuple[np.ndarray, int, int]:
    """True O(G^2) nearest-neighbour-chain weighted UPGMA (Murtagh 1983).

    Executes all G - 1 merges with a cycle-safe tie rule (preferring chain[-2] within 1e-15),
    clamps sub-1e-12 float64 rounding drift so monotone UPGMA heights never invert, sorts merges
    by ``(height, creation_id)`` to guarantee zero parent-before-child topological violations,
    and cuts into exact ``known_k`` clusters.
    """
    g = len(tags)
    if g < known_k:
        raise ValueError(f"G={g} < known_k={known_k}")
    if g == known_k:
        out = inverse.astype(np.int32)
        return (out, 0, 0) if return_diagnostics else out

    m_views = tags.shape[1]
    d_mat = np.zeros((g, g), dtype=np.float64)
    for col in tags.T:
        d_mat += col[:, None] != col
    d_mat /= float(m_views)
    np.fill_diagonal(d_mat, np.inf)

    w = counts.astype(np.float64).copy()
    active = np.ones(g, dtype=bool)
    slot_id = np.arange(g, dtype=np.int32)
    slot_height = np.zeros(g, dtype=np.float64)
    merges: list[tuple[int, int, float]] = []
    inversions = 0
    chain: list[int] = []

    for step in range(g - 1):
        if not chain:
            chain.append(int(np.flatnonzero(active)[0]))
        while True:
            cur = chain[-1]
            row = d_mat[cur]
            nxt = int(np.argmin(row))
            best_d = float(row[nxt])
            if len(chain) >= 2 and float(row[chain[-2]]) <= best_d + 1e-15:
                prev = chain[-2]
                chain.pop()
                chain.pop()
                u, v = (cur, prev) if cur < prev else (prev, cur)
                h = float(d_mat[u, v])
                prev_max_h = max(slot_height[u], slot_height[v])
                if h + 1e-12 < prev_max_h:
                    inversions += 1
                h_mono = max(h, prev_max_h)
                merges.append((int(slot_id[u]), int(slot_id[v]), h_mono))
                wu, wv = w[u], w[v]
                wt = wu + wv
                new_d = (wu * d_mat[u] + wv * d_mat[v]) / wt
                d_mat[u] = new_d
                d_mat[:, u] = new_d
                d_mat[u, u] = np.inf
                d_mat[v] = np.inf
                d_mat[:, v] = np.inf
                w[u] = wt
                slot_id[u] = g + step
                slot_height[u] = h_mono
                active[v] = False
                break
            else:
                chain.append(nxt)

    merges_with_id = [(u_id, v_id, h, g + idx) for idx, (u_id, v_id, h) in enumerate(merges)]
    merges_with_id.sort(key=lambda x: (x[2], x[3]))

    created = set(range(g))
    topo_violations = 0
    for u_id, v_id, _, nid in merges_with_id:
        if u_id not in created or v_id not in created:
            topo_violations += 1
        created.add(nid)

    parent = list(range(2 * g))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for step in range(g - known_k):
        u_id, v_id, _, nid = merges_with_id[step]
        parent[_find(u_id)] = nid
        parent[_find(v_id)] = nid

    roots: dict[int, int] = {}
    atom_lab = np.empty(g, dtype=np.int32)
    nxt_lbl = 0
    for leaf in range(g):
        r = _find(leaf)
        if r not in roots:
            roots[r] = nxt_lbl
            nxt_lbl += 1
        atom_lab[leaf] = roots[r]

    if nxt_lbl != known_k:
        raise RuntimeError(f"Expected {known_k} clusters, got {nxt_lbl}")
    if topo_violations != 0:
        raise RuntimeError(f"Topological violations detected: {topo_violations}")
    out = atom_lab[inverse]
    return (out, inversions, topo_violations) if return_diagnostics else out


@contextmanager
def uncapped_consensus_context(solver: str = "exact_canonical_heap"):
    """Temporarily wire an uncapped quotient-atom solver into ``scmetabasin.clusterer.consensus_partition``.

    Removes frozen v0.4.0's ``G <= 4,096`` cell-level fallback during ``scMetaBasin.fit_predict()``
    for ``method == 'average'`` without modifying the installed ``scMetaBasin v0.4.0`` package.
    Supported values for ``solver``: ``'exact_canonical_heap'`` (default, bit-exact with v0.4.0),
    ``'nn_chain'`` (non-canonical O(G^2)), and ``'exact_rational'`` (moderate-G verification oracle).
    """
    import scmetabasin.clusterer as smb_clust

    dispatch = {
        "exact_canonical_heap": exact_canonical_heap_upgma,
        "exact_canonical_row_cached": exact_canonical_heap_upgma,
        "nn_chain": nn_chain_upgma_full,
        "exact_rational": exact_rational_canonical_upgma,
    }
    if solver not in dispatch:
        raise ValueError(f"Unknown solver {solver!r}; expected one of {sorted(dispatch)}.")
    solver_fn = dispatch[solver]
    orig_fn = smb_clust.consensus_partition

    def _patched_consensus_partition(partitions, known_k, method="average", _atoms=None):
        parts = np.asarray(partitions)
        n_runs = parts.shape[0]
        if method == "average" and n_runs:
            realized = [len(np.unique(p)) for p in parts]
            if any(k != known_k for k in realized):
                raise RuntimeError("A source partition does not match predeclared known K.")
            tags, inverse, counts = smb_clust._joint_atoms(parts)
            if _atoms is not None:
                _atoms.extend((inverse, counts))
            if len(tags) < known_k:
                raise RuntimeError("Cannot produce the requested number of clusters.")
            return solver_fn(tags, inverse, counts.copy(), known_k)
        return orig_fn(partitions, known_k, method=method, _atoms=_atoms)

    smb_clust.consensus_partition = _patched_consensus_partition
    try:
        yield
    finally:
        smb_clust.consensus_partition = orig_fn


def select_dominant_fallback_dedup(nodes) -> list:
    """View-deduplicated dominant-basin selector fixing the v0.4.0 50/50 single-view edge case.

    Standalone reference selector retaining at most one dominant basin (highest share >= 0.50
    with node K_eff >= 1.5; exact ties broken deterministically by effective K, medoid stability,
    and smallest basin_id) per distinct representation and requiring >= 2 distinct representations.
    """
    best_by_rep: dict[str, tuple[tuple[float, float, float, int], object]] = {}
    for node in nodes:
        if node.basin_fraction < 0.50:
            continue
        counts = np.unique(node.labels, return_counts=True)[1]
        probs = counts / counts.sum()
        eff_k = float(np.exp(-np.sum(probs * np.log(probs))))
        if eff_k < 1.5:
            continue
        rep = node.representation
        key = (
            float(node.basin_fraction),
            eff_k,
            float(getattr(node, "medoid_stability", 0.0)),
            -int(getattr(node, "basin_id", 0)),
        )
        prev = best_by_rep.get(rep)
        if prev is None or key > prev[0]:
            best_by_rep[rep] = (key, node)
    if len(best_by_rep) < 2:
        return []
    return [best_by_rep[rep][1] for rep in sorted(best_by_rep)]
