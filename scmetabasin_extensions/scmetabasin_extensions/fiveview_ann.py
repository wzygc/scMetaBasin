"""Approximate 2,000-D cosine PyNNDescent five-view builder and deterministic Det5 bank."""
from __future__ import annotations

import numpy as np
from scipy import sparse


def _global_knn_pynndescent(
    x_ord: np.ndarray,
    *,
    n_neighbors: int = 30,
    random_state: int = 42,
    low_memory: bool = True,
    n_jobs: int = 1,
    n_trees: int | None = None,
    diversify_prob: float | None = None,
    pruning_degree_multiplier: float | None = None,
) -> sparse.csr_matrix:
    from pynndescent import NNDescent

    n = len(x_ord)
    k = min(int(n_neighbors), n)
    kw: dict = dict(
        metric="cosine",
        n_neighbors=k,
        n_jobs=int(n_jobs),
        random_state=int(random_state),
        low_memory=bool(low_memory),
    )
    if n_trees is not None:
        kw["n_trees"] = int(n_trees)
    if diversify_prob is not None:
        kw["diversify_prob"] = float(diversify_prob)
    if pruning_degree_multiplier is not None:
        kw["pruning_degree_multiplier"] = float(pruning_degree_multiplier)
    index = NNDescent(np.ascontiguousarray(x_ord, dtype=np.float32), **kw)
    nbrs = np.asarray(index.neighbor_graph[0], dtype=np.int32).copy()
    ar = np.arange(n, dtype=np.int32)
    missing_self = np.flatnonzero(~(nbrs == ar[:, None]).any(axis=1))
    if len(missing_self):
        nbrs[missing_self, -1] = missing_self
    rows = np.repeat(ar, k)
    cols = nbrs.ravel()
    valid = (cols >= 0) & (cols < n)
    graph = sparse.csr_matrix(
        (np.ones(int(np.sum(valid)), dtype=np.float32), (rows[valid], cols[valid])),
        shape=(n, n),
    )
    graph.sum_duplicates()
    graph.data[:] = 1.0
    graph.sort_indices()
    return graph


def _init_gat_weights_zero_torch(dim: int, gat_seed: int) -> dict[str, np.ndarray]:
    import pathlib as _pl

    if int(dim) == 32 and int(gat_seed) == 42:
        here = _pl.Path(__file__).resolve()
        for cand in (
            here.parent / "data" / "gat_weights_dim32_seed42.npz",
            here.parents[1] / "gat_weights_dim32_seed42.npz",
            here.parent / "gat_weights_dim32_seed42.npz",
        ):
            if cand.exists():
                with np.load(cand, allow_pickle=False) as zf:
                    return {k: np.asarray(zf[k], dtype=np.float32) for k in ("W", "a_self", "a_neighs")}
    try:
        from scmetabasin.fiveview import initialize_gat_weights

        return initialize_gat_weights(dim, seed=gat_seed)
    except ImportError:
        rng = np.random.default_rng(int(gat_seed))
        bound_w = 1.414 * float(np.sqrt(6.0 / (2.0 * dim)))
        bound_a = 1.414 * float(np.sqrt(6.0 / (dim + 1.0)))
        return {
            "W": rng.uniform(-bound_w, bound_w, size=(dim, dim)).astype(np.float32),
            "a_self": rng.uniform(-bound_a, bound_a, size=(dim, 1)).astype(np.float32),
            "a_neighs": rng.uniform(-bound_a, bound_a, size=(dim, 1)).astype(np.float32),
        }


def _load_gat_weights_arg(gat_weights: dict[str, np.ndarray] | str | object | None) -> dict[str, np.ndarray] | None:
    if gat_weights is None or isinstance(gat_weights, dict):
        return gat_weights
    import pathlib as _pl

    if isinstance(gat_weights, (str, _pl.Path)):
        with np.load(_pl.Path(gat_weights), allow_pickle=False) as zf:
            return {k: np.asarray(zf[k], dtype=np.float32) for k in ("W", "a_self", "a_neighs")}
    raise TypeError("gat_weights must be a dict, path to a .npz archive, or None.")


def build_fiveview_ann(
    expression: np.ndarray,
    embedding: np.ndarray,
    *,
    gat_weights: dict[str, np.ndarray] | str | object | None = None,
    gat_seed: int = 42,
    batch_size: int = 128,
    n_neighbors: int = 30,
    use_ann_global: bool = True,
    ann_min_cells: int = 10000,
    deterministic_det5: bool = False,
    n_trees: int | None = None,
    diversify_prob: float | None = None,
    pruning_degree_multiplier: float | None = None,
    random_state: int = 42,
    n_jobs: int = 1,
) -> dict[str, np.ndarray]:
    """Construct five-view RNA representations with optional 2,000-D PyNNDescent and Det5.

    When ``use_ann_global=True``, exact brute-force cosine search is used automatically
    below ``ann_min_cells`` (default 10,000, the empirical crossover where exact search is
    faster than PyNNDescent); pass ``ann_min_cells=0`` to force PyNNDescent at any ``N > n_neighbors``.
    ``gat_weights`` accepts either a parameter dict or a path to an archived ``.npz`` file
    (such as ``gat_weights_dim32_seed42.npz``, enabling bit-exact cross-PyTorch execution
    and numerically close [~5e-6 float32] zero-PyTorch execution).
    When ``deterministic_det5=True``, replaces random LocalGAT with the deterministic
    global symmetric cosine-graph propagation view ``pf_global_sym_k1``.
    """
    from scmetabasin.fiveview import (
        VIEW_NAMES,
        _canonical_knn,
        _feature_order,
        _knn,
        _matrix,
        _symmetric_normalize,
    )

    x = _matrix(expression, "expression")
    z = _matrix(embedding, "embedding")
    if len(x) != len(z) or len(z) < 2:
        raise ValueError("expression and embedding must share >=2 rows.")
    for name, value in [("batch_size", batch_size), ("n_neighbors", n_neighbors)]:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    gat_weights_dict = _load_gat_weights_arg(gat_weights)
    if not deterministic_det5 and gat_weights_dict is not None:
        dim = z.shape[1]
        for key, shape in [("W", (dim, dim)), ("a_self", (dim, 1)), ("a_neighs", (dim, 1))]:
            if key not in gat_weights_dict:
                raise ValueError(f"Missing GAT parameter {key}.")
            val = _matrix(gat_weights_dict[key], key)
            if val.shape != shape:
                raise ValueError(f"{key} must have shape {shape}; got {val.shape}.")
    order, duplicates = _feature_order(x, z)
    x_ord, z_ord = x[order], z[order]

    batch_parts: list[np.ndarray] = []
    gat_parts: list[np.ndarray] = []
    if not deterministic_det5:
        weights = gat_weights_dict if gat_weights_dict is not None else _init_gat_weights_zero_torch(z.shape[1], gat_seed)
        try:
            import torch

            tensors = {k: torch.from_numpy(np.asarray(weights[k], dtype=np.float32).copy()) for k in ("W", "a_self", "a_neighs")}
            with torch.inference_mode():
                for start in range(0, len(z_ord), batch_size):
                    xb = x_ord[start : start + batch_size]
                    zb = z_ord[start : start + batch_size]
                    gb = _knn(xb, n_neighbors)
                    zt = torch.from_numpy(zb)
                    h = torch.mm(zt, tensors["W"])
                    logits = torch.mm(h, tensors["a_self"]) + torch.mm(h, tensors["a_neighs"]).T
                    logits = torch.nn.functional.leaky_relu(logits, negative_slope=0.3)
                    mask = torch.from_numpy(gb.toarray())
                    masked = torch.where(mask > 0, logits, -9e15 * torch.ones_like(mask))
                    att = torch.nn.functional.elu(torch.matmul(torch.softmax(masked, dim=1), h))
                    gat_parts.append((att + zt).numpy())
                    sym = ((gb + gb.T) * 0.5).tocsr()
                    batch_parts.append(_symmetric_normalize(sym).dot(zb) + zb)
        except ImportError:
            w_np = np.asarray(weights["W"], dtype=np.float32)
            as_np = np.asarray(weights["a_self"], dtype=np.float32)
            an_np = np.asarray(weights["a_neighs"], dtype=np.float32)
            for start in range(0, len(z_ord), batch_size):
                xb = x_ord[start : start + batch_size]
                zb = z_ord[start : start + batch_size]
                gb = _knn(xb, n_neighbors)
                h = zb @ w_np
                logits = (h @ as_np) + (h @ an_np).T
                logits = np.where(logits >= 0.0, logits, 0.3 * logits).astype(np.float32)
                mask = gb.toarray() > 0
                masked = np.where(mask, logits, np.float32(-9e15))
                row_max = np.max(masked, axis=1, keepdims=True)
                exp_m = np.where(mask, np.exp(masked - row_max), np.float32(0.0))
                probs = exp_m / np.maximum(exp_m.sum(axis=1, keepdims=True), np.float32(1e-30))
                pre_elu = probs @ h
                att = np.where(pre_elu > 0.0, pre_elu, np.expm1(pre_elu)).astype(np.float32)
                gat_parts.append(att + zb)
                sym = ((gb + gb.T) * 0.5).tocsr()
                batch_parts.append(_symmetric_normalize(sym).dot(zb) + zb)
    else:
        for start in range(0, len(z_ord), batch_size):
            xb = x_ord[start : start + batch_size]
            zb = z_ord[start : start + batch_size]
            gb = _knn(xb, n_neighbors)
            sym = ((gb + gb.T) * 0.5).tocsr()
            batch_parts.append(_symmetric_normalize(sym).dot(zb) + zb)

    if isinstance(ann_min_cells, bool) or not isinstance(ann_min_cells, (int, np.integer)) or ann_min_cells < 0:
        raise ValueError("ann_min_cells must be a non-negative integer.")
    if use_ann_global and len(x_ord) >= max(int(ann_min_cells), int(n_neighbors) + 1):
        g_glob = _global_knn_pynndescent(
            x_ord,
            n_neighbors=n_neighbors,
            random_state=random_state,
            n_jobs=n_jobs,
            n_trees=n_trees,
            diversify_prob=diversify_prob,
            pruning_degree_multiplier=pruning_degree_multiplier,
        )
    else:
        g_glob = _canonical_knn(x_ord, n_neighbors)

    union_op = _symmetric_normalize(g_glob.maximum(g_glob.T).tocsr())
    mutual_op = _symmetric_normalize(g_glob.minimum(g_glob.T).tocsr())
    union_op.sort_indices()
    mutual_op.sort_indices()

    bank: dict[str, np.ndarray] = {
        VIEW_NAMES[0]: z_ord.copy(),
        VIEW_NAMES[2]: np.concatenate(batch_parts, axis=0).astype(np.float32),
        VIEW_NAMES[3]: (union_op.dot(z_ord) + z_ord).astype(np.float32),
        VIEW_NAMES[4]: (mutual_op.dot(z_ord) + z_ord).astype(np.float32),
    }
    if deterministic_det5:
        sym_glob = ((g_glob + g_glob.T) * 0.5).tocsr()
        sym_op = _symmetric_normalize(sym_glob)
        sym_op.sort_indices()
        bank["pf_global_sym_k1"] = (sym_op.dot(z_ord) + z_ord).astype(np.float32)
    else:
        bank[VIEW_NAMES[1]] = (np.concatenate(gat_parts, axis=0) + z_ord).astype(np.float32)

    for name in bank:
        if name == VIEW_NAMES[0]:
            continue
        for grp in duplicates:
            bank[name][grp] = bank[name][grp].mean(axis=0, dtype=np.float64)
    restore = np.argsort(order)
    return {name: vals[restore] for name, vals in bank.items()}


def build_det5_views(
    expression: np.ndarray,
    embedding: np.ndarray,
    *,
    batch_size: int = 128,
    n_neighbors: int = 30,
    use_ann_global: bool = True,
    **kwargs,
) -> dict[str, np.ndarray]:
    """Convenience wrapper building the deterministic five-view Det5 bank (zero random weights)."""
    return build_fiveview_ann(
        expression,
        embedding,
        batch_size=batch_size,
        n_neighbors=n_neighbors,
        use_ann_global=use_ann_global,
        deterministic_det5=True,
        **kwargs,
    )
