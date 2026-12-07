"""Export ranked qualifying alternatives, local K+1 refinements, and post-selection boundary adjudication."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import mannwhitneyu
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics.cluster import contingency_matrix


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    q = ranked * float(m) / np.arange(1, m + 1, dtype=np.float64)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def primary_split_and_kplus1(
    default_labels: np.ndarray,
    alt_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Identify the primary disagreement split of a #1 Default cluster and form a local K+1 refinement.

    Selects the #1 Default cluster ``outer_c`` whose two largest overlapping #2 Alternative
    subclusters ``(A, B)`` maximise ``|A| * |B|`` (breaking ties deterministically by cluster ID),
    assigning ``B`` to ``max(default_labels) + 1`` while preserving all other clusters intact to
    prevent compensatory K-to-K merges in unrelated compartments.
    """
    p_def = np.asarray(default_labels, dtype=np.int32)
    p_alt = np.asarray(alt_labels, dtype=np.int32)
    best_prod = -1
    best_pair: tuple[int, int, int] | None = None
    for cl_d in np.unique(p_def):
        mk_d = p_def == cl_d
        ids_a, sz_a = np.unique(p_alt[mk_d], return_counts=True)
        if len(ids_a) >= 2:
            ord_i = np.lexsort((ids_a, -sz_a))
            i0, i1 = int(ord_i[0]), int(ord_i[1])
            prod = int(sz_a[i0]) * int(sz_a[i1])
            if prod > best_prod:
                best_prod = prod
                best_pair = (int(cl_d), int(ids_a[i0]), int(ids_a[i1]))
    p_kp1 = p_def.copy()
    if best_pair is None:
        z = np.zeros(len(p_def), dtype=bool)
        return p_kp1, z, z, -1
    outer_c, a_id, b_id = best_pair
    m_a = (p_def == outer_c) & (p_alt == a_id)
    m_b = (p_def == outer_c) & (p_alt == b_id)
    p_kp1[m_b] = int(p_kp1.max()) + 1
    return p_kp1, m_a, m_b, outer_c


def _descriptive_hvg_de(x_log_hvg: np.ndarray, m_a: np.ndarray, m_b: np.ndarray) -> tuple[int, float]:
    """Descriptive log2FC (pseudocount 0.1 on expm1 scale) and Mann-Whitney BH-FDR across input HVGs.

    Reported for descriptive marker magnitude only; post-clustering Mann-Whitney testing on the
    same HVGs used to fit partitions is not used as a standalone statistical filter.
    """
    na, nb = int(m_a.sum()), int(m_b.sum())
    if na < 5 or nb < 5 or x_log_hvg.shape[1] == 0:
        return 0, 0.0
    xa = np.expm1(np.asarray(x_log_hvg[m_a], dtype=np.float64))
    xb = np.expm1(np.asarray(x_log_hvg[m_b], dtype=np.float64))
    lfc = np.log2((xa.mean(axis=0) + 0.1) / (xb.mean(axis=0) + 0.1))
    cand_j = np.flatnonzero(np.abs(lfc) >= 1.0)
    max_abs = float(np.max(np.abs(lfc))) if len(lfc) else 0.0
    if len(cand_j) == 0:
        return 0, max_abs
    pvals = np.ones(x_log_hvg.shape[1], dtype=np.float64)
    for j in cand_j:
        va, vb = x_log_hvg[m_a, j], x_log_hvg[m_b, j]
        if np.all(va == va[0]) and np.all(vb == vb[0]) and va[0] == vb[0]:
            pvals[j] = 1.0
        else:
            pvals[j] = float(mannwhitneyu(va, vb, alternative="two-sided").pvalue)
    fdr = _bh_fdr(pvals)
    sig = (np.abs(lfc) >= 1.0) & (fdr < 0.01)
    return int(sig.sum()), max_abs


def _between_ss_ratio(z_mat: np.ndarray, labels_binary: np.ndarray) -> float:
    m0 = labels_binary == 0
    m1 = ~m0
    n0, n1 = int(m0.sum()), int(m1.sum())
    if n0 == 0 or n1 == 0:
        return 0.0
    mu = z_mat.mean(axis=0)
    sst = float(np.sum((z_mat - mu) ** 2))
    if sst <= 1e-12:
        return 0.0
    d0 = z_mat[m0].mean(axis=0) - mu
    d1 = z_mat[m1].mean(axis=0) - mu
    ssb = float(n0 * np.sum(d0 ** 2) + n1 * np.sum(d1 ** 2))
    return float(ssb / sst)


def parametric_nb_split_null_test(
    x_log_hvg: np.ndarray,
    m_a: np.ndarray,
    m_b: np.ndarray,
    *,
    n_null_draws: int = 99,
    max_eval_genes: int = 200,
    max_null_cells: int = 2000,
    target_sum: float = 1e4,
    random_state: int = 42,
) -> tuple[float, float]:
    """Post-selection single-cluster parametric Negative Binomial split-null test.

    Fits a homogeneous single-cluster Gamma-Poisson (Negative Binomial) model to the merged parent
    subset ``C = m_a | m_b`` (reconstructing effective cell library sizes and method-of-moments
    gene overdispersions), simulates ``n_null_draws`` synthetic single-cluster NB count matrices,
    subjects each null draw to unsupervised 2-means bisection on top PCs to account for
    post-clustering selection bias, and returns ``(obs_r2, p_value)``.
    """
    idx_a = np.flatnonzero(m_a)
    idx_b = np.flatnonzero(m_b)
    if len(idx_a) < 5 or len(idx_b) < 5 or int(n_null_draws) < 1:
        return 0.0, 1.0
    rng = np.random.default_rng(int(random_state))
    idx_c = np.concatenate([idx_a, idx_b])
    obs_bin = np.concatenate([np.zeros(len(idx_a), dtype=np.int32), np.ones(len(idx_b), dtype=np.int32)])
    if len(idx_c) > int(max_null_cells):
        frac_a = len(idx_a) / float(len(idx_c))
        k_a = max(5, min(len(idx_a), int(round(max_null_cells * frac_a))))
        k_b = max(5, min(len(idx_b), int(max_null_cells) - k_a))
        sel_a = rng.choice(idx_a, size=k_a, replace=False)
        sel_b = rng.choice(idx_b, size=k_b, replace=False)
        idx_c = np.concatenate([sel_a, sel_b])
        obs_bin = np.concatenate([np.zeros(len(sel_a), dtype=np.int32), np.ones(len(sel_b), dtype=np.int32)])

    x_sub = np.asarray(x_log_hvg[idx_c], dtype=np.float64)
    u_cp = np.maximum(np.expm1(x_sub), 0.0)

    # Reconstruct effective cell total UMIs from smallest positive CP10k quantum per cell
    pos_masked = np.where(u_cp > 1e-6, u_cp, np.inf)
    min_pos = np.min(pos_masked, axis=1)
    lib_hat = np.where(np.isfinite(min_pos) & (min_pos > 0.0), target_sum / min_pos, target_sum)
    lib_hat = np.clip(lib_hat, 200.0, 2.5e5)

    var_g = np.var(x_sub, axis=0)
    g_keep = min(int(max_eval_genes), x_sub.shape[1])
    top_g = np.argsort(-var_g, kind="mergesort")[:g_keep]
    x_eval = x_sub[:, top_g]
    u_eval = u_cp[:, top_g]
    counts_hat = np.maximum(np.rint(u_eval * (lib_hat[:, None] / target_sum)), 0.0)

    # Standardise observed log-expression and measure observed split variance ratio
    sd_obs = np.std(x_eval, axis=0)
    sd_obs = np.where(sd_obs > 1e-8, sd_obs, 1.0)
    z_obs = (x_eval - x_eval.mean(axis=0)) / sd_obs
    r2_obs = _between_ss_ratio(z_obs, obs_bin)
    if r2_obs <= 1e-8:
        return 0.0, 1.0

    # Fit homogeneous single-cluster NB parameters (mu_{ig} = lib_i * p_g, overdispersion alpha_g)
    sum_lib = float(np.sum(lib_hat))
    p_g = np.maximum(counts_hat.sum(axis=0) / max(sum_lib, 1.0), 1e-9)
    mu_mat = lib_hat[:, None] * p_g[None, :]
    num_alpha = np.sum((counts_hat - mu_mat) ** 2 - mu_mat, axis=0)
    den_alpha = np.maximum(np.sum(mu_mat ** 2, axis=0), 1e-8)
    alpha_g = np.clip(num_alpha / den_alpha, 1e-3, 25.0)
    shape_g = 1.0 / alpha_g
    scale_mat = alpha_g[None, :] * mu_mat

    n_pcs = min(10, len(idx_c) - 1, g_keep)
    ge_count = 0
    for b in range(int(n_null_draws)):
        lam_sim = rng.gamma(shape=shape_g[None, :], scale=scale_mat)
        c_sim = rng.poisson(lam_sim).astype(np.float64)
        # Re-scale simulated subset counts by simulated library ratio matched to full-transcriptome depth
        lib_sim = np.maximum(lib_hat + (c_sim.sum(axis=1) - mu_mat.sum(axis=1)), 1.0)
        x_sim = np.log1p(c_sim * (target_sum / lib_sim[:, None]))
        sd_s = np.std(x_sim, axis=0)
        sd_s = np.where(sd_s > 1e-8, sd_s, 1.0)
        z_sim = (x_sim - x_sim.mean(axis=0)) / sd_s
        if n_pcs >= 2 and g_keep > n_pcs:
            pcs_sim = PCA(n_components=n_pcs, svd_solver="randomized", random_state=int(random_state) + b).fit_transform(z_sim)
        else:
            pcs_sim = z_sim
        km_lbl = KMeans(n_clusters=2, n_init=5, random_state=int(random_state) + b).fit_predict(pcs_sim)
        r2_sim = _between_ss_ratio(z_sim, km_lbl)
        if r2_sim >= r2_obs - 1e-12:
            ge_count += 1
    p_val = float(1 + ge_count) / float(int(n_null_draws) + 1)
    return float(r2_obs), p_val


def adjudicate_boundary_split(
    x_log_hvg: np.ndarray | None,
    m_a: np.ndarray,
    m_b: np.ndarray,
    *,
    m_views: int,
    min_views: int = 3,
    min_cells: int = 25,
    n_null_draws: int = 99,
    alpha_null: float = 0.05,
    random_state: int = 42,
) -> dict:
    """Evaluate structural view/size criteria and post-selection NB split-null adjudication."""
    na, nb = int(m_a.sum()), int(m_b.sum())
    passes_structural = (int(m_views) >= int(min_views)) and (na >= int(min_cells)) and (nb >= int(min_cells))
    if x_log_hvg is None:
        return {
            "n_split_A": na,
            "n_split_B": nb,
            "descriptive_n_hvg_de_ge1_fdr01": None,
            "descriptive_max_abs_log2fc": None,
            "nb_split_null_r2": None,
            "nb_split_null_p": None,
            "passes_structural_gate": bool(passes_structural),
            "passes_unimodal_adjudication": bool(passes_structural),
            "adjudication_mode": "structural_only_no_expression",
        }
    n_de, max_lfc = _descriptive_hvg_de(x_log_hvg, m_a, m_b)
    r2_obs, p_null = parametric_nb_split_null_test(
        x_log_hvg,
        m_a,
        m_b,
        n_null_draws=int(n_null_draws),
        random_state=int(random_state),
    )
    passes_all = bool(passes_structural and (p_null < float(alpha_null)))
    return {
        "n_split_A": na,
        "n_split_B": nb,
        "descriptive_n_hvg_de_ge1_fdr01": int(n_de),
        "descriptive_max_abs_log2fc": float(max_lfc),
        "nb_split_null_r2": float(r2_obs),
        "nb_split_null_p": float(p_null),
        "passes_structural_gate": bool(passes_structural),
        "passes_unimodal_adjudication": passes_all,
        "adjudication_mode": "structural_plus_parametric_nb_split_null",
    }


def export_qualifying_alternatives_and_atoms(
    model,
    *,
    x_log_hvg: np.ndarray | None = None,
    adjudicate: bool = False,
    min_views: int = 3,
    min_cells: int = 25,
    n_null_draws: int = 99,
    alpha_null: float = 0.05,
    random_state: int = 42,
) -> dict:
    """Extract ranked eligible metabasins, qualifying alternatives, local K+1 refinements, and atoms.

    Matches frozen scMetaBasin v0.4.0's exact selection cascade (``clusterer.py:648-673`` and
    ``examples/export_alternatives_and_atoms.py:34-73``): when ``model.s1b_fallback_`` is True,
    returns an empty ``eligible_table`` (dominant-basin fallback yields zero qualifying
    alternatives); otherwise applies the sequential non-empty cascade so sub-0.20 fallthrough
    runs preserve their ranked eligible metabasins and boundaries.
    """
    mt = model.meta_table_.copy()
    if getattr(model, "s1b_fallback_", False):
        elig = mt.iloc[0:0].copy()
    else:
        pool = mt[(mt["candidate_count"] >= 2) & np.isfinite(mt["crossrep_mean_ARI"])].copy()
        for cond in (
            pool["effective_k"] >= 1.5,
            pool["mean_basin_fraction"] >= 0.20,
            pool["candidate_count"] >= 3,
        ):
            filtered = pool.loc[cond]
            if len(filtered):
                pool = filtered
        elig = pool.sort_values(
            ["frozen_score", "crossrep_mean_ARI", "candidate_count", "stable_signature", "meta_id"],
            ascending=[False, False, False, True, True],
        ).reset_index(drop=True)

    elig["is_qualifying_default"] = [i == 0 for i in range(len(elig))]
    elig["is_qualifying_alternative"] = [i >= 1 for i in range(len(elig))]

    default_labels = np.asarray(model.labels_, dtype=np.int32)
    _, left_inv = np.unique(default_labels, return_inverse=True)
    boundaries = {}
    recommended_kplus1 = default_labels.copy()
    selected_kplus1_meta_id: int | None = None

    for _, row in elig[elig["is_qualifying_alternative"]].iterrows():
        mid = int(row["meta_id"])
        m_views = int(row["candidate_count"])
        alt_labels = np.asarray(model.meta_labels_[mid], dtype=np.int32)
        _, right_inv = np.unique(alt_labels, return_inverse=True)
        cm = contingency_matrix(left_inv, right_inv)
        ri, ci = linear_sum_assignment(cm, maximize=True)
        aligned_idx = np.full(int(right_inv.max()) + 1, -1, dtype=np.int32)
        aligned_idx[ci] = ri
        alt_aligned_idx = aligned_idx[right_inv]
        reassigned = left_inv != alt_aligned_idx

        kplus1_labels, m_a, m_b, outer_c = primary_split_and_kplus1(default_labels, alt_labels)
        entry = {
            "alt_labels": alt_labels,
            "alt_aligned": alt_aligned_idx,
            "reassigned_mask": reassigned,
            "n_reassigned": int(np.sum(reassigned)),
            "local_kplus1_labels": kplus1_labels,
            "outer_default_cluster": int(outer_c),
            "split_mask_A": m_a,
            "split_mask_B": m_b,
            "n_split_A": int(m_a.sum()),
            "n_split_B": int(m_b.sum()),
        }
        if adjudicate:
            adj = adjudicate_boundary_split(
                x_log_hvg,
                m_a,
                m_b,
                m_views=m_views,
                min_views=min_views,
                min_cells=min_cells,
                n_null_draws=n_null_draws,
                alpha_null=alpha_null,
                random_state=int(random_state) + mid,
            )
            entry["adjudication"] = adj
            if selected_kplus1_meta_id is None and adj["passes_unimodal_adjudication"]:
                recommended_kplus1 = kplus1_labels.copy()
                selected_kplus1_meta_id = mid
        boundaries[mid] = entry

    return {
        "selection_mode": str(model.selection_mode_),
        "selected_meta_id": int(model.selected_meta_id_),
        "default_labels": default_labels,
        "recommended_kplus1_labels": recommended_kplus1,
        "selected_kplus1_meta_id": selected_kplus1_meta_id,
        "atom_labels": np.asarray(model.atom_labels_, dtype=np.int32),
        "n_atoms": int(model.n_atoms_),
        "eligible_table": elig,
        "qualifying_boundaries": boundaries,
    }
