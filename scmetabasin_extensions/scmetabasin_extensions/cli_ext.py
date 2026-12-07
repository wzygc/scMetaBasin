"""End-to-end single-step workflow and companion CLI (`scmetabasin-ext`) for scMetaBasin."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import pathlib
import warnings
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA

BOUNDARY_SUMMARY_COLUMNS = [
    "alt_rank",
    "meta_id",
    "candidate_views",
    "crossrep_mean_ARI",
    "mean_basin_fraction",
    "frozen_score",
    "n_reassigned_cells",
    "reassigned_fraction",
    "outer_default_cluster",
    "n_split_A",
    "n_split_B",
    "descriptive_n_hvg_de_ge1_fdr01",
    "descriptive_max_abs_log2fc",
    "nb_split_null_r2",
    "nb_split_null_p",
    "passes_structural_gate",
    "passes_unimodal_adjudication",
    "adjudication_mode",
]


def _decode_str_array(raw) -> np.ndarray:
    arr = np.asarray(raw)
    if arr.dtype.kind == "S" or arr.dtype == object:
        return np.array([x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr], dtype=str)
    return arr.astype(str)


def _read_h5_obs_names(f) -> np.ndarray:
    obs = f["obs"]
    if hasattr(obs, "dtype") and obs.dtype.names:
        idx_name = obs.attrs.get("_index", "index")
        if isinstance(idx_name, (bytes, np.bytes_)):
            idx_name = idx_name.decode("utf-8")
        return _decode_str_array(obs[idx_name])
    idx_key = obs.attrs.get("_index", "_index")
    if isinstance(idx_key, (bytes, np.bytes_)):
        idx_key = idx_key.decode("utf-8")
    if idx_key not in obs:
        for fallback_key in ("_index", "index", "cell_id"):
            if fallback_key in obs:
                idx_key = fallback_key
                break
    node = obs[idx_key]
    if hasattr(node, "keys") and "categories" in node and "codes" in node:
        cats = _decode_str_array(node["categories"][:])
        codes = np.asarray(node["codes"][:], dtype=np.int64)
        return cats[codes]
    return _decode_str_array(node[:])


def _read_h5_matrix_node(node):
    import h5py

    if isinstance(node, h5py.Dataset):
        return np.asarray(node[...], dtype=np.float32)
    if isinstance(node, h5py.Group):
        enc = node.attrs.get("encoding-type", "")
        if isinstance(enc, (bytes, np.bytes_)):
            enc = enc.decode("utf-8")
        if {"data", "indices", "indptr"}.issubset(node.keys()):
            shape_attr = node.attrs.get("shape")
            if shape_attr is None:
                raise ValueError("Sparse HDF5 group missing 'shape' attribute.")
            shape = tuple(int(s) for s in shape_attr)
            data = np.asarray(node["data"][:], dtype=np.float32)
            indices = np.asarray(node["indices"][:], dtype=np.int32)
            indptr = np.asarray(node["indptr"][:], dtype=np.int64)
            if "csc" in str(enc).lower():
                return sparse.csc_matrix((data, indices, indptr), shape=shape).tocsr()
            return sparse.csr_matrix((data, indices, indptr), shape=shape)
        if "dataframe" in str(enc).lower() and "column-order" in node.attrs:
            cols = [c.decode("utf-8") if isinstance(c, (bytes, np.bytes_)) else str(c) for c in node.attrs["column-order"]]
            return np.column_stack([np.asarray(node[c][:], dtype=np.float32) for c in cols])
    raise ValueError("Unsupported HDF5 matrix node encoding.")


def _load_h5ad_lean(path: pathlib.Path, *, layer: str | None = None, obsm: str | None = None):
    """Stream only the requested X / layer / obsm slot and obs_names from an .h5ad file via h5py."""
    import h5py

    with h5py.File(path, "r") as f:
        cell_ids = _read_h5_obs_names(f)
        if obsm is not None:
            if "obsm" not in f or obsm not in f["obsm"]:
                avail = list(f["obsm"].keys()) if "obsm" in f else []
                raise KeyError(f"obsm key {obsm!r} not found in {path.name} (available: {avail}).")
            emb_arr = np.asarray(_read_h5_matrix_node(f["obsm"][obsm]), dtype=np.float32)
            return emb_arr, cell_ids
        if layer is not None:
            if "layers" not in f or layer not in f["layers"]:
                avail = list(f["layers"].keys()) if "layers" in f else []
                raise KeyError(f"Layer {layer!r} not found in {path.name} (available: {avail}).")
            return _read_h5_matrix_node(f["layers"][layer]), cell_ids
        if "X" not in f:
            raise KeyError(f"Primary matrix 'X' not found in {path.name}.")
        return _read_h5_matrix_node(f["X"]), cell_ids


def _h5ad_has_expression_slot(path: pathlib.Path, layer: str | None = None) -> bool:
    import h5py

    try:
        with h5py.File(path, "r") as f:
            if layer is not None:
                return "layers" in f and layer in f["layers"]
            return "X" in f
    except Exception:
        return False


def _load_input_matrix(path: pathlib.Path, *, layer: str | None = None, obsm: str | None = None):
    suffix = path.suffix.lower()
    if suffix == ".h5ad":
        try:
            return _load_h5ad_lean(path, layer=layer, obsm=obsm)
        except KeyError:
            raise
        except Exception:
            import anndata as ad

            adata = ad.read_h5ad(path)
            cell_ids = adata.obs_names.astype(str).to_numpy()
            if obsm is not None:
                if obsm not in adata.obsm:
                    raise KeyError(f"obsm key {obsm!r} not found in {path.name} (available: {list(adata.obsm)}).")
                emb = adata.obsm[obsm]
                emb_arr = emb.to_numpy(dtype=np.float32) if hasattr(emb, "to_numpy") else np.asarray(emb, dtype=np.float32)
                return emb_arr, cell_ids
            if layer is not None:
                if layer not in adata.layers:
                    raise KeyError(f"Layer {layer!r} not found in {path.name} (available: {list(adata.layers)}).")
                return adata.layers[layer], cell_ids
            return adata.X, cell_ids
    if obsm is not None:
        raise ValueError("--obsm requires an .h5ad input file.")
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as zf:
            if {"data", "indices", "indptr", "shape"}.issubset(zf.files):
                mat = sparse.csr_matrix((zf["data"], zf["indices"], zf["indptr"]), shape=tuple(zf["shape"]))
            elif "counts" in zf.files:
                mat = zf["counts"]
            elif "X" in zf.files:
                mat = zf["X"]
            else:
                raise KeyError(f"Unsupported .npz keys in {path.name}: {zf.files}")
            cell_ids = zf["cell_ids"].astype(str) if "cell_ids" in zf.files else np.array([f"cell_{i}" for i in range(mat.shape[0])])
            return mat, cell_ids
    if suffix in (".csv", ".tsv"):
        sep = "\t" if suffix == ".tsv" else ","
        df = pd.read_csv(path, sep=sep, index_col=0)
        return df.to_numpy(dtype=np.float32), df.index.astype(str).to_numpy()
    raise ValueError(f"Unsupported input format {suffix!r}; provide .h5ad, .npz, .csv, or .tsv.")


def _refresh_file_hashes(out_path: pathlib.Path) -> None:
    rows = []
    for p in sorted(out_path.iterdir()):
        if p.is_file() and p.name != "file_hashes.csv":
            rows.append({"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    pd.DataFrame(rows, columns=["file", "sha256"]).to_csv(out_path / "file_hashes.csv", index=False)


def run_scmetabasin_end_to_end(
    counts_or_path,
    output_dir: str | pathlib.Path,
    *,
    cell_ids: Sequence[str] | None = None,
    layer: str | None = None,
    obsm: str | None = None,
    precomputed_embedding: bool = False,
    expression_for_adjudication: sparse.spmatrix | np.ndarray | None = None,
    adjudicate_boundaries: bool = True,
    adjudication_null_draws: int = 99,
    n_clusters: int | None = None,
    view_mode: str = "fiveview_ann",
    gat_weights: dict[str, np.ndarray] | str | pathlib.Path | None = None,
    gat_seed: int = 42,
    ann_min_cells: int = 10000,
    use_ann_global: bool = True,
    n_jobs: int = 5,
    solver: str = "exact_canonical_heap",
    pure_anchored: bool | str = True,
    max_subsample: int | str = 4000,
    max_k: int = 19,
    autok_seeds: Sequence[int] = (41,),
    autok_scale_knn: bool = False,
    seeds: Sequence[int] = range(100),
    already_log_normalized: bool = False,
    overwrite: bool = False,
    v040_legacy: bool = False,
) -> dict:
    """Run preprocessing, view construction, clustering, and default + local-K+1 boundary export."""
    from scmetabasin import scMetaBasin
    from scmetabasin.result import save_scmetabasin_results
    from .export_qualifying import export_qualifying_alternatives_and_atoms
    from .fiveview_ann import _load_gat_weights_arg, build_det5_views, build_fiveview_ann
    from .parallel_fit import recommended_extensions_context
    from .preprocess import preprocess_scrna

    out_path = pathlib.Path(output_dir)
    if out_path.exists() and any(out_path.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Output directory {out_path} already exists and is non-empty; pass overwrite=True (or --overwrite) to replace it."
            )
        for existing in list(out_path.iterdir()):
            if existing.is_file():
                existing.unlink()
    out_path.mkdir(parents=True, exist_ok=True)

    if v040_legacy:
        use_ann_global = False
        pure_anchored = False
        max_subsample = 1000

    disk_path: pathlib.Path | None = None
    if isinstance(counts_or_path, (str, pathlib.Path)):
        disk_path = pathlib.Path(counts_or_path)
        counts, loaded_ids = _load_input_matrix(disk_path, layer=layer, obsm=obsm)
        if cell_ids is None:
            cell_ids = loaded_ids
    else:
        counts = counts_or_path
        if cell_ids is None:
            cell_ids = np.array([f"cell_{i}" for i in range(counts.shape[0])])
    cell_ids_arr = np.asarray(cell_ids, dtype=str)
    n_cells = len(cell_ids_arr)

    x_hvg_for_adj: np.ndarray | None = None
    if obsm is not None or precomputed_embedding:
        emb_mat = counts.toarray() if sparse.issparse(counts) else np.asarray(counts, dtype=np.float32)
        del counts
        emb_mat = np.ascontiguousarray(emb_mat, dtype=np.float32)
        if emb_mat.ndim != 2 or emb_mat.shape[1] < 2:
            raise ValueError("Precomputed embedding must be a 2D array with >= 2 components.")
        if emb_mat.shape[1] > 32:
            z_pca = np.ascontiguousarray(
                PCA(n_components=32, svd_solver="randomized", random_state=42).fit_transform(emb_mat),
                dtype=np.float32,
            )
        else:
            z_pca = emb_mat.copy()
        x_view = emb_mat
        if gat_weights is not None and view_mode == "fiveview_ann":
            gw_chk = _load_gat_weights_arg(gat_weights)
            if gw_chk is not None and gw_chk["W"].shape != (z_pca.shape[1], z_pca.shape[1]):
                warnings.warn(
                    f"Provided gat_weights expect dim={gw_chk['W'].shape[0]}, got embedding dim={z_pca.shape[1]}; "
                    f"falling back to deterministic seed-{gat_seed} weights for dim={z_pca.shape[1]}.",
                    UserWarning,
                    stacklevel=2,
                )
                gat_weights = None
    else:
        x_view, z_pca = preprocess_scrna(
            counts,
            already_log_normalized=already_log_normalized,
            copy_counts=(disk_path is None),
        )
        del counts
        gc.collect()

    if view_mode == "fiveview_ann":
        views = build_fiveview_ann(
            x_view,
            z_pca,
            gat_weights=gat_weights,
            gat_seed=int(gat_seed),
            use_ann_global=bool(use_ann_global),
            ann_min_cells=int(ann_min_cells),
        )
    elif view_mode == "det5":
        views = build_det5_views(x_view, z_pca, use_ann_global=bool(use_ann_global), ann_min_cells=int(ann_min_cells))
    elif view_mode == "fourview_nogat":
        v5 = build_det5_views(x_view, z_pca, use_ann_global=bool(use_ann_global), ann_min_cells=int(ann_min_cells))
        views = {k: v for k, v in v5.items() if k != "pf_global_sym_k1"}
    else:
        raise ValueError("view_mode must be 'fiveview_ann', 'det5', or 'fourview_nogat'.")

    # Release preprocessing intermediates before clustering to keep peak RAM lean at atlas scale
    del z_pca
    if not (obsm is not None or precomputed_embedding):
        if n_cells < 25000 or disk_path is None:
            x_hvg_for_adj = x_view
        del x_view
    else:
        del x_view
    gc.collect()

    if v040_legacy:
        from .parallel_fit import parallel_fit_context

        with parallel_fit_context(n_jobs=int(n_jobs), dedup_dominant_fallback=False):
            model = scMetaBasin(n_clusters=n_clusters, seeds=list(seeds))
            _ = model.fit_predict(views, cell_ids=cell_ids_arr)
    else:
        with recommended_extensions_context(
            n_jobs=int(n_jobs),
            solver=solver,
            pure_anchored=pure_anchored,
            dedup_dominant_fallback=True,
            max_subsample=max_subsample,
            max_k=int(max_k),
            autok_seeds=tuple(int(s) for s in autok_seeds),
            autok_dense_fallback=True,
            autok_scale_knn=bool(autok_scale_knn),
        ):
            model = scMetaBasin(n_clusters=n_clusters, seeds=list(seeds))
            _ = model.fit_predict(views, cell_ids=cell_ids_arr)

    del views
    gc.collect()

    save_scmetabasin_results(model, out_path, cell_ids=cell_ids_arr)

    # First check whether any qualifying alternatives exist before loading/computing expression HVGs
    prelim_diag = export_qualifying_alternatives_and_atoms(model, adjudicate=False)
    n_qual = int(prelim_diag["eligible_table"]["is_qualifying_alternative"].sum())
    if adjudicate_boundaries and n_qual > 0:
        if x_hvg_for_adj is None:
            if expression_for_adjudication is not None:
                x_hvg_for_adj, _ = preprocess_scrna(
                    expression_for_adjudication,
                    already_log_normalized=already_log_normalized,
                    copy_counts=True,
                )
            elif disk_path is not None and (
                (obsm is None and not precomputed_embedding)
                or (disk_path.suffix.lower() == ".h5ad" and _h5ad_has_expression_slot(disk_path, layer))
            ):
                expr_raw, _ = _load_input_matrix(disk_path, layer=layer, obsm=None)
                has_signal = (expr_raw.nnz > 0) if sparse.issparse(expr_raw) else bool(np.any(expr_raw > 0))
                if expr_raw.shape[1] >= 20 and has_signal:
                    x_hvg_for_adj, _ = preprocess_scrna(
                        expr_raw,
                        already_log_normalized=already_log_normalized,
                        copy_counts=False,
                    )
                del expr_raw
                gc.collect()
        diag = export_qualifying_alternatives_and_atoms(
            model,
            x_log_hvg=x_hvg_for_adj,
            adjudicate=True,
            n_null_draws=int(adjudication_null_draws),
        )
    else:
        diag = prelim_diag
    del x_hvg_for_adj
    gc.collect()

    diag["eligible_table"].to_csv(out_path / "eligible_metabasins.csv", index=False)

    cell_df = pd.DataFrame(
        {
            "cell_id": cell_ids_arr,
            "default_cluster": diag["default_labels"],
            "recommended_kplus1_cluster": diag["recommended_kplus1_labels"],
            "quotient_atom": diag["atom_labels"],
        }
    )
    b_rows = []
    for rank_idx, (_, erow) in enumerate(
        diag["eligible_table"][diag["eligible_table"]["is_qualifying_alternative"]].iterrows(), start=2
    ):
        mid = int(erow["meta_id"])
        binfo = diag["qualifying_boundaries"][mid]
        adj_info = binfo.get("adjudication", {})
        cell_df[f"alt_rank{rank_idx}_meta{mid}_cluster"] = binfo["alt_labels"]
        cell_df[f"alt_rank{rank_idx}_meta{mid}_aligned"] = binfo["alt_aligned"]
        cell_df[f"alt_rank{rank_idx}_meta{mid}_local_kplus1"] = binfo["local_kplus1_labels"]
        cell_df[f"alt_rank{rank_idx}_meta{mid}_is_boundary"] = binfo["reassigned_mask"]
        b_rows.append(
            {
                "alt_rank": rank_idx,
                "meta_id": mid,
                "candidate_views": int(erow["candidate_count"]),
                "crossrep_mean_ARI": float(erow["crossrep_mean_ARI"]),
                "mean_basin_fraction": float(erow["mean_basin_fraction"]),
                "frozen_score": float(erow["frozen_score"]),
                "n_reassigned_cells": int(binfo["n_reassigned"]),
                "reassigned_fraction": float(binfo["n_reassigned"] / len(cell_ids_arr)),
                "outer_default_cluster": int(binfo["outer_default_cluster"]),
                "n_split_A": int(binfo["n_split_A"]),
                "n_split_B": int(binfo["n_split_B"]),
                "descriptive_n_hvg_de_ge1_fdr01": adj_info.get("descriptive_n_hvg_de_ge1_fdr01"),
                "descriptive_max_abs_log2fc": adj_info.get("descriptive_max_abs_log2fc"),
                "nb_split_null_r2": adj_info.get("nb_split_null_r2"),
                "nb_split_null_p": adj_info.get("nb_split_null_p"),
                "passes_structural_gate": adj_info.get("passes_structural_gate"),
                "passes_unimodal_adjudication": adj_info.get("passes_unimodal_adjudication"),
                "adjudication_mode": adj_info.get("adjudication_mode", "not_evaluated"),
            }
        )
    cell_df.to_csv(out_path / "cell_partitions_and_boundaries.csv", index=False)
    pd.DataFrame(b_rows, columns=BOUNDARY_SUMMARY_COLUMNS).to_csv(
        out_path / "qualifying_boundaries_summary.csv", index=False
    )

    summary = {
        "n_cells": int(len(cell_ids_arr)),
        "n_clusters": int(model.n_clusters),
        "recommended_kplus1_n_clusters": int(len(np.unique(diag["recommended_kplus1_labels"]))),
        "selected_kplus1_meta_id": diag["selected_kplus1_meta_id"],
        "view_mode": view_mode,
        "input_mode": f"obsm:{obsm}" if obsm is not None else ("precomputed_embedding" if precomputed_embedding else "expression"),
        "use_ann_global": bool(use_ann_global),
        "pure_anchored_mode": str(pure_anchored),
        "selection_mode": diag["selection_mode"],
        "n_atoms": int(diag["n_atoms"]),
        "n_qualifying_alternatives": int(len(b_rows)),
        "n_adjudicated_alternatives": int(sum(1 for r in b_rows if r["passes_unimodal_adjudication"])),
        "auto_k_screening_cells": (
            int(model.auto_k_info_["screening_cells"]) if getattr(model, "auto_k_info_", None) else None
        ),
    }
    (out_path / "extension_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _refresh_file_hashes(out_path)
    return {"model": model, "diagnostics": diag, "summary": summary, "output_dir": out_path}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="scmetabasin-ext",
        description="End-to-end scMetaBasin companion CLI exporting default clusters, local K+1 refinements, and adjudicated boundaries.",
    )
    parser.add_argument("input", help="Input count/expression matrix (.h5ad, .npz, .csv, or .tsv)")
    parser.add_argument("-o", "--output-dir", required=True, help="Output directory for partitions and boundary tables")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing files in a non-empty output directory")
    parser.add_argument("--layer", default=None, help="Optional AnnData layer name (e.g. 'counts') when reading .h5ad")
    parser.add_argument(
        "--obsm",
        default=None,
        help="Optional AnnData .obsm key for precomputed/batch-integrated embeddings (e.g. 'X_pca_harmony' or 'X_scVI')",
    )
    parser.add_argument(
        "--no-adjudication",
        action="store_true",
        help="Skip post-selection parametric NB split-null adjudication on qualifying alternatives",
    )
    parser.add_argument(
        "--adjudication-null-draws",
        type=int,
        default=99,
        help="Monte Carlo draws for single-cluster NB split-null adjudication (default: 99)",
    )
    parser.add_argument("-k", "--n-clusters", type=int, default=None, help="Known K (omit for AutoK)")
    parser.add_argument(
        "--view-mode",
        choices=("fiveview_ann", "det5", "fourview_nogat"),
        default="fiveview_ann",
        help="Representation bank ('fiveview_ann' default; 'det5' or 'fourview_nogat' are seed-free and zero-PyTorch)",
    )
    parser.add_argument("--gat-weights", default=None, help="Optional path to archived GAT weights .npz (e.g. gat_weights_dim32_seed42.npz)")
    parser.add_argument("--gat-seed", type=int, default=42, help="Seed for untrained LocalGAT weights when --gat-weights is omitted (default: 42)")
    parser.add_argument("--ann-min-cells", type=int, default=10000, help="Cell threshold for PyNNDescent global k-NN (default: 10000)")
    parser.add_argument("--n-jobs", type=int, default=5, help="Concurrent single-threaded view workers (default: 5)")
    parser.add_argument("--solver", default="exact_canonical_heap", help="Uncapped quotient consensus solver")
    parser.add_argument(
        "--max-subsample",
        default="4000",
        help="Uniform AutoK screening subsample ('auto' or integer >= 10, default: 4000)",
    )
    parser.add_argument("--max-k", type=int, default=19, help="AutoK maximum K search ceiling (default: 19)")
    parser.add_argument(
        "--autok-seeds",
        default="41",
        help="Comma-separated AutoK seeds (default '41')",
    )
    parser.add_argument("--n-seeds", type=int, default=100, help="Per-view k-means++ initialisations (default: 100)")
    parser.add_argument("--already-log-normalized", action="store_true", help="Skip normalize_total + log1p")
    order_grp = parser.add_mutually_exclusive_group()
    order_grp.add_argument("--pure-anchored", action="store_true", help="Order cells uniformly by single-copy SHA-256(float32(Z_Pure)) (default)")
    order_grp.add_argument("--fiveview-hash-order", action="store_true", help="Use frozen v0.4.0 5-view hash ordering")
    order_grp.add_argument("--v040-legacy", action="store_true", help="Replay frozen v0.4.0 exact k-NN, 5-view hash order, and 1,000-cell AutoK")
    args = parser.parse_args(argv)

    if args.v040_legacy:
        pure_mode: bool | str = False
        max_sub_val: int | str = 1000
        use_ann = False
    else:
        max_sub_val = "auto" if str(args.max_subsample).strip().lower() == "auto" else int(args.max_subsample)
        pure_mode = False if args.fiveview_hash_order else True
        use_ann = True
    autok_seeds = [int(tok.strip()) for tok in str(args.autok_seeds).split(",") if tok.strip()]
    res = run_scmetabasin_end_to_end(
        args.input,
        args.output_dir,
        layer=args.layer,
        obsm=args.obsm,
        adjudicate_boundaries=not bool(args.no_adjudication),
        adjudication_null_draws=int(args.adjudication_null_draws),
        n_clusters=args.n_clusters,
        view_mode=args.view_mode,
        gat_weights=args.gat_weights,
        gat_seed=args.gat_seed,
        ann_min_cells=args.ann_min_cells,
        use_ann_global=use_ann,
        n_jobs=args.n_jobs,
        solver=args.solver,
        pure_anchored=pure_mode,
        max_subsample=max_sub_val,
        max_k=args.max_k,
        autok_seeds=autok_seeds,
        seeds=range(int(args.n_seeds)),
        already_log_normalized=args.already_log_normalized,
        overwrite=bool(args.overwrite),
        v040_legacy=bool(args.v040_legacy),
    )
    print(json.dumps(res["summary"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
