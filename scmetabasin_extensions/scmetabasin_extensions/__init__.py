"""Companion scaling, determinism, and uncapped-solver extensions for scMetaBasin v0.4.0.

These standalone modules accompany the frozen reference wheel (scMetaBasin v0.4.0)
without modifying it, providing:
  - Standard scRNA-seq preprocessing (normalize_total, log1p, 2,000 HVG, PCA32)
  - 2,000-D cosine PyNNDescent five-view construction and deterministic Det5 view bank
  - Uniform Pure-anchored canonical cell ordering (eliminating five-view hash avalanches)
  - Uniform 4,000-cell PCA-anchored AutoK and five-draw variance-reduced AutoK (stab5)
  - Uncapped (G > 4,096) quotient-atom weighted UPGMA solvers (canonical row-cached/lazy-heap,
    arbitrary-precision rational, and full O(G^2) nearest-neighbour chain)
  - View-deduplicated dominant-basin fallback with consensus effective-K guard
  - Qualifying-alternative, local K+1 refinement, post-selection NB split-null boundary
    adjudication, and lean h5py .h5ad streaming CLI
"""
from __future__ import annotations

import importlib
import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

__version__ = "0.4.0.post8"

_LAZY_EXPORTS = {
    "preprocess_scrna": (".preprocess", "preprocess_scrna"),
    "build_fiveview_ann": (".fiveview_ann", "build_fiveview_ann"),
    "build_det5_views": (".fiveview_ann", "build_det5_views"),
    "canonical_bank_pure_anchored": (".pure_order", "canonical_bank_pure_anchored"),
    "pure_anchored_context": (".pure_order", "pure_anchored_context"),
    "resolve_max_subsample": (".autok_stab5", "resolve_max_subsample"),
    "estimate_k_stab5": (".autok_stab5", "estimate_k_stab5"),
    "autok_options_context": (".autok_stab5", "autok_options_context"),
    "exact_canonical_heap_upgma": (".solvers_uncapped", "exact_canonical_heap_upgma"),
    "exact_canonical_row_cached_upgma": (".solvers_uncapped", "exact_canonical_row_cached_upgma"),
    "exact_rational_canonical_upgma": (".solvers_uncapped", "exact_rational_canonical_upgma"),
    "nn_chain_upgma_full": (".solvers_uncapped", "nn_chain_upgma_full"),
    "uncapped_consensus_context": (".solvers_uncapped", "uncapped_consensus_context"),
    "select_dominant_fallback_dedup": (".solvers_uncapped", "select_dominant_fallback_dedup"),
    "parallel_fit_context": (".parallel_fit", "parallel_fit_context"),
    "recommended_extensions_context": (".parallel_fit", "recommended_extensions_context"),
    "primary_split_and_kplus1": (".export_qualifying", "primary_split_and_kplus1"),
    "parametric_nb_split_null_test": (".export_qualifying", "parametric_nb_split_null_test"),
    "adjudicate_boundary_split": (".export_qualifying", "adjudicate_boundary_split"),
    "export_qualifying_alternatives_and_atoms": (".export_qualifying", "export_qualifying_alternatives_and_atoms"),
    "run_scmetabasin_end_to_end": (".cli_ext", "run_scmetabasin_end_to_end"),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod_name, attr = _LAZY_EXPORTS[name]
        module = importlib.import_module(mod_name, __name__)
        val = getattr(module, attr)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
