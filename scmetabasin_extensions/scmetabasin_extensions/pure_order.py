"""Pure-anchored canonical cell ordering eliminating five-view SHA-256 hash avalanches."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from typing import Dict, Tuple
import numpy as np


def canonical_bank_pure_anchored(
    representations: Dict[str, np.ndarray],
    cell_ids=None,
    *,
    anchor_key: str = "pure_latent",
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Order all views strictly by SHA-256(float32(Z_Pure)) with (pure_bytes, cell_id) tie-breaking.

    Preserves exact row-order invariance while preventing perturbations in graph views
    (e.g., Det5, 4-view No-GAT, or PyNNDescent) from altering the AutoK subsample permutation.
    """
    from scmetabasin.io import validate_cell_ids, validate_representations

    n = validate_representations(representations)
    ids = validate_cell_ids(cell_ids, n)
    if anchor_key not in representations:
        raise KeyError(f"Anchor key {anchor_key!r} not found in representations.")
    bank = {name: np.ascontiguousarray(representations[name]) for name in sorted(representations)}
    anchor = np.ascontiguousarray(bank[anchor_key], dtype=np.float32)

    def anchor_bytes(i: int) -> bytes:
        return anchor[i].tobytes()

    digests = [hashlib.sha256(anchor_bytes(i)).digest() for i in range(n)]
    order = sorted(range(n), key=digests.__getitem__)
    start = 0
    while start < n:
        end = start + 1
        while end < n and digests[order[end]] == digests[order[start]]:
            end += 1
        if end > start + 1:
            members = order[start:end]
            if ids is None:
                vals = [anchor_bytes(i) for i in members]
                if len(set(vals)) < len(vals):
                    raise ValueError("Identical anchor rows require unique cell_ids.")
            order[start:end] = sorted(
                members, key=lambda i: (anchor_bytes(i), ids[i] if ids is not None else "")
            )
        start = end
    return {name: x[order] for name, x in bank.items()}, np.argsort(order)


STANDARD_V040_VIEW_KEYS = frozenset(
    {
        "gat_batch_current_k1_b1_ext",
        "pf_batch_symmetric_k1_b1_ext",
        "pf_global_mutual_k1_b1_ext",
        "pf_global_union_k1_b1_ext",
        "pure_latent",
    }
)


@contextmanager
def pure_anchored_context(anchor_key: str = "pure_latent", *, mode: bool | str = True):
    """Temporarily activate uniform Pure-anchored canonical ordering across frozen scMetaBasin v0.4.0.

    Parameters
    ----------
    anchor_key : str, default 'pure_latent'
        Representation key used to compute single-copy SHA-256(float32(Z_Pure)).
    mode : bool or 'auto', default True
        - ``True``: strictly order by ``SHA-256(float32(Z_Pure))`` (raises ``KeyError`` if
          ``anchor_key`` is absent).
        - ``'auto'``: uniformly order by ``SHA-256(float32(Z_Pure))`` across all cell counts ``N``
          whenever ``anchor_key`` is present (falling back to ``scmetabasin.io.canonical_bank``
          only if ``anchor_key`` is absent), with zero ``N < 50,000`` regime split so ``PyNNDescent``
          and alternative view banks remain 100% hash-uncoupled at every scale.
        - ``False``: keep frozen ``scMetaBasin v0.4.0`` five-view ordering unchanged.
    """
    if isinstance(mode, str):
        if mode.strip().lower() != "auto":
            raise ValueError("pure_anchored mode string must be 'auto'.")
        eff_mode: bool | str = "auto"
    else:
        eff_mode = bool(mode)

    import scmetabasin.automatic as _auto
    import scmetabasin.clusterer as _cl
    import scmetabasin.io as _sio

    orig_io = _sio.canonical_bank
    orig_auto = _auto.canonical_bank
    orig_cl = getattr(_cl, "canonical_bank", None)

    if eff_mode is False:
        yield
        return

    def _wrapped(reps, cell_ids=None):
        if eff_mode == "auto" and anchor_key not in reps:
            return orig_io(reps, cell_ids=cell_ids)
        return canonical_bank_pure_anchored(reps, cell_ids=cell_ids, anchor_key=anchor_key)

    _sio.canonical_bank = _wrapped
    _auto.canonical_bank = _wrapped
    if orig_cl is not None:
        _cl.canonical_bank = _wrapped
    try:
        yield
    finally:
        _sio.canonical_bank = orig_io
        _auto.canonical_bank = orig_auto
        if orig_cl is not None:
            _cl.canonical_bank = orig_cl
