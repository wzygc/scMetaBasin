from __future__ import annotations
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import hashlib
RESERVED_KEYS = {'cell_ids', '__scmetabasin_format__'}

def validate_representations(representations: Dict[str, np.ndarray]) -> int:
    """
    Validate representation bank.

    Returns
    -------
    n_cells : int
    """
    if not isinstance(representations, dict):
        raise TypeError('representations must be a dict: {name: ndarray}')
    if len(representations) < 2:
        raise ValueError('scMetaBasin requires at least two representations.')
    n_cells = None
    for name, X in representations.items():
        if not isinstance(name, str):
            raise TypeError('representation names must be strings')
        if not name.strip():
            raise ValueError('representation name cannot be empty')
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError(f'{name}: expected 2-D array, got shape {X.shape}')
        if X.shape[0] < 2:
            raise ValueError(f'{name}: too few cells')
        if X.shape[1] < 1:
            raise ValueError(f'{name}: zero feature dimension')
        if X.dtype.kind not in 'iuf':
            raise TypeError(f'{name}: representation must be numeric, got {X.dtype}')
        if not np.isfinite(X).all():
            raise ValueError(f'{name}: contains NaN or Inf')
        if n_cells is None:
            n_cells = int(X.shape[0])
        elif X.shape[0] != n_cells:
            raise ValueError(f'{name}: n_cells={X.shape[0]} != expected {n_cells}')
    return int(n_cells)

def validate_cell_ids(value, n_cells):
    if value is None:
        return None
    ids = np.asarray(value)
    if ids.ndim != 1 or len(ids) != n_cells:
        raise ValueError('cell_ids must be 1-D and match representation rows')
    if ids.dtype.kind not in 'USiu':
        raise TypeError('cell_ids must contain strings or integers')
    ids = ids.astype(str)
    if np.any(np.char.strip(ids) == ''):
        raise ValueError('cell_ids must not be empty or whitespace')
    if len(np.unique(ids)) != n_cells:
        raise ValueError('cell_ids must be unique')
    return ids


def canonical_bank(representations, cell_ids=None):
    n = validate_representations(representations)
    ids = validate_cell_ids(cell_ids, n)
    bank = {name: np.ascontiguousarray(representations[name]) for name in sorted(representations)}
    # The sequence of fixed-length view rows is stable for a given bank schema.
    def feature_bytes(i):
        return b''.join(x[i].tobytes() for x in bank.values())

    digests = [hashlib.sha256(feature_bytes(i)).digest() for i in range(n)]
    order = sorted(range(n), key=digests.__getitem__)
    start=0
    while start<n:
        end=start+1
        while end<n and digests[order[end]]==digests[order[start]]:
            end+=1
        if end>start+1:
            members=order[start:end]
            if ids is None:
                values=[feature_bytes(i) for i in members]
                if len(set(values))<len(values):
                    raise ValueError('Identical joint feature rows require unique cell_ids')
            order[start:end]=sorted(members, key=lambda i:(feature_bytes(i), ids[i] if ids is not None else ''))
        start=end
    return {name:x[order] for name,x in bank.items()},np.argsort(order)


def load_representations_npz(path) -> Tuple[Dict[str, np.ndarray], Optional[np.ndarray]]:
    """
    Standard scMetaBasin NPZ input.

    Required:
        >=2 2-D representation arrays.

    Optional reserved key:
        cell_ids : shape [n_cells]

    Example keys:
        pure_latent
        gat_batch_current_k1_b1_ext
        pf_batch_symmetric_k1_b1_ext
        pf_global_union_k1_b1_ext
        pf_global_mutual_k1_b1_ext
        cell_ids
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() != '.npz':
        raise ValueError('Input must be a .npz file')
    representations = {}
    cell_ids = None
    with np.load(path, allow_pickle=False) as z:
        keys = list(z.files)
        if 'cell_ids' in keys:
            cell_ids = np.asarray(z['cell_ids'])
        for key in keys:
            if key in RESERVED_KEYS:
                continue
            X = np.asarray(z[key])
            representations[str(key)] = X
    n_cells = validate_representations(representations)
    return (representations, validate_cell_ids(cell_ids, n_cells))

def save_representations_npz(path, representations, cell_ids=None):
    """
    Save a standard scMetaBasin input NPZ.
    """
    path = Path(path)
    n_cells = validate_representations(representations)
    payload = {str(k): np.asarray(v) for k, v in representations.items()}
    if cell_ids is not None:
        payload['cell_ids'] = validate_cell_ids(cell_ids, n_cells)
    payload['__scmetabasin_format__'] = np.asarray(['scMetaBasin_npz_v1'])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


def load_representations(path):
    """Load a representation NPZ or a directory of representation NPY files."""
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        return load_representations_npz(path)
    bank = {p.stem: np.load(p, allow_pickle=False)
            for p in sorted(path.glob('*.npy')) if p.name != 'cell_ids.npy'}
    n_cells = validate_representations(bank)
    cell_ids = None
    if (path / 'cell_ids.npy').exists():
        cell_ids = np.load(path / 'cell_ids.npy', allow_pickle=False)
    return bank, validate_cell_ids(cell_ids, n_cells)
