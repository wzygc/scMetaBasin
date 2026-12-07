"""Export alternatives and disagreement atoms using the installed scMetaBasin API."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics.cluster import contingency_matrix
from threadpoolctl import threadpool_limits

import scmetabasin as smb


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def export(input_path, out, k=None):
    """Fit aligned views and write the seven audit files."""
    out.mkdir(parents=True, exist_ok=True)
    views, ids = smb.load_representations(input_path)
    if ids is None:
        raise ValueError('Input must include ordered cell_ids')
    model = smb.scMetaBasin(n_clusters=k)
    with threadpool_limits(limits=1):
        labels = model.fit_predict(views, cell_ids=ids)

    table = model.meta_table_.copy()
    if model.s1b_fallback_:
        eligible = [-1]
    else:
        pool = table[(table.candidate_count >= 2) & np.isfinite(table.crossrep_mean_ARI)]
        for condition in (
            table.effective_k >= 1.5,
            table.mean_basin_fraction >= 0.20,
            table.candidate_count >= 3,
        ):
            filtered = pool.loc[condition]
            if len(filtered):
                pool = filtered
        ranked = pool.sort_values(
            ['frozen_score', 'crossrep_mean_ARI', 'candidate_count', 'stable_signature', 'meta_id'],
            ascending=[False, False, False, True, True],
        )
        eligible = ranked.meta_id.astype(int).tolist()
    assert eligible[0] == model.selected_meta_id_
    table['eligible'] = table.meta_id.isin(eligible)
    table.to_csv(out / 'meta_table.csv', index=False)

    meta_ids = np.array(sorted(model.meta_labels_))
    matrix = np.stack([model.meta_labels_[meta_id] for meta_id in meta_ids])
    np.savez_compressed(
        out / 'all_meta_labels.npz', meta_ids=meta_ids, labels=matrix,
        eligible=np.isin(meta_ids, eligible), cell_ids=ids,
    )

    atoms = model.atom_labels_
    mask = np.zeros(len(ids), dtype=bool)
    top_alternative = eligible[1] if len(eligible) > 1 else None
    if top_alternative is not None:
        _, left = np.unique(labels, return_inverse=True)
        _, right = np.unique(model.meta_labels_[top_alternative], return_inverse=True)
        i, j = linear_sum_assignment(contingency_matrix(left, right), maximize=True)
        aligned = np.full(int(right.max()) + 1, -1)
        aligned[j] = i
        mask = left != aligned[right]
    pd.DataFrame({'cell_id': ids}).to_csv(out / 'cell_ids.csv', index=False)
    pd.DataFrame({'cell_id': ids, 'label': labels}).to_csv(out / 'default_labels.csv', index=False)
    pd.DataFrame({'cell_id': ids, 'atom_id': atoms}).to_csv(out / 'atom_labels.csv', index=False)
    pd.DataFrame({
        'atom_id': np.unique(atoms),
        'n_cells': np.bincount(atoms),
        'n_disagree': np.bincount(atoms[mask], minlength=model.n_atoms_),
    }).to_csv(out / 'disagreement_atoms_vs_top_alt.csv', index=False)
    np.testing.assert_array_equal(np.bincount(atoms), model.atom_sizes_)
    assert len(np.unique(np.column_stack((atoms, labels)), axis=0)) == model.n_atoms_

    first = {}
    normalized = np.array([first.setdefault(int(x), len(first)) for x in labels[np.argsort(ids)]],
                          dtype=np.int64)
    files = ['cell_ids.csv', 'default_labels.csv', 'meta_table.csv', 'all_meta_labels.npz',
             'atom_labels.csv', 'disagreement_atoms_vs_top_alt.csv']
    fingerprints = dict(
        version=smb.__version__, input_sha256=sha(input_path),
        default_fp16=hashlib.md5(normalized.tobytes()).hexdigest()[:16],
        estimated_K=model.estimated_K_, realized_K=model.realized_K_, n_atoms=model.n_atoms_,
        selected_meta_id=eligible[0], eligible_ids=eligible, top_alternative=top_alternative,
        partition_sha256=hashlib.sha256(labels.tobytes()).hexdigest(),
        files={name: sha(out / name) for name in files},
    )
    (out / 'expected_fingerprints.json').write_text(
        json.dumps(fingerprints, indent=2), encoding='utf-8',
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Five-view NPZ with cell IDs')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--k', type=int, help='Fixed cluster count (default: AutoK)')
    args = parser.parse_args()
    export(args.input, args.output, args.k)


if __name__ == '__main__':
    main()
