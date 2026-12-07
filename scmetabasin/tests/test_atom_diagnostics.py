from itertools import combinations

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from scmetabasin import atomic_f1_ceiling, scMetaBasin


def test_atomic_ceiling_matches_all_nonempty_unions():
    atoms = np.repeat(np.arange(8) * 3, [2, 3, 5, 7, 9, 11, 13, 15])
    final = atoms // 7
    reference = np.random.default_rng(157).choice(['beta', 'alpha', 'gamma'], size=len(atoms))
    scores = atomic_f1_ceiling(atoms, final, reference)
    assert scores.reference_type.tolist() == ['alpha', 'beta', 'gamma']
    subsets = [np.isin(atoms, ids) for k in range(1, 9) for ids in combinations(np.unique(atoms), k)]
    for row in scores.itertuples(index=False):
        target = reference == row.reference_type
        def f1(prediction):
            return 2 * np.count_nonzero(prediction & target) / (prediction.sum() + target.sum())

        ceiling = max(map(f1, subsets))
        best = max(f1(final == label) for label in np.unique(final))
        assert row.n_cells == target.sum()
        np.testing.assert_allclose(
            [row.atomic_f1_ceiling, row.output_best_f1, row.upstream_loss, row.merge_loss],
            [ceiling, best, 1 - ceiling, ceiling - best], rtol=0, atol=1e-13,
        )


@pytest.mark.parametrize('atoms, final, reference', [
    ([], [], []), ([1], [1, 2], [1]), ([[1]], [1], [1]), ([1], [1], [[1]]),
])
def test_atomic_ceiling_rejects_invalid_vectors(atoms, final, reference):
    with pytest.raises(ValueError):
        atomic_f1_ceiling(atoms, final, reference)


@pytest.fixture
def sample():
    rng = np.random.default_rng(12)
    reference = np.repeat(np.arange(3), 45)
    centers = np.eye(3) * 20
    bank = {f'view{i}': centers[reference] + rng.normal(0, 0.15, (len(reference), 3)) for i in range(3)}
    # A few cells move in one view so the consensus merges multiple atoms.
    bank['view2'][:2] += centers[1] - centers[0]
    ids = np.array([f'cell{i:04}' for i in range(len(reference))])
    return bank, ids, reference


@pytest.mark.parametrize('views, linkage, expected_mode', [
    (3, 'average', 'V2'), (2, 'average', 'V1_fallback'), (3, 'complete', 'V2'),
])
def test_atoms_refine_fitted_clusters(sample, views, linkage, expected_mode):
    bank, ids, reference = sample
    model = scMetaBasin(n_clusters=3, seeds=range(5), meta_linkage=linkage)
    labels = model.fit_predict(dict(list(bank.items())[:views]), cell_ids=ids)
    assert model.selection_mode_ == expected_mode
    assert model.atom_labels_.dtype == np.int32
    assert model.atom_sizes_.dtype == np.int64
    assert type(model.n_atoms_) is int
    assert model.atom_sizes_.sum() == len(ids)
    assert len(model.atom_sizes_) == model.n_atoms_
    np.testing.assert_array_equal(np.bincount(model.atom_labels_), model.atom_sizes_)
    assert len(np.unique(np.column_stack((model.atom_labels_, labels)), axis=0)) == model.n_atoms_
    scores = atomic_f1_ceiling(model.atom_labels_, labels, reference)
    assert (scores.output_best_f1 <= scores.atomic_f1_ceiling + 1e-12).all()
    if views == 3:
        assert model.n_atoms_ > model.realized_K_


def test_atom_order_and_weyl_radius_on_refit(sample):
    bank, ids, _ = sample
    model = scMetaBasin(seeds=range(5))
    model.fit_predict(bank, cell_ids=ids)
    base, count = model.atom_labels_.copy(), model.n_atoms_
    order = np.random.default_rng(157).permutation(len(ids))
    model.fit_predict({name: view[order] for name, view in bank.items()}, cell_ids=ids[order])
    assert model.n_atoms_ == count
    assert adjusted_rand_score(base[order], model.atom_labels_) == 1.0
    info = model.auto_k_info_
    assert info['second_eigengap'] == model.auto_k_ranking_['eigengap'].iat[1]
    assert info['eigengap_margin'] == info['max_eigengap'] - info['second_eigengap']
    assert info['weyl_stability_radius'] == info['eigengap_margin'] / 4.0 >= 0.0
    with pytest.raises(ValueError):
        model.fit_predict({})
    assert all(not hasattr(model, name) for name in ('atom_labels_', 'atom_sizes_', 'n_atoms_'))
