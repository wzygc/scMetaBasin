import numpy as np
import pytest
from scmetabasin.automatic import estimate_k

def bank_for(k, n_each=50):
    rng = np.random.default_rng(110)
    labels = np.repeat(np.arange(k), n_each)
    centers = np.eye(k) * 20
    bank = {f'view{i}': centers[labels] + rng.normal(0, .15, (len(labels), k)) for i in range(3)}
    return bank, np.array([f'cell{i:04}' for i in range(len(labels))])

@pytest.mark.parametrize('k', [3, 5])
def test_cluster_count(k):
    bank, ids = bank_for(k)
    result = estimate_k(bank, cell_ids=ids)
    assert set(result) == {'target_K', 'info', 'ranking', 'eigenvalues'}
    assert result['target_K'] == k
    assert list(result['eigenvalues']) == ['index', 'eigenvalue']

def test_invariances():
    bank, ids = bank_for(5, 70)
    base = estimate_k(bank, cell_ids=ids)
    order = np.random.default_rng(42).permutation(len(ids))
    variants = [(dict(bank, view0=bank['view0'] * 100), ids),
                ({k: v[order] for k, v in bank.items()}, ids[order]),
                (dict(bank, duplicate=bank['view0'].copy()), ids)]
    for other, other_ids in variants:
        result = estimate_k(other, cell_ids=other_ids)
        assert result['target_K'] == base['target_K']
        assert result['info']['max_eigengap'] == pytest.approx(base['info']['max_eigengap'], abs=1e-12)

@pytest.mark.parametrize('n', [12, 300])
def test_small_samples(n):
    rng = np.random.default_rng(1)
    result = estimate_k({'a': rng.normal(size=(n, 4)), 'b': rng.normal(size=(n, 4))})
    assert result['target_K'] >= 2
    if n == 300:
        assert result['info']['k_nn'] == 7
