import numpy as np
from scmetabasin import scMetaBasin
from scmetabasin.automatic import estimate_k
from scmetabasin.clusterer import deduplicate_exact_inputs


def test_appended_duplicate_invariance(monkeypatch):
    rng = np.random.default_rng(129)
    x = np.r_[rng.normal(-3, .3, (30, 4)), rng.normal(3, .3, (30, 4))]
    bank = {'pure_latent': x, **{f'view{i}': x + rng.normal(0, .1, x.shape) for i in range(4)}}
    duplicate = {**bank, 'dup_view0': x.copy()}
    ids = np.array([f'cell{i:03}' for i in range(len(x))])
    effective, aliases, groups = deduplicate_exact_inputs(duplicate)
    assert list(effective) == list(bank)
    assert aliases['dup_view0'] == 'pure_latent'
    assert groups['pure_latent'] == ['pure_latent', 'dup_view0']
    assert len(effective) == 5

    def decision(representations):
        assert list(representations) == sorted(bank)
        return {'target_K': 2, 'info': {'representation_order': list(representations)},
                'ranking': None, 'eigenvalues': None}

    monkeypatch.setattr('scmetabasin.automatic._estimate_canonical', decision)
    a, b = estimate_k(bank, cell_ids=ids), estimate_k(duplicate, cell_ids=ids)
    assert a == b and len(b['info']['representation_order']) == 5
    for k in (2, None):
        models = [scMetaBasin(n_clusters=k, seeds=range(10)) for _ in range(2)]
        labels = [model.fit_predict(v, cell_ids=ids) for model, v in zip(models, (bank, duplicate))]
        np.testing.assert_array_equal(*labels)
        assert all(len(set(model.input_aliases_.values())) == 5 for model in models)
        if k is None:
            assert models[0].estimated_K_ == models[1].estimated_K_ == 2
            assert len(models[1].auto_k_info_['representation_order']) == 5
