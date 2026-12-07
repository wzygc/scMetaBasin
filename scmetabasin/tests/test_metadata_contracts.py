import numpy as np
import scmetabasin.clusterer as c
from scmetabasin import scMetaBasin


def bank():
    x = np.vstack([np.zeros((10, 2)), np.ones((10, 2))])
    return {'pure_latent': x, 'other': x * 2 + 1, 'dup_view0': x.copy()}


def check(model):
    assert model.input_aliases_['dup_view0'] == 'pure_latent'
    assert model.duplicate_groups_['pure_latent'] == ['pure_latent', 'dup_view0']


def test_public_fixed_and_direct_repeated():
    model = scMetaBasin(n_clusters=2, seeds=range(6), min_basin_size=1)
    model.fit_predict(bank(), cell_ids=[f"cell_{i}" for i in range(20)])
    check(model)
    model._fit_known_k(bank())
    check(model)
    model._fit_known_k({'a': bank()['pure_latent'], 'b': bank()['other']})
    assert 'dup_view0' not in model.input_aliases_


def test_public_auto_provenance(monkeypatch):
    import pandas as pd
    decision = dict(target_K=2, info={}, ranking=pd.DataFrame(), eigenvalues=pd.DataFrame())
    monkeypatch.setattr('scmetabasin.automatic._estimate_canonical', lambda *args, **kwargs: decision)
    model = scMetaBasin(seeds=range(6), min_basin_size=1)
    model.fit_predict(bank(), cell_ids=[f"cell_{i}" for i in range(20)])
    check(model)


def test_s1b_mean_excludes_collapsed_node(monkeypatch):
    normal = np.array([0] * 5 + [1] * 5, dtype=np.int32)
    reverse = np.array([0, 1] * 5, dtype=np.int32)
    collapsed = np.zeros(10, dtype=np.int32)
    class Synthetic(scMetaBasin):
        def _solution_landscape(self, X):
            return np.stack([normal, normal, reverse, reverse]) if X[0, 0] == 0 else np.stack([collapsed] * 4)
    calls = iter([True, False])
    def discover(M, **kwargs):
        first = next(calls)
        return {'labels': np.array([0, 0, 1, 1]) if first else np.zeros(4, dtype=int), 'k': 2 if first else 1, 'silhouette': 0.0}
    monkeypatch.setattr(c, 'discover_basins', discover)
    monkeypatch.setattr(c, 'make_meta_components', lambda nodes, M, threshold: [[i] for i in range(len(nodes))])
    model = Synthetic(n_clusters=2, seeds=range(4))
    model._fit_known_k({'a': np.zeros((10, 2)), 'b': np.ones((10, 2))})
    assert model.selection_mode_ == 'S1b_dom_consensus'
    assert model.selected_meta_['candidate_count'] == 2
    assert model.selected_meta_['mean_basin_fraction'] == 0.5
