import numpy as np
import pytest
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score
from scmetabasin import scMetaBasin
from scmetabasin.clusterer import consensus_partition
from scmetabasin.fiveview import _feature_order

def test_exact_cut_tree_tie():
    parts = np.array([[1,0,0,1],[1,1,0,0],[1,0,1,0]])
    co = np.mean(parts[:,:,None] == parts[:,None,:], axis=0)
    old = fcluster(linkage(squareform(1-co, checks=False)), 2, criterion='maxclust')
    assert len(np.unique(old)) == 1
    assert len(np.unique(consensus_partition(parts, 2))) == 2

def test_duplicate_and_renamed_views():
    rng = np.random.default_rng(74)
    x = np.r_[rng.normal(-3,.3,(30,4)), rng.normal(3,.3,(30,4))]
    y = x + rng.normal(0,.1,x.shape)
    ids = np.array([f'c{i:03}' for i in range(len(x))])
    results = []
    for bank in [dict(a=x,b=y), dict(a=x,b=y,copy=x.copy()), dict(z=x,q=y)]:
        model = scMetaBasin(n_clusters=2,seeds=range(10))
        results.append(model.fit_predict(bank,cell_ids=ids))
        assert len(set(model.input_aliases_.values())) == 2
    assert all(adjusted_rand_score(results[0], p) == 1 for p in results)


def test_large_k_sparse_contingency_matches_sklearn():
    from scmetabasin.clusterer import pairwise_partition_ari
    rng = np.random.default_rng(74)
    parts = np.stack([np.arange(6000), rng.permutation(6000), np.arange(6000)//2])
    expected = np.array([[adjusted_rand_score(a,b) for b in parts] for a in parts], dtype=np.float32)
    np.testing.assert_array_equal(pairwise_partition_ari(parts), expected)
