from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
from scmetabasin import clusterer


@pytest.mark.parametrize('method', ['complete', 'single', 'weighted', 'ward'])
def test_memmap_matches_public_linkage_and_falls_back(method):
    rng = np.random.default_rng(74)
    parts = rng.integers(0, 4, size=(3, 8192), dtype=np.int32)
    actual = clusterer.consensus_partition(parts, 4, method=method)
    with patch.object(clusterer, '_hierarchy', SimpleNamespace()):
        fallback = clusterer.consensus_partition(parts, 4, method=method)
    assert np.array_equal(actual, fallback)


def test_compressed_average_matches_expanded_linkage_without_positive_ties():
    from scipy.cluster.hierarchy import cut_tree, linkage
    from scipy.spatial.distance import pdist
    from sklearn.metrics import adjusted_rand_score

    tags = np.array([[0, 0, 0], [0, 0, 1], [1, 1, 1]])
    parts = np.repeat(tags, [6, 2, 9], axis=0).T
    expected = cut_tree(linkage(pdist(parts.T, metric='hamming'), method='average'),
                        n_clusters=[2]).ravel()
    actual = clusterer.consensus_partition(parts, 2)
    assert actual.dtype == np.int32
    assert adjusted_rand_score(actual, expected) == 1.0
    assert np.array_equal(actual, expected)


def test_compressed_average_uses_cell_counts_after_first_merge():
    tags = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 1],
                     [1, 1, 0, 0, 0], [0, 0, 1, 1, 1]])
    for counts, expected in [([8, 2, 2, 2], [0, 0, 0, 1]),
                             ([2, 8, 2, 2], [0, 0, 1, 0])]:
        parts = np.repeat(tags, counts, axis=0).T
        assert np.array_equal(clusterer.consensus_partition(parts, 2), np.repeat(expected, counts))


def test_compressed_average_is_invariant_to_cell_order():
    from sklearn.metrics import adjusted_rand_score

    rng = np.random.default_rng(14)
    parts = rng.integers(0, 5, size=(5, 500))
    expected = clusterer.consensus_partition(parts, 5)
    for _ in range(5):
        order = rng.permutation(parts.shape[1])
        actual = clusterer.consensus_partition(parts[:, order], 5)[np.argsort(order)]
        assert adjusted_rand_score(actual, expected) == 1.0
        assert actual.tobytes() == expected.tobytes()


def test_compressed_average_100k_without_temporary_disk():
    from time import perf_counter

    rng = np.random.default_rng(154)
    tags = rng.integers(0, 10, size=(256, 5), dtype=np.int32)
    parts = tags[rng.integers(len(tags), size=100_000)].T
    with patch.object(clusterer.tempfile, 'TemporaryDirectory', side_effect=AssertionError), \
         patch.object(clusterer.np, 'memmap', side_effect=AssertionError):
        start = perf_counter()
        labels = clusterer.consensus_partition(parts, 10)
        assert perf_counter() - start < 1.0
    assert labels.shape == (100_000,)
    assert labels.dtype == np.int32
    assert np.unique(labels).size == 10


def test_consensus_preserves_validation_and_checks_compressed_group_count():
    with pytest.raises(RuntimeError, match='A source partition'):
        clusterer.consensus_partition([[0, 0], [0, 1]], 2)

    # Valid source partitions necessarily yield at least K joint groups.
    original = np.unique
    with patch.object(clusterer.np, 'unique', side_effect=lambda a, **kw:
                      original(a[:1], **kw) if kw.get('axis') == 0 else original(a, **kw)):
        with pytest.raises(RuntimeError, match='Cannot produce'):
            clusterer.consensus_partition([[0, 1], [0, 1]], 2)


def test_average_above_group_limit_uses_cell_level_scipy():
    tags = ((np.arange(4097)[:, None] >> np.arange(13)) & 1).T
    with patch.object(clusterer, 'linkage', wraps=clusterer.linkage) as scipy_linkage:
        labels = clusterer.consensus_partition(tags, 2)
    scipy_linkage.assert_called_once()
    assert np.unique(labels).size == 2
