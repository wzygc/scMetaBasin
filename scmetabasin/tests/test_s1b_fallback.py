import hashlib
import numpy as np
from sklearn.metrics import adjusted_rand_score as ari
from scmetabasin import scMetaBasin


def _fp16(arr):
    return hashlib.sha256(np.asarray(arr, dtype=np.int64).tobytes()).hexdigest()[:16]


def test_duplicate_before_fit_predict_exact_invariance():
    rng = np.random.default_rng(7)
    X = np.vstack([
        rng.normal([0, 0, 0, 0], 0.35, (40, 4)),
        rng.normal([4, 0, 0, 0], 0.35, (40, 4)),
        rng.normal([0, 4, 0, 0], 0.35, (40, 4)),
    ])
    reps = {
        "v1": X,
        "v2": X + rng.normal(0, 0.05, X.shape),
        "v3": X + rng.normal(0, 0.05, X.shape),
    }
    reps_dup = dict(reps)
    reps_dup["v1_dup"] = X.copy()
    p1 = scMetaBasin(n_clusters=3, seeds=range(15)).fit_predict(reps)
    p2 = scMetaBasin(n_clusters=3, seeds=range(15)).fit_predict(reps_dup)
    assert _fp16(p1) == _fp16(p2)
    assert ari(p1, p2) == 1.0


def test_s1b_triggers_when_only_tiny_multiview_trap_exists():
    # Construct synthetic views where 50% of seeds agree on a 3-cluster solution per view,
    # or test _fit_known_k directly with a mocked tiny-trap + dominant singletons.
    from scmetabasin.clusterer import BasinNode
    rng = np.random.default_rng(11)
    n = 90
    y_true = np.repeat([0, 1, 2], 30)
    # Create 3 views' base partitions: seeds 0..5 (6%) are identical 2-cluster trap across views;
    # seeds 6..99 (94%) are true 3-cluster with slight per-view perturbation (cross-view ARI < 0.85).
    trap = np.repeat([0, 1, 1], 30).astype(np.int32)
    trap[0] = 2  # keep realized K == 3 while effective_k ~ 1.98 >= 1.5
    parts = {}
    for v_idx, rep in enumerate(["v1", "v2", "v3"]):
        arr = []
        for s in range(100):
            if s < 6:
                arr.append(trap.copy())
            else:
                p = y_true.copy()
                # flip 10% distinct cells per view so cross-view ARI ~ 0.65 < 0.85
                flip_idx = np.arange(v_idx * 10, v_idx * 10 + 10)
                p[flip_idx] = (p[flip_idx] + 1) % 3
                arr.append(p.astype(np.int32))
        parts[rep] = np.stack(arr)

    class MockTrapMB(scMetaBasin):
        def _fit_known_k(self, representations):
            self._order = sorted(representations)
            self._idx = 0
            return super()._fit_known_k(representations)

        def _solution_landscape(self, X):
            rep = self._order[self._idx]
            self._idx += 1
            return parts[rep]

    X = np.column_stack([np.arange(n, dtype=float), np.zeros((n, 3))])
    reps = {"v1": X, "v2": X + 0.1, "v3": X + 0.2}
    mb = MockTrapMB(n_clusters=3, seeds=range(100))
    mb.n_clusters = 3
    mb.k_mode_ = "manual"
    pred = mb._fit_known_k(reps)
    assert mb.s1b_fallback_ is True
    assert mb.selection_mode_ == "S1b_dom_consensus"
    assert ari(y_true, pred) > 0.70
