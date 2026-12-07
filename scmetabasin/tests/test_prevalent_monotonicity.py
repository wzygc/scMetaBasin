import numpy as np
import pytest

from scmetabasin import clusterer, scMetaBasin


@pytest.mark.parametrize("case", ["core", "v1", "boundary", "s1b", "low", "collapsed", "empty", "empty_s1b"])
def test_prevalent_monotonicity(monkeypatch, case):
    truth = np.repeat([0, 1], 50)
    trap = np.tile([0, 1], 50)
    collapsed = np.zeros(100, dtype=int)
    collapsed[0] = 1
    specs = []
    if case in ("core", "v1", "boundary", "collapsed"):
        support = 2 if case == "v1" else 5
        mass = {"core": 95, "v1": 80, "boundary": 20, "collapsed": 94}[case]
        for view in range(support):
            labels = (collapsed if case == "collapsed" else truth).copy()
            if case != "collapsed":
                labels[view] ^= 1
            specs.append((view, mass, labels, 0))
    if case not in ("empty", "empty_s1b"):
        for view, mass in enumerate((1, 1, 3) if case == "core" else (5, 5, 5)):
            specs.append((view, mass, collapsed if case == "collapsed" else trap, 1))

    runs, assignments = [], []
    n_views = max(3, 1 + max((row[0] for row in specs), default=0))
    for view in range(n_views):
        parts, membership = [], []
        entries = [(mass, labels, group) for v, mass, labels, group in specs if v == view]
        remaining = 100 - sum(mass for mass, _, _ in entries)
        entries.append((remaining, truth if case in ("s1b", "empty_s1b") else collapsed, view + 2))
        for mass, labels, group in entries:
            parts.extend([labels] * mass)
            membership.extend([len(set(membership))] * mass)
        runs.append(np.stack(parts))
        assignments.append(np.array(membership))

    components = {}
    node = 0
    for view in range(n_views):
        for group in [g for v, _, _, g in specs if v == view] + [view + 2]:
            components.setdefault(group, []).append(node)
            node += 1
    assigned = iter(assignments)
    monkeypatch.setattr(clusterer, "discover_basins", lambda *a, **kw: dict(labels=next(assigned), k=1, silhouette=0))
    monkeypatch.setattr(clusterer, "make_meta_components", lambda *a, **kw: [components[g] for g in sorted(components)])
    landscapes = iter(runs)
    model = scMetaBasin(n_clusters=2, seeds=range(100), prevalence_weight=0)
    monkeypatch.setattr(model, "_solution_landscape", lambda x: next(landscapes))
    views = {f"v{v}": (np.arange(100) + v)[:, None] for v in range(n_views)}
    if case == "empty":
        with pytest.raises(RuntimeError, match="No selectable meta-basin"):
            model._fit_known_k(views)
        return
    model._fit_known_k(views)
    if case in ("s1b", "empty_s1b"):
        assert model.s1b_fallback_ and model.selected_meta_id_ == -1
        assert model.selection_mode_ == "S1b_dom_consensus"
        return
    assert model.selected_meta_id_ == 0
    assert model.selection_mode_ == ("V1_fallback" if case == "v1" else "V2")
    assert model.collapse_guard_fallback_ == (case == "collapsed")
    if case in ("core", "v1", "boundary"):
        table = model.meta_table_.set_index("meta_id")
        assert table.loc[1, "frozen_score"] > table.loc[0, "frozen_score"]
        assert 1 in model.meta_labels_
        np.testing.assert_array_equal(model.meta_labels_[1], trap)
        if case == "boundary":
            assert table.loc[0, "mean_basin_fraction"] == .20
