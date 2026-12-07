import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from scmetabasin import cli


@pytest.mark.parametrize('auto', [False, True])
def test_cli_bundle_provenance(tmp_path, monkeypatch, auto):
    a = np.arange(12).reshape(6, 2)
    reps = {'pure_latent': a, 'other': a + 1, 'dup_view0': a.copy()}
    monkeypatch.setattr(cli, 'load_representations', lambda _: (reps, None))

    class Model:
        def __init__(self, **kwargs):
            self.input_aliases_ = {'pure_latent': 'pure_latent', 'other': 'other', 'dup_view0': 'pure_latent'}
            self.duplicate_groups_ = {'pure_latent': ['pure_latent', 'dup_view0'], 'other': ['other']}
            self.status_ = 'completed'
            self.k_mode_ = 'auto' if auto else 'manual'
            self.estimated_K_ = 2 if auto else None
            self.n_clusters = 2
            self.requested_n_clusters = None if auto else 2
            if auto:
                self.auto_k_info_ = {'status': 'estimated'}
                for name in ('ranking', 'eigenvalues'):
                    setattr(self, 'auto_k_' + name + '_', pd.DataFrame({'x': [1]}))
            self.labels_ = np.array([0, 0, 0, 1, 1, 1])
            self.basin_table_ = pd.DataFrame({'x': [1]})
            self.meta_table_ = pd.DataFrame({'x': [1]})
            self.selection_mode_ = 'test'
            self.selected_meta_id_ = 0
            self.selected_meta_ = {}
            self.meta_threshold = 0.85
            self.prevalence_weight = 0.05
            self.realized_K_ = 2

        def fit_predict(self, representations, cell_ids=None):
            return self.labels_

    monkeypatch.setattr(cli, 'scMetaBasin', Model)
    input_file = tmp_path / 'input.npz'
    input_file.write_bytes(b'input')
    out = tmp_path / 'out'
    args = ['--representations', str(input_file), '--output', str(out)]
    if not auto:
        args += ['--k', '2']
    assert cli.main(args) is None
    summary = json.loads((out / 'scmetabasin_summary.json').read_text(encoding='utf-8'))
    assert summary['representation_names'] == sorted(reps)
    assert summary['effective_representation_names'] == ['other', 'pure_latent']
    assert summary['input_aliases']['dup_view0'] == 'pure_latent'
    assert summary['duplicate_groups']['pure_latent'] == ['pure_latent', 'dup_view0']
    hashes = pd.read_csv(out / 'file_hashes.csv')
    assert set(hashes['file']) == {p.name for p in out.iterdir()} - {'file_hashes.csv'}
    for row in hashes.itertuples():
        data = (out / row.file).read_bytes()
        assert row.sha256 == hashlib.sha256(data).hexdigest()
        assert row.size_bytes == len(data)
    diagnostics = {'automatic_K.json', 'automatic_K_ranking.csv', 'automatic_K_eigenvalues.csv'}
    assert {p.name for p in out.glob('automatic_K*')} == (diagnostics if auto else set())
    assert len(hashes) == (9 if auto else 6)
