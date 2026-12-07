import importlib.util
from importlib.resources import files
import json
from pathlib import Path

import numpy as np
import pandas as pd

import scmetabasin
from scmetabasin.fiveview import VIEW_NAMES


def test_v040_release_contract(tmp_path):
    assert scmetabasin.__version__ == '0.4.0'
    metadata = json.loads(files('scmetabasin').joinpath('VERSION.json').read_text(encoding='utf-8'))
    assert metadata['version'] == scmetabasin.__version__

    example = Path(__file__).resolve().parents[1] / 'examples/export_alternatives_and_atoms.py'
    spec = importlib.util.spec_from_file_location('export_alternatives_and_atoms', example)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(42)
    ids = np.array([f'cell_{i:02}' for i in range(24)])
    groups = np.repeat([-5, 5], 12)
    views = {name: groups[:, None] + rng.normal(0, 0.1, (24, 3)) for name in VIEW_NAMES}
    input_path, out = tmp_path / 'views.npz', tmp_path / 'exports'
    np.savez(input_path, cell_ids=ids, **views)
    module.export(input_path, out, k=2)

    schema = {
        'cell_ids.csv': ['cell_id'],
        'default_labels.csv': ['cell_id', 'label'],
        'atom_labels.csv': ['cell_id', 'atom_id'],
        'disagreement_atoms_vs_top_alt.csv': ['atom_id', 'n_cells', 'n_disagree'],
    }
    for name, columns in schema.items():
        assert pd.read_csv(out / name).columns.tolist() == columns
    assert {'meta_id', 'eligible'} <= set(pd.read_csv(out / 'meta_table.csv'))
    with np.load(out / 'all_meta_labels.npz', allow_pickle=False) as archive:
        assert set(archive.files) == {'meta_ids', 'labels', 'eligible', 'cell_ids'}
        assert archive['eligible'].dtype == bool
        np.testing.assert_array_equal(archive['cell_ids'], ids)
        assert archive['labels'].shape[1] == len(ids)
    fingerprints = json.loads((out / 'expected_fingerprints.json').read_text())
    assert fingerprints['version'] == scmetabasin.__version__
    assert fingerprints['realized_K'] == 2
    assert set(fingerprints['files']) == set(schema) | {'meta_table.csv', 'all_meta_labels.npz'}
    assert {p.name for p in out.iterdir()} == set(fingerprints['files']) | {'expected_fingerprints.json'}
