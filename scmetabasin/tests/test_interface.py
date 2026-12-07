import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scmetabasin.cli import main, make_parser, parse_seeds
from scmetabasin.io import load_representations_npz
from scmetabasin.clusterer import discover_basins
from scmetabasin import __version__, scMetaBasin


class InterfaceTests(unittest.TestCase):
    def test_invalid_seed_lists(self):
        for value in ["0,0", "1", "-1,2", "4:2", "0:20000", "0:2:4"]:
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                parse_seeds(value)

    def test_custom_parameter_parsing(self):
        args = make_parser().parse_args(["--representations", "bank.npz", "--k", "3", "--output", "out",
                                        "--seeds", "0,2,4,6,8", "--meta-threshold", "0.8", "--max-basins", "4",
                                        "--prevalence-weight", "0.025"])
        self.assertEqual(args.seeds, [0, 2, 4, 6, 8])
        self.assertEqual(args.meta_threshold, 0.8)
        self.assertEqual(args.max_basins, 4)
        self.assertEqual(args.prevalence_weight, 0.025)

    def test_invalid_prevalence_weight(self):
        for value in [-0.01, float('nan'), float('inf')]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                scMetaBasin(n_clusters=3, prevalence_weight=value)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--representations", "missing.npz", "--k", "3", "--output", "out",
                      "--prevalence-weight", str(value)])

    def test_weight_changes_profile_and_saved_parameters(self):
        x = np.vstack([np.ones((10, 3))*center for center in [-4, 0, 4]])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"bank.npz"
            np.savez(path, a=x, b=x*2, c=x+1, cell_ids=np.array([f"cell_{i}" for i in range(len(x))]))
            for weight in [0.05, 0.0]:
                output = Path(folder)/str(weight)
                with contextlib.redirect_stdout(io.StringIO()):
                    main(["--representations", str(path), "--k", "3", "--output", str(output),
                          "--prevalence-weight", str(weight)])
                summary = json.loads((output/"scmetabasin_summary.json").read_text())
                self.assertEqual(summary["prevalence_weight"], weight)
                self.assertEqual(summary["parameters"]["prevalence_weight"], weight)
                self.assertEqual(summary["frozen_default_profile"], weight == 0.05)

    def test_custom_weight_changes_selection(self):
        rare = np.repeat(np.arange(3), 40)
        common = np.arange(120) % 3
        banks = []
        for offset in [0, 9, 18]:
            variant = common.copy()
            variant[offset], variant[offset + 1] = variant[offset + 1], variant[offset]
            banks.append(np.stack([rare]*5 + [variant]*15))
        representations = {name: np.full((120, 1), i, dtype=float) for i, name in enumerate(['a', 'b', 'c'])}
        selected = []
        for weight in [0.0, 0.5]:
            model = scMetaBasin(n_clusters=3, seeds=range(20), prevalence_weight=weight)
            with patch.object(model, '_solution_landscape', side_effect=banks):
                model.fit_predict(representations, cell_ids=np.array([f'cell_{i}' for i in range(120)]))
            selected.append(model.selected_meta_['mean_basin_fraction'])
        self.assertEqual(selected, [0.25, 0.75])

    def test_identical_partitions_form_one_basin(self):
        result = discover_basins(np.ones((6, 6), dtype=np.float32))
        self.assertEqual(result["k"], 1)
        np.testing.assert_array_equal(result["labels"], np.zeros(6, dtype=int))
        self.assertTrue(np.isnan(result["silhouette"]))

    def test_identical_candidate_bank_runs(self):
        x = np.vstack([np.ones((10, 3))*center for center in [-4, 0, 4]])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"bank.npz"
            output = Path(folder)/"out"
            np.savez(path, a=x, b=x*2, c=x+1, cell_ids=np.array([f"cell_{i}" for i in range(len(x))]))
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--representations", str(path), "--k", "3", "--output", str(output), "--seeds", "0:6"])
            summary = json.loads((output/"scmetabasin_summary.json").read_text())
            self.assertEqual(summary["realized_K"], 3)
            self.assertEqual(summary["n_discovered_basins"], 3)
            self.assertEqual(summary["selection_mode"], "V2")

    def test_invalid_input_row_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"bank.npz"
            np.savez(path, a=np.ones((8, 2)), b=np.ones((7, 3)))
            with self.assertRaisesRegex(ValueError, "n_cells"):
                load_representations_npz(path)
            np.savez(path, a=np.ones((8, 2)), b=np.ones((8, 3)), cell_ids=np.array(["only_one"]))
            with self.assertRaisesRegex(ValueError, "cell_ids"):
                load_representations_npz(path)

    def test_cli_effective_parameter_record(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(30, 4))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"bank.npz"
            output = Path(folder)/"out"
            ids = np.array([f"cell_{i}" for i in range(len(x))])
            np.savez(path, a=x, b=x*2, c=x+1, cell_ids=ids)
            with contextlib.redirect_stdout(io.StringIO()):
                main(["--representations", str(path), "--k", "3", "--output", str(output),
                      "--seeds", "0:6", "--meta-threshold", "0.8"])
            summary = json.loads((output/"scmetabasin_summary.json").read_text())
            self.assertEqual(summary["realized_K"], 3)
            self.assertEqual(summary["version"], __version__)
            self.assertEqual(summary["parameters"]["seeds"], list(range(6)))
            self.assertEqual(summary["parameters"]["meta_threshold"], 0.8)
            self.assertFalse(summary["frozen_default_profile"])
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--representations", str(path), "--k", "3", "--output", str(output)])
            self.assertEqual(json.loads((output/"scmetabasin_summary.json").read_text()), summary)


    def _guard_fixture(self, second, permutation=None):
        n = 100
        ids = np.array([f'cell_{i:03d}' for i in range(n)])
        rng = np.random.default_rng(73)
        bank = {f'view_{i}': rng.normal(size=(n, 3)) for i in range(8)}
        if permutation is not None:
            bank = {k: v[permutation] for k, v in bank.items()}
            ids = ids[permutation]
        collapsed = np.r_[np.zeros(97, dtype=int), np.ones(3, dtype=int)]
        matrix = np.full((8, 8), 0.2, dtype=np.float32)
        matrix[:3, :3] = 0.99
        matrix[3:, 3:] = 0.90
        np.fill_diagonal(matrix, 1.)
        def pairwise(parts):
            return matrix if len(parts) == 8 else np.eye(2, dtype=np.float32)
        model = scMetaBasin(n_clusters=2, seeds=range(2))
        with patch.object(model, '_solution_landscape', return_value=np.stack([collapsed, collapsed])),              patch('scmetabasin.clusterer.pairwise_partition_ari', side_effect=pairwise),              patch('scmetabasin.clusterer.discover_basins', return_value={'labels': np.zeros(2, dtype=int), 'k': 1, 'silhouette': np.nan}),              patch('scmetabasin.clusterer.make_meta_components', return_value=[list(range(3)), list(range(3, 8))]),              patch('scmetabasin.clusterer.balanced_representatives', side_effect=lambda component, *args: component),              patch('scmetabasin.clusterer.consensus_partition', side_effect=[collapsed, second]):
            model.fit_predict(bank, cell_ids=ids)
        return model

    def test_effective_k_guard_filters_collapsed_candidate(self):
        balanced = np.r_[np.zeros(75, dtype=int), np.ones(25, dtype=int)]
        model = self._guard_fixture(balanced)
        self.assertEqual(model.selected_meta_id_, 1)
        self.assertFalse(model.collapse_guard_fallback_)
        self.assertLess(model.meta_table_.iloc[0]['effective_k'], 1.5)
        self.assertGreaterEqual(model.meta_table_.iloc[1]['effective_k'], 1.5)

    def test_effective_k_guard_falls_back_when_all_collapsed(self):
        other = np.r_[np.zeros(96, dtype=int), np.ones(4, dtype=int)]
        model = self._guard_fixture(other)
        self.assertEqual(model.selected_meta_id_, 0)
        self.assertTrue(model.collapse_guard_fallback_)
        self.assertTrue((model.meta_table_['effective_k'] < 1.5).all())

    def test_effective_k_guard_preserves_row_permutation(self):
        balanced = np.r_[np.zeros(75, dtype=int), np.ones(25, dtype=int)]
        perm = np.random.default_rng(20261125).permutation(100)
        first = self._guard_fixture(balanced)
        second = self._guard_fixture(balanced, perm)
        np.testing.assert_array_equal(first.labels_, second.labels_[np.argsort(perm)])
        self.assertEqual(first.selected_meta_id_, second.selected_meta_id_)
        np.testing.assert_array_equal(first.meta_table_['effective_k'], second.meta_table_['effective_k'])


if __name__ == "__main__":
    unittest.main()
