import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scmetabasin import scMetaBasin, load_representations
from scmetabasin.cli import make_parser
from scmetabasin.result import save_scmetabasin_results


def decision(k):
    return dict(target_K=k, info={'status': 'estimated'},
                ranking=pd.DataFrame(columns=['K', 'eigengap']),
                eigenvalues=pd.DataFrame(columns=['index', 'eigenvalue']))



class AutomaticKTests(unittest.TestCase):
    def setUp(self):
        x=np.vstack([np.ones((10,3))*center for center in [-4,0,4]])
        self.bank={'a':x,'b':x*2,'c':x+1}
        self.ids=np.array([f'cell_{i}' for i in range(len(x))])

    def test_K_is_optional_in_cli(self):
        args=make_parser().parse_args(['--representations','bank.npz','--output','out'])
        self.assertIsNone(args.k)

    def test_manual_mode_never_estimates_K(self):
        with patch('scmetabasin.automatic._estimate_canonical',side_effect=AssertionError('automatic path called')):
            model=scMetaBasin(n_clusters=3,seeds=range(6))
            y=model.fit_predict(self.bank,cell_ids=self.ids)
        self.assertEqual(model.k_mode_,'manual')
        self.assertEqual(len(np.unique(y)),3)
        self.assertIsNone(model.estimated_K_)

    def test_repeated_auto_fit_reestimates_K(self):
        model=scMetaBasin(seeds=range(6))
        with patch('scmetabasin.automatic._estimate_canonical',side_effect=[decision(3),decision(2)]) as estimate:
            self.assertIsNotNone(model.fit_predict(self.bank,cell_ids=self.ids))
            self.assertEqual(model.estimated_K_,3)
            self.assertIsNotNone(model.fit_predict(self.bank,cell_ids=self.ids))
            self.assertEqual(model.estimated_K_,2)
            self.assertEqual(estimate.call_count,2)

    def test_manual_core_failure_still_raises(self):
        model=scMetaBasin(n_clusters=3)
        with patch.object(model,'_fit_known_k',side_effect=RuntimeError('No selectable meta-basin with >=2 representations.')):
            with self.assertRaisesRegex(RuntimeError,'No selectable'):
                model.fit_predict(self.bank,cell_ids=self.ids)

    def test_directory_input_and_cell_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            for name,x in self.bank.items():
                np.save(Path(folder)/f'{name}.npy',x)
            ids=np.array([f'cell_{i}' for i in range(30)])
            np.save(Path(folder)/'cell_ids.npy',ids)
            bank,loaded=load_representations(folder)
            self.assertEqual(sorted(bank),sorted(self.bank))
            np.testing.assert_array_equal(ids,loaded)
            np.save(Path(folder)/'truth.npy',np.zeros(30))
            with self.assertRaisesRegex(ValueError,'2-D'):
                load_representations(folder)

    def test_invalid_K_and_cell_count(self):
        for k in [True,0,1,2.5]:
            with self.subTest(k=k), self.assertRaises(ValueError):
                scMetaBasin(n_clusters=k)
        with self.assertRaisesRegex(ValueError,'exceeds'):
            scMetaBasin(n_clusters=31).fit_predict(self.bank,cell_ids=self.ids)
        with self.assertRaisesRegex(ValueError,'>=10'):
            scMetaBasin().fit_predict({'a':np.ones((8,2)),'b':np.ones((8,2))},cell_ids=np.arange(8).astype(str))

    def test_unstructured_gaussian_and_uniform_return_partition(self):
        for distribution in ('gaussian', 'uniform'):
            with self.subTest(distribution=distribution):
                rng=np.random.default_rng(74)
                bank={f'view_{i}': (rng.normal(size=(600,32)) if distribution=='gaussian'
                                   else rng.uniform(-1,1,size=(600,32))) for i in range(5)}
                ids=np.array([f'cell_{i:04}' for i in range(600)])
                model=scMetaBasin()
                labels = model.fit_predict(bank,cell_ids=ids)
                self.assertEqual(len(labels), 600)
                self.assertGreaterEqual(model.estimated_K_, 2)
                self.assertEqual(model.auto_k_info_['method'],'mv_laplacian_eigengap')

    def test_auto_serialization_does_not_call_estimated_K_known(self):
        model=scMetaBasin(seeds=range(6))
        with patch('scmetabasin.automatic._estimate_canonical',return_value=decision(3)):
            model.fit_predict(self.bank,cell_ids=self.ids)
        with tempfile.TemporaryDirectory() as folder:
            save_scmetabasin_results(model,folder)
            summary=json.loads((Path(folder)/'scmetabasin_summary.json').read_text())
            self.assertIsNone(summary['known_K'])
            self.assertEqual(summary['estimated_K'],3)
            self.assertEqual(summary['realized_K'],3)


if __name__=='__main__':
    unittest.main()
