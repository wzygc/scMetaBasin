"""Automated unit & regression tests for scmetabasin_extensions v0.4.0-ext8."""
from __future__ import annotations

import builtins
import hashlib
import json
import os
import pathlib
import sys
import tempfile
import types
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import adjusted_rand_score

EXT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXT_ROOT))
_env_src = os.environ.get("SCMETABASIN_SRC")
if _env_src and pathlib.Path(_env_src).exists():
    sys.path.insert(0, _env_src)

import scmetabasin_extensions as ext
from scmetabasin import scMetaBasin
import scmetabasin.automatic as smb_auto
from scmetabasin.clusterer import _compressed_average, _joint_atoms


class TestExtensions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(77)
        eta = np.zeros((180, 120), dtype=np.float64)
        for c in range(3):
            eta[c * 60 : (c + 1) * 60, c * 25 : (c + 1) * 25] = 2.0
        mu = np.exp(eta) * 2.0
        cls.counts = sparse.csr_matrix(rng.poisson(mu).astype(np.float32))
        cls.x_hvg, cls.z_pca = ext.preprocess_scrna(cls.counts, n_top_genes=100, n_pcs=16, random_state=42)

    def test_preprocess_shapes_and_dtypes(self):
        self.assertEqual(self.x_hvg.shape, (180, 100))
        self.assertEqual(self.z_pca.shape, (180, 16))
        self.assertEqual(self.x_hvg.dtype, np.float32)
        self.assertEqual(self.z_pca.dtype, np.float32)

    def test_fiveview_ann_and_det5(self):
        from scmetabasin.fiveview import build_fiveview, initialize_gat_weights

        v_exact_guard = ext.build_fiveview_ann(self.x_hvg, self.z_pca, gat_seed=42, use_ann_global=True)
        v_v040 = build_fiveview(self.x_hvg, self.z_pca, gat_weights=initialize_gat_weights(16, seed=42))
        for k in v_v040:
            np.testing.assert_array_equal(v_exact_guard[k], v_v040[k])

        v_ann = ext.build_fiveview_ann(self.x_hvg, self.z_pca, gat_seed=42, use_ann_global=True, ann_min_cells=0)
        self.assertEqual(len(v_ann), 5)
        v_det1 = ext.build_det5_views(self.x_hvg, self.z_pca, use_ann_global=False)
        v_det2 = ext.build_det5_views(self.x_hvg, self.z_pca, use_ann_global=False)
        self.assertIn("pf_global_sym_k1", v_det1)
        for k in v_det1:
            np.testing.assert_array_equal(v_det1[k], v_det2[k])
        with self.assertRaises(ValueError):
            ext.build_fiveview_ann(self.x_hvg, self.z_pca, batch_size=0)
        with self.assertRaises(ValueError):
            ext.build_fiveview_ann(self.x_hvg, self.z_pca, n_neighbors=0)
        with self.assertRaises(ValueError):
            ext.build_fiveview_ann(self.x_hvg, self.z_pca, ann_min_cells=-1)
        with self.assertRaises(ValueError):
            ext.build_fiveview_ann(self.x_hvg, self.z_pca, gat_weights={"W": np.zeros((2, 2))})

    def test_fiveview_ann_numpy_fallback_without_torch(self):
        gat_npz = EXT_ROOT / "gat_weights_dim32_seed42.npz"
        xh32, zp32 = ext.preprocess_scrna(self.counts)
        v_torch = ext.build_fiveview_ann(xh32, zp32, gat_weights=gat_npz, use_ann_global=False)

        real_import = builtins.__import__

        def _no_torch_import(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise ImportError("mocked absent PyTorch")
            return real_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=_no_torch_import):
            v_np = ext.build_fiveview_ann(xh32, zp32, gat_weights=gat_npz, use_ann_global=False)
        for k in v_torch:
            if k == "gat_batch_current_k1_b1_ext":
                self.assertLess(float(np.max(np.abs(v_torch[k] - v_np[k]))), 5e-5)
            else:
                np.testing.assert_array_equal(v_torch[k], v_np[k])

    def test_pure_anchored_uniform_across_10k_to_50k_window(self):
        # Verify that in [10,000, 50,000), both mode=True and mode='auto' anchor strictly on Z_Pure
        rng = np.random.default_rng(12)
        z_pure = rng.standard_normal((12000, 8)).astype(np.float32)
        v_exact_like = {
            "pure_latent": z_pure,
            "gat_batch_current_k1_b1_ext": z_pure + 0.1,
            "pf_batch_symmetric_k1_b1_ext": z_pure + 0.2,
            "pf_global_union_k1_b1_ext": z_pure + 0.3,
            "pf_global_mutual_k1_b1_ext": z_pure + 0.4,
        }
        v_ann_like = dict(v_exact_like)
        v_ann_like["pf_global_union_k1_b1_ext"] = v_exact_like["pf_global_union_k1_b1_ext"] + 1e-4
        for md in (True, "auto"):
            with ext.pure_anchored_context(mode=md):
                _, inv_ex = smb_auto.canonical_bank(v_exact_like)
                _, inv_an = smb_auto.canonical_bank(v_ann_like)
                np.testing.assert_array_equal(inv_ex, inv_an)

    def test_pure_anchored_order_invariance_and_automatic_patch(self):
        v_det = ext.build_det5_views(self.x_hvg, self.z_pca, use_ann_global=False)
        v_pert = {k: (val + 1e-4 if k == "pf_global_sym_k1" else val) for k, val in v_det.items()}
        perm = np.random.default_rng(123).permutation(len(self.z_pca))
        v_perm = {k: val[perm] for k, val in v_det.items()}
        orig_auto_fn = smb_auto.canonical_bank
        _, inv_unp_base = smb_auto.canonical_bank(v_det)
        _, inv_unp_pert = smb_auto.canonical_bank(v_pert)
        self.assertFalse(np.array_equal(inv_unp_base, inv_unp_pert))
        with ext.pure_anchored_context():
            self.assertIsNot(smb_auto.canonical_bank, orig_auto_fn)
            _, inv_pa_base = smb_auto.canonical_bank(v_det)
            _, inv_pa_pert = smb_auto.canonical_bank(v_pert)
            np.testing.assert_array_equal(inv_pa_base, inv_pa_pert)
            r_base = smb_auto.estimate_k(v_det)
            self.assertGreaterEqual(r_base["target_K"], 2)

            m1 = scMetaBasin(n_clusters=3, seeds=range(10))
            p1 = m1.fit_predict(v_det)
            m2 = scMetaBasin(n_clusters=3, seeds=range(10))
            p2 = m2.fit_predict(v_perm)
        self.assertIs(smb_auto.canonical_bank, orig_auto_fn)
        self.assertAlmostEqual(adjusted_rand_score(p1[perm], p2), 1.0, places=10)

    def test_stab5_autok_and_single_seed_v040_exact_match(self):
        v_det = ext.build_det5_views(self.x_hvg, self.z_pca, use_ann_global=False)
        k_est, gaps, hit = ext.estimate_k_stab5(v_det, max_k=10)
        self.assertGreaterEqual(k_est, 2)
        self.assertLessEqual(k_est, 10)
        self.assertEqual(len(gaps), 9)
        self.assertIsInstance(hit, bool)
        with self.assertRaises(KeyError):
            ext.estimate_k_stab5({"pf_global_sym_k1": v_det["pf_global_sym_k1"]}, pure_anchored=True)

        ref = smb_auto.estimate_k(v_det)
        k_s1, gaps_s1, hit_s1 = ext.estimate_k_stab5(
            v_det, seeds=(41,), max_subsample=1000, max_k=19, pure_anchored=False
        )
        self.assertEqual(k_s1, ref["target_K"])
        self.assertEqual(hit_s1, ref["info"]["search_boundary_hit"])
        ref_gaps = ref["ranking"].sort_values("K")["eigengap"].to_numpy(dtype=np.float64)
        np.testing.assert_allclose(gaps_s1, ref_gaps, rtol=0.0, atol=1e-12)

    def test_uncapped_solvers_bit_exact_and_topo_zero_violations(self):
        rng = np.random.default_rng(99)
        parts = rng.integers(0, 5, size=(5, 250), dtype=np.int32)
        tags, inv, cnts = _joint_atoms(parts)
        p_v040 = _compressed_average(tags, inv, cnts.copy(), 5)
        p_hp = ext.exact_canonical_heap_upgma(tags, inv, cnts.copy(), 5)
        p_rat = ext.exact_rational_canonical_upgma(tags, inv, cnts.copy(), 5)
        p_nnc, inv_cnt, topo_v = ext.nn_chain_upgma_full(tags, inv, cnts.copy(), 5, return_diagnostics=True)
        np.testing.assert_array_equal(p_v040, p_hp)
        self.assertAlmostEqual(adjusted_rand_score(p_v040, p_rat), 1.0, places=12)
        self.assertEqual(inv_cnt, 0)
        self.assertEqual(topo_v, 0)
        self.assertEqual(len(np.unique(p_nnc)), 5)

        rng2 = np.random.default_rng(2026)
        for _ in range(20):
            t_raw = rng2.integers(0, 6, size=(80, 4), dtype=np.int32)
            t_u = np.unique(t_raw, axis=0)
            k_req = int(rng2.integers(2, min(15, len(t_u))))
            c_u = rng2.integers(1, 20, size=len(t_u), dtype=np.int64)
            inv_u = np.arange(len(t_u), dtype=np.int32)
            out_s, i_s, tv_s = ext.nn_chain_upgma_full(t_u, inv_u, c_u, k_req, return_diagnostics=True)
            self.assertEqual(i_s, 0)
            self.assertEqual(tv_s, 0)
            self.assertEqual(len(np.unique(out_s)), k_req)

        import scmetabasin.clusterer as smb_clust

        orig_cp = smb_clust.consensus_partition
        v_det = ext.build_det5_views(self.x_hvg, self.z_pca, use_ann_global=False)
        p_ref = scMetaBasin(n_clusters=3, seeds=range(10)).fit_predict(v_det)
        with ext.uncapped_consensus_context("exact_canonical_heap"):
            self.assertIsNot(smb_clust.consensus_partition, orig_cp)
            p_ctx = scMetaBasin(n_clusters=3, seeds=range(10)).fit_predict(v_det)
        self.assertIs(smb_clust.consensus_partition, orig_cp)
        np.testing.assert_array_equal(p_ref, p_ctx)

    def test_dominant_fallback_50_50_single_view_and_cons_eff_k_guard(self):
        n1 = types.SimpleNamespace(representation="pure_latent", basin_fraction=0.50, labels=np.array([0, 0, 1, 1]), medoid_stability=0.80, basin_id=0)
        n2 = types.SimpleNamespace(representation="pure_latent", basin_fraction=0.50, labels=np.array([0, 1, 0, 1]), medoid_stability=0.95, basin_id=1)
        self.assertEqual(ext.select_dominant_fallback_dedup([n1, n2]), [])
        n3 = types.SimpleNamespace(representation="pf_global_union", basin_fraction=0.60, labels=np.array([0, 0, 1, 1]), medoid_stability=0.90, basin_id=0)
        res_a = ext.select_dominant_fallback_dedup([n1, n2, n3])
        res_b = ext.select_dominant_fallback_dedup([n2, n1, n3])
        self.assertEqual(len(res_a), 2)
        self.assertEqual({n.representation for n in res_a}, {"pure_latent", "pf_global_union"})
        self.assertIs(res_a[1], n2)
        self.assertIs(res_b[1], n2)

    def test_export_qualifying_alternatives_and_sub020_fallthrough(self):
        v_det = ext.build_det5_views(self.x_hvg, self.z_pca, use_ann_global=False)
        mb = scMetaBasin(n_clusters=3, seeds=range(15))
        _ = mb.fit_predict(v_det)
        out = ext.export_qualifying_alternatives_and_atoms(mb)
        self.assertIn("eligible_table", out)
        self.assertIn("atom_labels", out)
        self.assertEqual(len(out["atom_labels"]), 180)

        mt_sub = pd.DataFrame([
            dict(meta_id=0, candidate_count=3, crossrep_mean_ARI=0.90, effective_k=2.0,
                 mean_basin_fraction=0.15, frozen_score=0.9075, stable_signature="aaa"),
            dict(meta_id=1, candidate_count=3, crossrep_mean_ARI=0.80, effective_k=2.0,
                 mean_basin_fraction=0.12, frozen_score=0.8060, stable_signature="bbb"),
        ])
        mock_fallthrough = types.SimpleNamespace(
            s1b_fallback_=False,
            selection_mode_="V2",
            selected_meta_id_=0,
            labels_=np.array([10, 10, 20, 20], dtype=np.int32),
            meta_labels_={0: np.array([10, 10, 20, 20], dtype=np.int32),
                          1: np.array([10, 20, 20, 20], dtype=np.int32)},
            meta_table_=mt_sub,
            atom_labels_=np.array([0, 1, 2, 2], dtype=np.int32),
            n_atoms_=3,
        )
        out_ft = ext.export_qualifying_alternatives_and_atoms(mock_fallthrough)
        self.assertEqual(len(out_ft["eligible_table"]), 2)
        self.assertIn(1, out_ft["qualifying_boundaries"])
        self.assertEqual(out_ft["qualifying_boundaries"][1]["n_reassigned"], 1)

        mock_s1b = types.SimpleNamespace(**{**mock_fallthrough.__dict__, "s1b_fallback_": True,
                                            "selection_mode_": "S1b_dom_consensus", "selected_meta_id_": -1})
        out_s1b = ext.export_qualifying_alternatives_and_atoms(mock_s1b)
        self.assertEqual(len(out_s1b["eligible_table"]), 0)
        self.assertEqual(len(out_s1b["qualifying_boundaries"]), 0)

    def test_parallel_fit_and_recommended_context_bit_exact(self):
        v_det = ext.build_det5_views(self.x_hvg, self.z_pca, use_ann_global=False)
        m_seq = scMetaBasin(n_clusters=3, seeds=range(16))
        p_seq = m_seq.fit_predict(v_det)
        with ext.parallel_fit_context(n_jobs=5):
            m_par = scMetaBasin(n_clusters=3, seeds=range(16))
            p_par = m_par.fit_predict(v_det)
        np.testing.assert_array_equal(p_seq, p_par)
        self.assertTrue(hasattr(m_par, "basin_nodes_"))
        self.assertGreaterEqual(len(m_par.basin_nodes_), 5)

        with ext.recommended_extensions_context(n_jobs=5):
            m_rec = scMetaBasin(n_clusters=3, seeds=range(16))
            p_rec = m_rec.fit_predict(v_det)
        self.assertEqual(len(np.unique(p_rec)), 3)

    def test_stab5_arpack_fallback_on_ill_conditioned_graph(self):
        from scipy.sparse.linalg import ArpackNoConvergence
        import scmetabasin_extensions.autok_stab5 as st5_mod

        v_det = ext.build_det5_views(self.x_hvg, self.z_pca, use_ann_global=False)

        def _raise_arpack(*args, **kwargs):
            raise ArpackNoConvergence("forced test non-convergence", np.zeros(2), np.zeros((180, 2)))

        with patch.object(st5_mod, "eigsh", side_effect=_raise_arpack):
            k_fb, gaps_fb, hit_fb = ext.estimate_k_stab5(v_det, seeds=(41,), max_k=8)
        self.assertGreaterEqual(k_fb, 2)
        self.assertEqual(len(gaps_fb), 7)
        self.assertIsInstance(hit_fb, bool)

    def test_autok_options_context_wiring_in_fit_predict(self):
        v_det = ext.build_det5_views(self.x_hvg, self.z_pca, use_ann_global=False)
        orig_est_canon = smb_auto._estimate_canonical
        with ext.autok_options_context(max_subsample=120, max_k=12, seeds=(41, 42, 43)):
            self.assertIsNot(smb_auto._estimate_canonical, orig_est_canon)
            mb = scMetaBasin(n_clusters=None, seeds=range(10))
            lbl = mb.fit_predict(v_det)
            self.assertEqual(mb.auto_k_info_["screening_cells"], 120)
            self.assertEqual(mb.auto_k_info_["search_cap"], 12)
            self.assertEqual(mb.auto_k_info_["screening_seeds"], [41, 42, 43])
            self.assertGreaterEqual(len(np.unique(lbl)), 2)
        self.assertIs(smb_auto._estimate_canonical, orig_est_canon)
        with self.assertRaises(ValueError):
            with ext.autok_options_context(max_subsample=5):
                pass
        with self.assertRaises(ValueError):
            with ext.autok_options_context(max_k=1):
                pass

    def test_recommended_context_arpack_fallback_and_autok_params(self):
        from scipy.sparse.linalg import ArpackNoConvergence
        import scmetabasin_extensions.autok_stab5 as st5_mod

        v_det = ext.build_det5_views(self.x_hvg, self.z_pca, use_ann_global=False)

        def _raise_arpack(*args, **kwargs):
            raise ArpackNoConvergence("forced fit_predict non-convergence", np.zeros(2), np.zeros((150, 2)))

        with patch.object(st5_mod, "eigsh", side_effect=_raise_arpack):
            with ext.recommended_extensions_context(
                n_jobs=2, max_subsample=150, max_k=10, autok_seeds=(41, 42)
            ):
                mb = scMetaBasin(n_clusters=None, seeds=range(8))
                lbl = mb.fit_predict(v_det)
                self.assertTrue(mb.auto_k_info_["dense_arpack_fallback_used"])
                self.assertEqual(mb.auto_k_info_["screening_cells"], 150)
                self.assertEqual(mb.auto_k_info_["search_cap"], 10)
                self.assertGreaterEqual(len(np.unique(lbl)), 2)

    def test_uniform_subsample_schedule_overwrite_guard_and_complete_hashes(self):
        from scmetabasin_extensions.cli_ext import main as cli_main

        self.assertEqual(ext.resolve_max_subsample("auto", 1500), 4000)
        self.assertEqual(ext.resolve_max_subsample("auto", 25000), 4000)
        self.assertEqual(ext.resolve_max_subsample("auto", 161764), 4000)
        with self.assertRaises(ValueError):
            ext.resolve_max_subsample("invalid", 1000)

        with tempfile.TemporaryDirectory() as tmp:
            tpath = pathlib.Path(tmp)
            in_npz = tpath / "toy_counts.npz"
            out_dir = tpath / "out_cli"
            np.savez_compressed(
                in_npz,
                counts=self.counts.toarray(),
                cell_ids=np.array([f"c{i}" for i in range(self.counts.shape[0])]),
            )
            rc = cli_main([str(in_npz), "-o", str(out_dir), "--view-mode", "det5", "--n-seeds", "10", "--n-jobs", "2"])
            self.assertEqual(rc, 0)
            expected_files = {
                "cluster_labels.csv",
                "eligible_metabasins.csv",
                "cell_partitions_and_boundaries.csv",
                "qualifying_boundaries_summary.csv",
                "extension_run_summary.json",
            }
            for fn in expected_files:
                self.assertTrue((out_dir / fn).exists(), f"Missing {fn}")
            hashes_df = pd.read_csv(out_dir / "file_hashes.csv")
            hashed_set = set(hashes_df["file"].tolist())
            self.assertTrue(expected_files.issubset(hashed_set))
            for _, hrow in hashes_df.iterrows():
                fp = out_dir / hrow["file"]
                self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), hrow["sha256"])

            # Non-empty output directory must raise FileExistsError unless --overwrite is passed
            with self.assertRaises(FileExistsError):
                cli_main([str(in_npz), "-o", str(out_dir), "--view-mode", "det5", "--n-seeds", "10", "--n-jobs", "2"])
            rc2 = cli_main([str(in_npz), "-o", str(out_dir), "--overwrite", "--view-mode", "det5", "--n-seeds", "10", "--n-jobs", "2"])
            self.assertEqual(rc2, 0)

    def test_cli_h5ad_layer_gat_weights_and_v040_legacy_replay(self):
        import anndata as ad
        from scmetabasin.fiveview import build_fiveview, initialize_gat_weights
        from scmetabasin_extensions.cli_ext import main as cli_main

        cids = np.array([f"c{i}" for i in range(self.counts.shape[0])])
        gat_npz = EXT_ROOT / "gat_weights_dim32_seed42.npz"
        self.assertTrue(gat_npz.exists())

        xh32, zp32 = ext.preprocess_scrna(self.counts)
        v_frozen = build_fiveview(xh32, zp32, gat_weights=initialize_gat_weights(32, seed=42))
        mb_ref = scMetaBasin(n_clusters=None, seeds=range(10))
        lbl_ref = mb_ref.fit_predict(v_frozen, cell_ids=cids)

        with tempfile.TemporaryDirectory() as tmp:
            tpath = pathlib.Path(tmp)
            h5_p = tpath / "sample_layered.h5ad"
            out_leg = tpath / "out_legacy"
            out_ext7 = tpath / "out_ext7"
            with pd.option_context("future.infer_string", False):
                adata = ad.AnnData(
                    X=np.zeros(self.counts.shape, dtype=np.float32),
                    obs=pd.DataFrame(index=pd.Index(cids.tolist(), dtype=object)),
                    var=pd.DataFrame(index=pd.Index([f"g{j}" for j in range(self.counts.shape[1])], dtype=object)),
                )
                adata.layers["counts"] = self.counts.copy()
                adata.write_h5ad(h5_p)

            rc_leg = cli_main([
                str(h5_p), "--layer", "counts", "-o", str(out_leg),
                "--gat-weights", str(gat_npz), "--v040-legacy", "--n-seeds", "10", "--n-jobs", "2",
            ])
            self.assertEqual(rc_leg, 0)
            cell_leg = pd.read_csv(out_leg / "cell_partitions_and_boundaries.csv")
            np.testing.assert_array_equal(cell_leg["default_cluster"].to_numpy(), lbl_ref)

            rc_ext7 = cli_main([
                str(h5_p), "--layer", "counts", "-o", str(out_ext7),
                "--gat-weights", str(gat_npz), "--n-seeds", "10", "--n-jobs", "2",
            ])
            self.assertEqual(rc_ext7, 0)
            summ_ext7 = json.loads((out_ext7 / "extension_run_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summ_ext7["pure_anchored_mode"], "True")

    def test_ext8_zero_torch_default_gat_scale_knn_and_rational_heap(self):
        import inspect
        import unittest.mock as mock
        from scmetabasin_extensions.autok_stab5 import _eval_canonical_laplacian_draws

        # 1. build_det5_views defaults use_ann_global=True
        sig = inspect.signature(ext.build_det5_views)
        self.assertTrue(sig.parameters["use_ann_global"].default)

        # 2. Zero-PyTorch execution with gat_weights=None succeeds cleanly without ImportError
        with mock.patch.dict(sys.modules, {"torch": None}):
            v_no_torch = ext.build_fiveview_ann(self.x_hvg, self.z_pca, gat_weights=None, gat_seed=99, use_ann_global=False)
            self.assertEqual(len(v_no_torch), 5)
            v_seed42 = ext.build_fiveview_ann(self.x_hvg, self.z_pca, gat_weights=None, gat_seed=42, use_ann_global=False)
            self.assertEqual(len(v_seed42), 5)

        # 3. Density-invariant scale_knn scales k_nn from 15 at n=1,000 to 30 at n=2,000
        rng = np.random.default_rng(7)
        big_bank = {f"v{i}": rng.normal(size=(2000, 8)).astype(np.float32) for i in range(2)}
        r_scaled = _eval_canonical_laplacian_draws(big_bank, max_subsample=2000, scale_knn=True)
        r_fixed = _eval_canonical_laplacian_draws(big_bank, max_subsample=2000, scale_knn=False)
        self.assertEqual(r_scaled["info"]["k_nn"], 30)
        self.assertEqual(r_fixed["info"]["k_nn"], 15)

        # 4. Exact rational near-tie cross-multiplication inside exact_canonical_heap_upgma at N > 23,170
        tags = np.array([[0, 0, 0, 0, 0], [1, 1, 1, 1, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 1]], dtype=np.int32)
        cnts = np.array([15001, 15003, 15007, 15011], dtype=np.int64)
        inv = np.arange(4, dtype=np.int32)
        p_hp = ext.exact_canonical_heap_upgma(tags, inv, cnts.copy(), 2)
        p_rat = ext.exact_rational_canonical_upgma(tags, inv, cnts.copy(), 2)
        np.testing.assert_array_equal(p_hp, p_rat)

    def test_bundled_package_data_gat_v040_legacy_api_and_obsm_cli(self):
        import anndata as ad
        import unittest.mock as mock
        from scmetabasin.fiveview import initialize_gat_weights
        from scmetabasin_extensions.cli_ext import main as cli_main, run_scmetabasin_end_to_end
        from scmetabasin_extensions.fiveview_ann import _init_gat_weights_zero_torch

        # 1. Bundled package-data GAT weights resolve identically without root .npz or PyTorch
        pkg_npz = pathlib.Path(ext.__file__).resolve().parent / "data" / "gat_weights_dim32_seed42.npz"
        self.assertTrue(pkg_npz.exists(), f"Missing bundled package-data GAT weights: {pkg_npz}")
        ref_w = initialize_gat_weights(32, seed=42)
        with mock.patch.dict(sys.modules, {"torch": None}):
            w_zero_torch = _init_gat_weights_zero_torch(32, 42)
        for key in ("W", "a_self", "a_neighs"):
            np.testing.assert_array_equal(w_zero_torch[key], ref_w[key])

        # 2. Python API run_scmetabasin_end_to_end(v040_legacy=True) enforces use_ann_global=False & max_subsample=1000
        cids = np.array([f"c{i}" for i in range(self.counts.shape[0])])
        with tempfile.TemporaryDirectory() as tmp:
            tpath = pathlib.Path(tmp)
            out_api_leg = tpath / "out_api_legacy"
            with mock.patch("scmetabasin_extensions.fiveview_ann._global_knn_pynndescent", side_effect=AssertionError("PyNNDescent must not run in v040_legacy")):
                res_leg = run_scmetabasin_end_to_end(
                    self.counts,
                    out_api_leg,
                    cell_ids=cids,
                    use_ann_global=True,
                    ann_min_cells=0,
                    n_jobs=2,
                    seeds=range(8),
                    v040_legacy=True,
                )
            self.assertFalse(res_leg["summary"]["use_ann_global"])
            self.assertEqual(res_leg["summary"]["pure_anchored_mode"], "False")
            self.assertEqual(res_leg["summary"]["auto_k_screening_cells"], 180)

            # 3. CLI --obsm supports precomputed / batch-integrated embeddings (e.g. X_pca_harmony)
            h5_obsm = tpath / "integrated_obsm.h5ad"
            out_obsm = tpath / "out_obsm"
            xh32, zp32 = ext.preprocess_scrna(self.counts)
            with pd.option_context("future.infer_string", False):
                adata = ad.AnnData(
                    X=np.zeros((self.counts.shape[0], 4), dtype=np.float32),
                    obs=pd.DataFrame(index=pd.Index(cids.tolist(), dtype=object)),
                    var=pd.DataFrame(index=pd.Index([f"g{j}" for j in range(4)], dtype=object)),
                )
                adata.obsm["X_pca_harmony"] = zp32
                adata.write_h5ad(h5_obsm)
            rc_obsm = cli_main([
                str(h5_obsm), "--obsm", "X_pca_harmony", "-o", str(out_obsm), "--n-seeds", "8", "--n-jobs", "2",
            ])
            self.assertEqual(rc_obsm, 0)
            summ_obsm = json.loads((out_obsm / "extension_run_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summ_obsm["input_mode"], "obsm:X_pca_harmony")
            self.assertGreaterEqual(summ_obsm["n_clusters"], 2)

        # 4. Exact BLAS-chunked pairwise_partition_ari matches reference bit-for-bit in float32
        import scmetabasin.clusterer as smb_clust
        from scmetabasin_extensions.parallel_fit import _fast_exact_pairwise_partition_ari

        rng_p = np.random.default_rng(123)
        parts_test = rng_p.integers(0, 9, size=(24, 650), dtype=np.int32)
        parts_test[3] = np.where(parts_test[3] == 4, 2, parts_test[3])  # non-contiguous label gap
        m_fast = _fast_exact_pairwise_partition_ari(parts_test, smb_clust.pairwise_partition_ari)
        m_ref = smb_clust.pairwise_partition_ari(parts_test)
        np.testing.assert_array_equal(m_fast, m_ref)

    def test_lean_h5ad_streaming_and_highdim_lowdim_obsm(self):
        import anndata as ad
        from scmetabasin_extensions.cli_ext import _load_h5ad_lean, main as cli_main

        cids = np.array([f"cell_{i}" for i in range(self.counts.shape[0])])
        with tempfile.TemporaryDirectory() as tmp:
            tpath = pathlib.Path(tmp)
            h5_p = tpath / "multi_slot.h5ad"
            rng = np.random.default_rng(77)
            emb50 = rng.normal(size=(self.counts.shape[0], 50)).astype(np.float32)
            emb10 = rng.normal(size=(self.counts.shape[0], 10)).astype(np.float32)
            with pd.option_context("future.infer_string", False):
                adata = ad.AnnData(
                    X=self.counts.tocsr(),
                    obs=pd.DataFrame(index=pd.Index(cids.tolist(), dtype=object)),
                    var=pd.DataFrame(index=pd.Index([f"gene_{j}" for j in range(self.counts.shape[1])], dtype=object)),
                )
                adata.layers["raw_counts"] = self.counts.tocsc()
                adata.obsm["X_latent50"] = emb50
                adata.obsm["X_scVI10"] = emb10
                adata.write_h5ad(h5_p)

            x_csr, ids_csr = _load_h5ad_lean(h5_p)
            self.assertTrue(sparse.isspmatrix_csr(x_csr))
            np.testing.assert_array_equal(ids_csr, cids)
            np.testing.assert_allclose(x_csr.toarray(), self.counts.toarray())

            x_lay, _ = _load_h5ad_lean(h5_p, layer="raw_counts")
            self.assertTrue(sparse.isspmatrix_csr(x_lay))
            np.testing.assert_allclose(x_lay.toarray(), self.counts.toarray())

            e50_loaded, _ = _load_h5ad_lean(h5_p, obsm="X_latent50")
            self.assertEqual(e50_loaded.shape, (180, 50))

            # >32-D unordered embedding projects via 32-PC SVD; <32-D embedding handles GAT weights gracefully
            out50 = tpath / "out50"
            rc50 = cli_main([str(h5_p), "--obsm", "X_latent50", "-o", str(out50), "--n-seeds", "6", "--n-jobs", "2"])
            self.assertEqual(rc50, 0)
            out10 = tpath / "out10"
            gat_npz = EXT_ROOT / "scmetabasin_extensions" / "data" / "gat_weights_dim32_seed42.npz"
            with warnings.catch_warnings(record=True) as w_rec:
                warnings.simplefilter("always")
                rc10 = cli_main([
                    str(h5_p), "--obsm", "X_scVI10", "--gat-weights", str(gat_npz),
                    "-o", str(out10), "--n-seeds", "6", "--n-jobs", "2",
                ])
            self.assertEqual(rc10, 0)
            self.assertTrue(any("dim=10" in str(w.message) for w in w_rec))

    def test_local_kplus1_and_post_selection_nb_adjudication(self):
        # 1. Compensatory K-to-K reversal eliminated by primary_split_and_kplus1
        # Default merges A1+A2 (cluster 0) while separating B1 (1) and B2 (2);
        # Alternative splits A1 (0) vs A2 (1) while compensatory-merging B1+B2 (2).
        p_def = np.array([0] * 40 + [0] * 40 + [1] * 50 + [2] * 50, dtype=np.int32)
        p_alt = np.array([0] * 40 + [1] * 40 + [2] * 50 + [2] * 50, dtype=np.int32)
        p_kp1, m_a, m_b, outer_c = ext.primary_split_and_kplus1(p_def, p_alt)
        self.assertEqual(outer_c, 0)
        self.assertEqual(int(m_a.sum()), 40)
        self.assertEqual(int(m_b.sum()), 40)
        self.assertEqual(len(np.unique(p_kp1)), 4)
        # B1 and B2 stay completely separated in p_kp1!
        self.assertEqual(len(np.unique(p_kp1[80:130])), 1)
        self.assertEqual(len(np.unique(p_kp1[130:180])), 1)
        self.assertNotEqual(int(p_kp1[80]), int(p_kp1[130]))

        # 2. Homogeneous single-cluster NB noise bisection is rejected by parametric_nb_split_null_test,
        #    whereas a genuine bimodal NB split passes (p < 0.05)
        rng = np.random.default_rng(2026)
        n_hom, g_tot = 120, 150
        libs = rng.uniform(1500.0, 4000.0, size=n_hom)
        base_rates = rng.uniform(0.0005, 0.01, size=g_tot)
        base_rates /= base_rates.sum()
        alpha = 0.25
        lam_hom = rng.gamma(shape=1.0 / alpha, scale=alpha * (libs[:, None] * base_rates[None, :]))
        cnt_hom = rng.poisson(lam_hom).astype(np.float32)
        x_hom, z_hom = ext.preprocess_scrna(cnt_hom, n_top_genes=150, n_pcs=10)
        from sklearn.cluster import KMeans
        bisect_noise = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(z_hom)
        adj_noise = ext.adjudicate_boundary_split(
            x_hom, bisect_noise == 0, bisect_noise == 1, m_views=4, min_cells=25, n_null_draws=49, random_state=42
        )
        self.assertGreaterEqual(adj_noise["nb_split_null_p"], 0.05)
        self.assertFalse(adj_noise["passes_unimodal_adjudication"])

        # True bimodal NB cluster (first 60 vs second 60 differ on 35 programme genes)
        rates_bi = np.tile(base_rates, (n_hom, 1))
        rates_bi[:60, :20] *= 5.0
        rates_bi[60:, 20:40] *= 5.0
        rates_bi /= rates_bi.sum(axis=1, keepdims=True)
        lam_bi = rng.gamma(shape=1.0 / alpha, scale=alpha * (libs[:, None] * rates_bi))
        cnt_bi = rng.poisson(lam_bi).astype(np.float32)
        x_bi, _ = ext.preprocess_scrna(cnt_bi, n_top_genes=150, n_pcs=10)
        m0 = np.arange(n_hom) < 60
        adj_true = ext.adjudicate_boundary_split(
            x_bi, m0, ~m0, m_views=4, min_cells=25, n_null_draws=49, random_state=42
        )
        self.assertLess(adj_true["nb_split_null_p"], 0.05)
        self.assertTrue(adj_true["passes_unimodal_adjudication"])

    def test_manifest_sha256_self_consistent(self):
        mpath = EXT_ROOT / "manifest_sha256.json"
        if mpath.exists():
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            self.assertEqual(manifest["version"], ext.__version__)
            self.assertEqual(manifest["release"], "v0.4.0-ext8")
            for rel_p, exp_sha in manifest["files"].items():
                fp = EXT_ROOT / rel_p
                self.assertTrue(fp.exists(), f"Missing manifest file: {rel_p}")
                self.assertEqual(hashlib.sha256(fp.read_bytes()).hexdigest(), exp_sha, f"Hash mismatch: {rel_p}")


if __name__ == "__main__":
    unittest.main()
