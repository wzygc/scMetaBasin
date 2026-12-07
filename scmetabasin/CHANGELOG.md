# 0.4.0 (2026-11-28)

- Formal release of the frozen R170B algorithm under a unique version. All seven core modules are byte-identical to R170B.
- Updated release metadata, documentation, and the public API example for alternatives and disagreement atoms.

# 0.3.0 R170 (2026-11-28)

- Restrict final selection to meta-basins with mean basin fraction at least 0.20 when available. Preserve the dominant-basin fallback when none qualify.

# 0.3.0 R151 (2026-11-27)

- Retire the legacy AutoK worker option and no-split result contract. If consensus cannot select a solution, the CLI propagates the clustering error.
- Save the multiview spectrum as `automatic_K_eigenvalues.csv` alongside the AutoK summary and ranking.
- Remove the historical `scmetabasin.postreview` package and optional extra.

# 0.2.0 — optional K (2026-10-23)

- Omit CLI `--k` or Python `n_clusters` for experimental automatic K.
- Preserve the specified-K scientific pipeline and adjustable threshold/prevalence parameters.
- Bundle automatic screening, its worker and the pinned MIT skstab code; no prototype folder is required.
- Accept NPZ or an aligned directory of 2-D NPY representations, with optional cell IDs.
- Record requested, estimated, target and realized K; save the actual labels when consensus realizes fewer clusters.
- Report unsupported automatic runs explicitly without fabricating cell labels (CLI exit 3).
- Save automatic-screening evidence and output checksums.

## Verification scope

19 unit tests; fresh installed-wheel synthetic automatic/manual checks; directory/ID check;
exact real Enge K=6 manual-label regression. The known-K scientific body is AST-identical
to v0.1.1. These checks do not establish broad automatic-K biological performance.
Existing dependencies were reused; no global dependency update or upstream training.

v0.1.1 and historical experiment/manuscript files are retained unchanged.
# 0.3.0

- Add independent CPU five-view construction from aligned expression and embedding arrays.
- Accept explicit archived GAT parameters without an encoder or full checkpoint.
- Offer explicit seeded initialization for new configurations, with no silent replay claim.
- Add the `scmetabasin-build-fiveview` command and input/output parameter hashes.
- Preserve the existing clustering core, fixed-K rules and automatic-K implementation.

