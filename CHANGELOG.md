# Changelog

## Unreleased

### Changed

- Nothing in the repository is called "private" any more, which only ever misled a reader of
  a public repository: `private_runtime/` is `runtime_input/`, `scripts/reproduce_private.py`
  is `scripts/reproduce.py`, the working directory `.vcc_core_private/` is `.vcc_core_work/`,
  and the bundle and its parts are `vcc_core_runtime_bundle.zip*`. The bundle was rebuilt so
  that the file inside it is `README.txt`; every member's bytes, and the snapshot checksum
  `c93baaf0...`, are unchanged.
- `notebooks/VCC_Core_Private_Colab.ipynb` was removed. It described a Google Drive folder
  that only the authors can share, which is of no use to a reader; `VCC_Core_Quickstart.ipynb`
  is the Colab path. `scripts/build_private_colab.py` therefore became
  `scripts/build_runtime_parts.py` and now only rebuilds the committed parts.
- `pyproject.toml`: the distribution is `vcc-core` rather than the former repository name,
  with author and repository metadata; `LICENSE` names the copyright holder.

- The repository is now entirely in English: the Chinese run notes were removed (the README
  covers the same ground), and the Chinese progress messages of `reproduce.py` and
  both Colab notebooks were translated.
- The README is organised around the paper's claims: each experiment is listed with the
  figure it reproduces, followed by the values the reproduction lands on and their status.
- The quoted TabICL row of the shared/specific comparison is now the five-source adapter of
  this repository (0.348 / 0.630 / 0.176, Fig. 3e); the earlier single-source variant is not
  used in the paper and has been removed from `published_reference.json`. The quoted
  13-metric mean ranks are the paper's current ones (2.0 TabICL, 2.5 PIE, 2.6 transfer;
  first on 6, 4 and 2 metrics). The report's comparison table is now generated from that
  file instead of being hard-coded.

### Added

- `scripts/reproduce.py --experiment {shared_specific,transfer,report,all}`: the two analyses can be run and verified separately (per-experiment `verification_*.json`); the combined run is unchanged and still agrees with `expected_results/` (182 values within 1e-06).
- `src/vcc_tabicl/`, `configs/tabicl/`, `scripts/tabicl/`, `docs/TABICL.md`, `expected_results/tabicl/`: the five-source TabICL reproduction, scored with this repository's own PIE metrics (agrees with the original scoring to 2.8e-8).

### Fixed

- **The shared/specific decomposition ran on the wrong perturbation set.**
  `shared_perturbations()` built its set from the `unseen_ctx_pert` split (the
  unseen-perturbation task, 177/186/190/175 pairs per fold), while the published
  decomposition is defined on `unseen_ctx` (the seen-perturbation task) restricted to the
  perturbations measured in all four cell lines (461/452/448/463). The definitions were
  identical, so nothing failed — the other-three-line baseline simply came out at 0.31042
  instead of the published 0.32424, with nothing in the package saying so. The two
  settings are now named constants, the baseline defaults to the published one, and every
  output row records which set produced it.

- **The snapshot shipped only one of the two splits.** `pie_core_stats.npz` carried
  `unseen_ctx_pert` alone, so the split needed for the published decomposition was absent
  from the 286 MB bundle. Both splits are now stored. The snapshot is
  `pie_core_stats_v2.npz`: 244,163,214 bytes, 4,736 delta rows (was 4,655), sha256
  `c93baaf055952c950300a9ea362f9ca170db8fe3d0edbf5a1f5a196db4aafdcd`.

- **Two of the automatic checks could not fail.** "common Pearson is one" and "the
  specific partial correlation is undefined" hold by construction for a prediction that
  *is* the shared component, so they passed on the wrong perturbation set too. They are
  relabelled as evaluator invariants, and the suite now also checks the recomputed
  baseline total against the published 0.32423593197524836 (tolerance 1e-05, current
  residual 4.2e-08) and the four pair counts. 14 checks became 16.

- The runtime-input builder hard-coded the snapshot's size and checksum, which would
  have gone stale on any rebuild. Both are now read from the file.

### Added

- `expected_results/`: the outputs of a verified run, and `scripts/compare_results.py` to
  diff a fresh run against them value by value.
- `requirements-lock.txt`: the exact versions that produced those outputs.
- `docs/REPRODUCING.md`, and a `--setting` flag on `vcc-core shared-specific`.

### Unchanged

- The eight-parameter transfer model and its 13 metrics are untouched; the four-fold
  means moved by at most 7.5e-09, which is float32 noise from the reordered snapshot.
