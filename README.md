# VCC core reproduction

Recomputes, from pinned public data, the two core results of the cross-cell-line
perturbation-response study:

1. the **eight-parameter similarity transfer model** — seven similarity weights and one
   temperature, fitted on donor cell lines only — and the 13 metrics it is scored on;
2. the **shared versus cell-line-specific decomposition** of the perturbation response,
   as a model-independent scorer.

Nothing here is copied from the paper into a computed row. Two published values are
recomputed end to end and checked automatically on every run:

| Published value | Recomputed | Residual |
|---|---|---|
| Transfer Spearman LFC, per fold: 0.494 / 0.344 / 0.304 / 0.531 | yes | within the published three decimals |
| Other-three-line shared/specific total: 0.32423593197524836 | yes | 4.2e-08 |

Everything else taken from the paper — the competing models' rows and the cross-model
ranks — is displayed as quoted reference, because reproducing it needs those models'
prediction files. [REFERENCE_RESULTS.md](docs/REFERENCE_RESULTS.md) states which is which.

## Quickstart

```bash
python -m pip install -e .
python scripts/reproduce_private.py   # runs offline from the committed input
python scripts/compare_results.py     # diffs your run against ours, value by value
```

A full guide is in [docs/REPRODUCING.md](docs/REPRODUCING.md); the documentation index is
[docs/README.md](docs/README.md).

## Repository map

```text
src/vcc_core/        the implementation, importable on its own
  transfer.py          the eight-parameter model: similarities, the explicit gradient, Adam
  shared_specific.py   the shared/specific decomposition and its model-independent scorer
  metrics.py           the 13 metrics and their edge cases
  snapshot.py          building, downloading and verifying the compact statistics snapshot
  verification.py      the automatic checks that make a run fail loudly
  assets/, configs/    pinned priors, dataset revisions, transcribed published values
scripts/             reproduce_private.py, build_private_colab.py, compare_results.py
examples/            the shared/specific decomposition written out to be read
private_runtime/     the runtime input, split into GitHub-sized parts, with checksums
expected_results/    the outputs of a verified run, for comparison only — never an input
docs/                data, method, metrics, reproduction and reference-value documents
tests/               unit tests and a frozen upstream metric oracle
notebooks/           the private Colab notebook and a quickstart
```

Generated directories — `results/`, `work/`, `dist/`, `.vcc_core*/` — are all ignored.

## Private GitHub clone: recommended

Collaborators who can access the private GitHub repository need only clone it and run one script:

```bash
git clone git@github.com:GUOSHU-COOL/vcc-core-repro.git
cd vcc-core-repro
python -m pip install -e .
python scripts/reproduce_private.py
```

`reproduce_private.py` derives every project path from its own location, so it also works when called by absolute path from another working directory. It finds the committed inputs under `private_runtime/`, verifies each piece and the complete SHA-256, restores the compact PIE snapshot, refits all four folds, recalculates all metrics, and writes `results/report.html`. It does not use the network after dependencies have been installed.

The Git repository stores the 288,455,427-byte runtime input as four ordinary files in `private_runtime/`, three of about 91 MiB and a short tail. This stays below GitHub's 100 MiB file limit and requires neither Git LFS nor a public repository. `private_runtime/manifest.json` records the checksums of the pieces and of the reassembled file. The extracted working inputs live in ignored `.vcc_core_private/`; outputs live in ignored `results/`.

The code remains in `src/vcc_core/` so it is readable and independently importable. The data pieces and script are committed together in the same private repository, and no secret or GitHub token appears in any file.

## Private Colab without cloning GitHub

For collaborators using the private Google Drive, use `notebooks/VCC_Core_Private_Colab.ipynb` with `dist/private/vcc_core_private_bundle.zip`. The notebook embeds the complete implementation in its code cells and reads the input bundle from a private Drive folder. It does not clone this repository, requires no GitHub token, and does not download data from the internet during a run.

Put the notebook and bundle in a private folder such as `My Drive/VCC/`, then share the notebook and that folder with the invited collaborators. The notebook finds `My Drive/VCC/vcc_core_private_bundle.zip` automatically. If the bundle is absent, it offers a one-time upload and copies it to the Drive folder when that folder is writable. The bundle is 286,468,238 bytes with SHA-256 `fd7a26448089592f5904b734a71a2af6ae1bc5f1f0caf109a0582721ded46072`; the notebook verifies this hash before extraction.

Rebuild the private notebook, Drive bundle, and repository pieces together with:

```bash
python scripts/build_private_colab.py
```

The older GitHub quickstart notebook remains a template for a later public release.

## Public-release quickstart

[![Open the quickstart in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GUOSHU-COOL/vcc-core-repro/blob/main/notebooks/VCC_Core_Quickstart.ipynb)

This repository reproduces the two core analyses in the first public VCC release:

1. the **eight-parameter response-transfer model**, including donor selection, learned weights, predictions, and 13 metrics; and
2. **shared and cell-line-specific response evaluation**, implemented as a model-independent scorer.

The computation runs as a normal Python command. The [Colab notebook](notebooks/VCC_Core_Quickstart.ipynb) is a thin front end that installs the package, runs that command, and displays its tables and figure.

## One command

Python 3.10 or newer is required. A clean environment takes only NumPy, SciPy, pandas, matplotlib, requests, and Hugging Face Hub; no model-training framework is needed.

```bash
python -m pip install .
vcc-core reproduce --data-dir .vcc_core/data --output-dir results
```

The command downloads one checksum-pinned PIE statistics snapshot, fits all four transfer folds, writes predictions and metrics, runs the shared/specific evaluator, checks asset hashes, and creates `results/report.html`. The compact prior vectors needed by the model ship with the package, so the quick path does not download PIE's 43 GB raw NCBI matrix. The snapshot is a GitHub Release attachment named `pie_core_stats_v2.npz` (242 MB). If that attachment is temporarily unavailable, the command falls back to the same pinned official PIE files on Hugging Face.

In the supplied Colab notebook the same steps are one code cell. The notebook does not contain a second implementation.

## What is reproduced

The four folds are HepG2 ← RPE1, Jurkat ← K562, K562 ← Jurkat, and RPE1 ← HepG2. The donor is selected from control expression without looking at target perturbation labels. Within the donor training genes, the model learns seven similarity weights and one softmax temperature:

```text
w_k = softmax(a_k)                                      seven weights
q_ij = softmax_j(sum_k w_k S_kij / tau)                one temperature
yhat_i = sum_j q_ij y_j
```

The five embedding sources come from PIE: ESM2, STRING, DepMap gene effect, NCBI text, and perturbation text. HGNC family Jaccard and STRING network similarity complete the seven sources. Fitting uses donor leave-one-out Pearson correlation for 400 Adam steps. The eight learned values are then frozen and applied to the target line. Target labels enter only after prediction, when the 13 metrics are calculated. The complete equations and topic split are in [METHOD.md](docs/METHOD.md).

The metric implementation starts in `src/vcc_core/metrics.py`. It contains the six PIE metrics, five additional nonduplicate VCC-style metrics, two DEG-weighted metrics, and their edge cases. [METRICS.md](docs/METRICS.md) defines every score. A checked-in fixture from the upstream PIE scorer verifies the five PIE consistency metrics on all-positive, no-positive, constant, infinite, NaN, tied, and target-only cases.

For shared/specific analysis, the truth and prediction for a target perturbation are evaluated against the mean response of that perturbation in the other three lines. Total Pearson measures recovery of the target response, common Pearson measures agreement with the shared response, and the specific score is the partial Pearson correlation after regressing both prediction and truth on the common response. The perturbed target gene is excluded. The other-three-line mean is included as a baseline; its specific correlation is reported as undefined because its residual is constant.

Which perturbations are scored matters as much as the definition. The published decomposition is defined on the `unseen_ctx` (seen-perturbation) query of each fold restricted to the perturbations measured in all four lines — 461/452/448/463 pairs — and the other-three-line mean computed there reproduces the published total of 0.32424 to 4.2e-08. The eight-parameter transfer model predicts unseen perturbations and so has no predictions on that set; its row is computed on `unseen_ctx_pert` (177/186/190/175 pairs) alongside the same baseline, and has no published counterpart. Every output row carries its `setting`; see [METHOD.md](docs/METHOD.md).

## What the default checks against

The default run recomputes the transfer model's results from public data and recomputes the shared/specific decomposition, baseline, and transfer predictions. The published PIE, Rhaister-O, and TabICL predictions are not present in the public PIE response folders, so their headline scores are displayed separately as **published reference values**. The original figures' cross-model ranks are handled the same way. They are never copied into a computed row or used as optimization targets.

To recompute another model's shared/specific scores, provide four prediction files following [PREDICTIONS.md](docs/PREDICTIONS.md):

```bash
vcc-core shared-specific \
  --data-dir .vcc_core/data \
  --predictions predictions/my_model \
  --model my_model \
  --output-dir results
```

The original numerical result anchors and their scope are recorded in [REFERENCE_RESULTS.md](docs/REFERENCE_RESULTS.md).

## Outputs

`results/` contains:

- `report.html` and `report.md`: results computed in this run, with published reference values labeled separately;
- `transfer/summary.json`: donor-selection correlations, all eight learned parameters, per-fold results, and mean metrics;
- `transfer/<target>/predictions.npz`: `lfc`, `delta`, and `prob` aligned to that fold's listed target test genes;
- `transfer/metrics_by_target.csv`: the 13 metrics for each target;
- `shared_specific/<model>/summary.json`, `per_fold.csv`, and `per_pair.csv`: generic shared/specific scoring;
- `learned_weights.png`: the seven weights and four target folds;
- `verification.json`: automatic checks for the four transfer anchors, the published shared/specific baseline value and its four pair counts, donor choice, parameter count, and evaluator invariants;
- `run_manifest.json`: pinned dataset revisions and SHA-256 hashes of the package assets used.

Each result file records the data and package files used in `run_manifest.json`.

## Data

All source inputs are public and ungated on Hugging Face. The repository pins exact commits for `arcinstitute/PIE_replogle_nadig_essential`, `arcinstitute/PIE_splits`, and `arcinstitute/PIE_sources` in `src/vcc_core/configs/manifest.json`; details are in [DATA.md](docs/DATA.md).

The default response input is the release attachment `pie_core_stats_v2.npz`. It contains every response row read by the canonical four folds and the full 6,642-gene response axis. It stores 4,057 primary transfer rows and 598 additional delta rows needed for the other-three-line shared response, for 4,655 rows in total. The full PIE preprocessed directory is about 588 MB; the pinned snapshot is 242,176,351 bytes with SHA-256 `06d3a23eddf509a6637e6a90916980058f51435a7a17e98e49a6558ed370de63`. It is a compact input table, not a table of precomputed answers.

To rebuild the attachment from full official data and confirm it:

```bash
vcc-core download --full-pie --data-dir work/full-pie
vcc-core build-snapshot --source-data-dir work/full-pie --output dist/release/pie_core_stats_v2.npz
```

The rebuild uses fixed ZIP metadata and produces the same checksum with the tested Python/NumPy/zlib build.

PIE's NCBI source matrix is about 41 GiB. The response vocabulary needs about 11% of its rows, about 4.9 GiB of selected bytes. The release therefore includes compact per-gene means, generated by `vcc-core build-priors`. The command reads metadata first, requests only the needed byte ranges with retries, and records coverage in `src/vcc_core/assets/priors/PROVENANCE.md`. It recreates the derived vectors from the pinned official source; response labels are never downloaded into the compact prior file.

## Separate entry points

```bash
vcc-core download --data-dir .vcc_core/data
vcc-core download --full-pie --data-dir work/full-pie
vcc-core build-snapshot --source-data-dir work/full-pie --output dist/release/pie_core_stats_v2.npz
vcc-core transfer --data-dir .vcc_core/data --output-dir results --steps 400
vcc-core shared-specific --data-dir .vcc_core/data --output-dir results/shared_specific
vcc-core build-priors --data-dir .vcc_core/data
vcc-core reproduce --data-dir .vcc_core/data --output-dir results
```

`transfer` and `shared-specific` can be run independently after `download`. Both write machine-readable arrays, summaries, and per-target tables so other projects can import the outputs without parsing plots or prose.

## Reproducibility checks

```bash
python -m pip install -e '.[dev]'
python -m pytest
```

The tests check the PIE metric contract against a frozen upstream oracle, tied ranks and metric direction, the exact eight-parameter gradient against finite differences, probability normalization, shared/specific partial correlation and its undefined baseline case, and release asset integrity.

## Repository layout

```text
src/vcc_core/
  transfer.py          eight-parameter fit, prediction, and target scoring
  metrics.py           independent PIE, VCC-style, weighted, and rank implementations
  shared_specific.py   generic shared/specific evaluator and decomposition
  data.py              pinned downloader and compact-prior builder
  reporting.py         tables, figure, report
  cli.py               vcc-core commands
  assets/              compact priors, STRING edges, reduced HGNC families
  configs/             pinned manifest and published reference values
docs/                  methods, metric contract, prediction schema, data provenance
notebooks/             Colab front end
tests/                 unit and upstream-oracle checks
```
