# Why Summary-Statistic-Based Models Lead in Perturbation Prediction? The Impact of Data Heterogeneity and Reliance on Cross-Context Similarity

Code for the analyses behind the paper's central claim: current perturbation-prediction
models score well largely because perturbation responses are **transferable** — across
cellular contexts and across similar perturbations — and not because they capture
cell-line-specific biology.

This repository reproduces the two analyses that carry that claim, plus the model adapter
they both compare against. Each analysis holds out one of the four PIE Replogle–Nadig cell
lines (HepG2, Jurkat, K562, RPE1) in turn and predicts it from the other three; they differ
in **what else is held out**.

| Claim in the paper | Figure | What you run here |
|---|---|---|
| Models reproduce the response **shared** across cell lines far better than the cell-line-specific residual; only TabICL and model averages exceed the other-three-line baseline, and only within fold-to-fold variation. | Fig. 3e | **Experiment 1** — shared / cell-line-specific decomposition, unseen cell line with **seen** perturbations (`unseen_ctx`) |
| Transferring measured responses from similar perturbations — seven off-the-shelf similarity priors, **eight** fitted scalars, no model of the cell — matches PIE and TabICL across 13 metrics. | Fig. 4c, d | **Experiment 2** — eight-parameter response transfer, unseen cell line with **unseen** perturbations (`unseen_ctx_pert`) |
| The TabICL entry compared in both analyses: a frozen tabular foundation model fed five knowledge sources and basal expression, in context. | Fig. 3e, 4d | **Experiment 3** — the five-source TabICL adapter (GPU) |

**Scope.** The platform-heterogeneity analyses of Figs 1–2 (eight CRISPRi datasets, raw
counts, model retraining) are not in this repository; it covers the four-cell-line
prediction analyses only. Experiments 1 and 2 are the package `vcc_core` and run on a CPU
in minutes; experiment 3 is `vcc_tabicl` and needs a GPU. All metrics come from one
independent implementation of the PIE metrics ([METRICS](docs/METRICS.md)).

> **Paper:** *Why Summary-Statistic-Based Models Lead in Perturbation Prediction? The
> Impact of Data Heterogeneity and Reliance on Cross-Context Similarity.* Authors, venue
> and preprint link: *TODO*.

## What the reproduction lands on

| Quantity | Value here | Status |
|---|---|---|
| Other-three-line baseline, total Pearson (Fig. 3e, `unseen_ctx`) | **0.32424** | recomputed from data; agrees with the published `0.32423593197524836` to 4.2e-08, and the run fails if it drifts |
| Perturbations scored per fold (`unseen_ctx`) | **461 / 452 / 448 / 463** | checked automatically |
| Eight-parameter transfer, Spearman LFC per fold (Fig. 4d, `unseen_ctx_pert`) | **0.494 / 0.344 / 0.304 / 0.531** | recomputed; checked against the published three-decimal anchors |
| Eight-parameter transfer, 13 metrics and the 8 learned scalars | `expected_results/` | recomputed, deterministic |
| Five-source TabICL, `unseen_ctx` AUPRC / Spearman LFC | **0.225 ± 0.034 / 0.565 ± 0.038** | predictions re-scored here; the full GPU run is not re-executed ([TABICL](docs/TABICL.md)) |
| PIE, Rhaister-O and TabICL rows of Fig. 3e | quoted | their prediction files are not public; supply them and the evaluator recomputes them ([PREDICTIONS](docs/PREDICTIONS.md)) |

The two settings select **different perturbation sets**, so their numbers are not
comparable with each other: the same baseline scores 0.32424 on `unseen_ctx` and 0.31042
on `unseen_ctx_pert`. Every output row records which set produced it. See
[METHOD](docs/METHOD.md) and [REFERENCE_RESULTS](docs/REFERENCE_RESULTS.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/vcc_core/` | experiments 1–2: shared/specific evaluator, transfer model, metrics, data snapshot, CLI |
| `src/vcc_tabicl/` | experiment 3: adapter, scoring, aggregation |
| `configs/tabicl/` | TabICL hyper-parameters, pinned data revisions, seed |
| `src/vcc_core/configs/` | pinned data manifest and published reference values for experiments 1–2 |
| `runtime_input/` | the input of experiments 1–2, committed: one 275 MB bundle in four checksummed parts; nothing to download |
| `data/` | inputs downloaded for experiment 3 (git-ignored), see [data/README.md](data/README.md) |
| `scripts/` | `reproduce.py`, `compare_results.py`; `scripts/tabicl/` for experiment 3 |
| `expected_results/` | verified outputs: top level for experiments 1–2, `tabicl/` for experiment 3 |
| `docs/` | method, metrics, data, reproduction notes |
| `examples/`, `notebooks/`, `tests/` | minimal example, Colab notebook, unit tests |
| `requirements-lock.txt`, `requirements-tabicl.txt`, `environment.yml`, `pyproject.toml` | pinned environments |
| `LICENSE`, `THIRD_PARTY_NOTICES.md`, `CHANGELOG.md` | license (MIT), third-party terms, change log |

## Environment

Experiments 1–2 (CPU, Python >= 3.10; reference platform CPython 3.12.3):

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-lock.txt && python -m pip install -e . --no-deps
```

Experiment 3 (Python 3.12, NVIDIA GPU, CUDA 12.8 wheels):

```bash
conda env create -f environment.yml && conda activate vcc-tabicl
```

## Data and where it comes from

| Input | Source | Used by |
|---|---|---|
| Response tables | [`arcinstitute/PIE_replogle_nadig_essential`](https://huggingface.co/datasets/arcinstitute/PIE_replogle_nadig_essential) (Hugging Face) | 1, 2, 3 |
| Train/test splits | [`arcinstitute/PIE_splits`](https://huggingface.co/datasets/arcinstitute/PIE_splits) | 1, 2, 3 |
| Knowledge sources (ESM2, STRING, DepMap, NCBI text, perturbation text) | [`arcinstitute/PIE_sources`](https://huggingface.co/datasets/arcinstitute/PIE_sources) | 2, 3 |
| Raw DE p-values | the `de/*.parquet` files of the response dataset above, rearranged by `scripts/tabicl/build_raw_pvalues.py` | 3 |
| Compact runtime snapshot (244 MB) | committed in four checksummed parts under `runtime_input/` | 1, 2 |
| TabICL checkpoint | [`jingang/TabICL`](https://huggingface.co/jingang/TabICL), file `tabicl-regressor-v2-20260212.ckpt`; SHA-256 checked at run time, not redistributed | 3 |
| HGNC gene families, STRING v12 edges | reduced tables in `src/vcc_core/assets/` with provenance beside them | 2 |

Download commands: [data/README.md](data/README.md). Pinned revisions:
`src/vcc_core/configs/manifest.json` and `configs/tabicl/five_source.json`. Only the three
download commands below reach the network; every analysis step is offline.

## Run and reproduce

### Experiment 1 — unseen cell line, seen perturbations (Fig. 3e; CPU, about a minute)

```bash
python scripts/reproduce.py --experiment shared_specific
```

Results in `results/shared_specific/`, checks in `results/verification_shared_specific.json`.
The rows labelled `unseen_ctx` are the ones comparable with the paper. To put another
model's predictions through the same evaluator: [PREDICTIONS](docs/PREDICTIONS.md).

### Experiment 2 — unseen cell line, unseen perturbations (Fig. 4c, d; CPU, a few minutes)

```bash
python scripts/reproduce.py --experiment transfer
```

Results in `results/transfer/` (the eight learned scalars, 13 metrics per fold) and, for the
same model scored by the shared/specific evaluator,
`results/shared_specific/eight_parameter_transfer/`. Checks: `results/verification_transfer.json`.

### Experiment 3 — five-source TabICL (Fig. 3e, 4d; GPU, about 1.5 h per held-out line)

```bash
python scripts/tabicl/download_data.py --with-de
python scripts/tabicl/build_raw_pvalues.py
python -c "from huggingface_hub import hf_hub_download as d; d('jingang/TabICL', 'tabicl-regressor-v2-20260212.ckpt', local_dir='data/checkpoints')"
scripts/tabicl/run_tabicl.sh data/checkpoints/tabicl-regressor-v2-20260212.ckpt data/raw_pvalues_pie_20c9fae.npy
python scripts/tabicl/compare_tabicl.py results/tabicl/four_fold_summary.json
```

One fold only, or a minutes-long smoke test, in [TABICL](docs/TABICL.md).

### Checking a run against ours

```bash
python scripts/compare_results.py   # every learned scalar, metric and check, tolerance 1e-06
python -m pytest
```

## Reproducibility

- Experiments 1–2 are deterministic: parameters start at zero, the Adam loop is written out
  by hand, no random number is drawn. Versions are pinned in `requirements-lock.txt`.
- Experiment 3 fixes the seed to 42 (`configs/tabicl/five_source.json`). GPU inference is
  not bit-reproducible across hardware, so `compare_tabicl.py` allows 0.01 per metric.
- What was and was not re-verified: [REFERENCE_RESULTS](docs/REFERENCE_RESULTS.md) and
  [TABICL](docs/TABICL.md).

## Citation

```bibtex
@misc{summary_statistic_models_perturbation,
  title  = {Why Summary-Statistic-Based Models Lead in Perturbation Prediction? The Impact of Data Heterogeneity and Reliance on Cross-Context Similarity},
  author = {TODO},
  year   = {2026},
  url    = {https://github.com/GUOSHU-COOL/why-summary-statistic-models-lead-perturbation-prediction}
}
```

## License

Code: MIT ([LICENSE](LICENSE)). Data, the PIE metric fixture and the TabICL checkpoint keep
their own terms: [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md).
