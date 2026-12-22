# Why Summary-Statistic-Based Models Lead in Perturbation Prediction? The Impact of Data Heterogeneity and Reliance on Cross-Context Similarity

Code to reproduce the key results of the paper. The data are the public PIE Replogle–Nadig response benchmark (four cell lines: HepG2, Jurkat, K562, RPE1); each cell line is held out in turn and predicted from the other three. Three analyses carry the paper's conclusions, and they differ in **what is held out**:

| # | Analysis | Held out | PIE split | Code | Details |
|---|---|---|---|---|---|
| 1 | **Shared / cell-line-specific decomposition** of responses and of any model's predictions | unseen cell line, **seen** perturbations | `unseen_ctx` | `src/vcc_core/shared_specific.py` | [METHOD](docs/METHOD.md), [PREDICTIONS](docs/PREDICTIONS.md) |
| 2 | **Eight-parameter response transfer** (seven similarity weights and one temperature) | unseen cell line, **unseen** perturbations | `unseen_ctx_pert` | `src/vcc_core/transfer.py` | [METHOD](docs/METHOD.md) |
| 3 | **TabICL five-source adapter**: a frozen tabular foundation model fed five knowledge sources plus basal expression | all three settings are scored; the headline numbers use `unseen_ctx` | `unseen_ctx`, `unseen_pert`, `unseen_ctx_pert` | `src/vcc_tabicl/` | [TABICL](docs/TABICL.md) |

The two settings select different perturbation sets, so their numbers are not comparable with each other
(see [METHOD](docs/METHOD.md)). Analyses 1 and 2 share the package `vcc_core`; analysis 3 is `vcc_tabicl` and needs a GPU.
All metrics come from one independent implementation of the PIE metrics ([METRICS](docs/METRICS.md)).

> **Paper:** *Why Summary-Statistic-Based Models Lead in Perturbation Prediction? The Impact of Data Heterogeneity and Reliance on Cross-Context Similarity.* Authors, venue and preprint link: *TODO*.

## Repository layout

| Path | Contents |
|---|---|
| `src/vcc_core/` | analyses 1–2: shared/specific evaluator, transfer model, metrics, data snapshot, CLI |
| `src/vcc_tabicl/` | analysis 3: adapter, scoring, aggregation |
| `configs/tabicl/` | TabICL hyper-parameters, pinned data revisions, seed |
| `src/vcc_core/configs/` | pinned data manifest and published reference values for analyses 1–2 |
| `data/` | downloaded inputs (git-ignored), see [data/README.md](data/README.md) |
| `scripts/` | `reproduce_private.py`, `compare_results.py`; `scripts/tabicl/` for analysis 3 |
| `expected_results/` | verified outputs: top level for analyses 1–2, `tabicl/` for analysis 3 |
| `docs/` | method, metrics, data, reproduction notes |
| `examples/`, `notebooks/`, `tests/` | minimal example, Colab notebooks, unit tests |
| `requirements-lock.txt`, `requirements-tabicl.txt`, `environment.yml`, `pyproject.toml` | pinned environments |
| `LICENSE`, `THIRD_PARTY_NOTICES.md`, `CHANGELOG.md` | license (MIT), third-party terms, change log |

## Environment

Analyses 1–2 (CPU, Python >= 3.10; reference platform CPython 3.12.3):

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-lock.txt && python -m pip install -e . --no-deps
```

Analysis 3 (Python 3.12, NVIDIA GPU, CUDA 12.8 wheels):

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
| Compact runtime snapshot (244 MB) | committed in four checksummed parts under `private_runtime/` | 1, 2 |
| TabICL checkpoint | [`jingang/TabICL`](https://huggingface.co/jingang/TabICL), file `tabicl-regressor-v2-20260212.ckpt`; SHA-256 checked at run time, not redistributed | 3 |
| HGNC gene families, STRING v12 edges | reduced tables in `src/vcc_core/assets/` with provenance beside them | 2 |

Download commands: [data/README.md](data/README.md). Pinned revisions: `src/vcc_core/configs/manifest.json` and `configs/tabicl/five_source.json`.

## Run and reproduce

### Experiment 1: unseen cell line, seen perturbations (shared / specific; CPU, about a minute)

```bash
python scripts/reproduce_private.py --experiment shared_specific
```

Output in `results/shared_specific/`; the check against the published row is `results/verification_shared_specific.json`.
The rows labelled `unseen_ctx` are the ones comparable with the paper. To score another model's predictions with this evaluator: [PREDICTIONS](docs/PREDICTIONS.md).

### Experiment 2: unseen cell line, unseen perturbations (eight-parameter transfer; CPU, a few minutes)

```bash
python scripts/reproduce_private.py --experiment transfer
```

Output in `results/transfer/` (parameters, 13 metrics per fold) and, for the same model scored by the shared/specific evaluator, `results/shared_specific/eight_parameter_transfer/`. Checks: `results/verification_transfer.json`.

### Experiment 3: TabICL (GPU, about 1.5 h per held-out line)

```bash
python scripts/tabicl/download_data.py --with-de
python scripts/tabicl/build_raw_pvalues.py
python -c "from huggingface_hub import hf_hub_download as d; d('jingang/TabICL', 'tabicl-regressor-v2-20260212.ckpt', local_dir='data/checkpoints')"
scripts/tabicl/run_tabicl.sh data/checkpoints/tabicl-regressor-v2-20260212.ckpt data/raw_pvalues_pie_20c9fae.npy
python scripts/tabicl/compare_tabicl.py results/tabicl/four_fold_summary.json
```

## Reproducibility

- Experiments 1–2 are deterministic: zero-initialised parameters, a hand-written Adam loop, no random numbers. Versions are pinned in `requirements-lock.txt`.
- Experiment 3 fixes the seed to 42 (`configs/tabicl/five_source.json`). GPU inference is not bit-reproducible across hardware, so `compare_tabicl.py` allows 0.01 per metric.
- What was and was not re-verified is stated in [REFERENCE_RESULTS](docs/REFERENCE_RESULTS.md) and [TABICL](docs/TABICL.md).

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

Code: MIT ([LICENSE](LICENSE)). Data, the PIE metric fixture and the TabICL checkpoint keep their own terms: [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md).
