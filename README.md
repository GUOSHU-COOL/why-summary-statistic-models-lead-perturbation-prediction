# VCC core reproduction

Code for three analyses on the PIE Replogle–Nadig response benchmark (four cell lines: HepG2, Jurkat, K562, RPE1):

| # | Analysis | Code | Details |
|---|---|---|---|
| 1 | **Eight-parameter response transfer**: predict a held-out cell line's perturbation responses from the other three with seven similarity weights and one temperature | `src/vcc_core/transfer.py` | [METHOD](docs/METHOD.md) |
| 2 | **Shared / cell-line-specific decomposition** of responses and of any model's predictions | `src/vcc_core/shared_specific.py` | [METHOD](docs/METHOD.md), [PREDICTIONS](docs/PREDICTIONS.md) |
| 3 | **TabICL five-source adapter**: a frozen tabular foundation model fed five knowledge sources plus basal expression | `src/vcc_tabicl/` | [TABICL](docs/TABICL.md) |

Analyses 1 and 2 share the package `vcc_core` and one command; analysis 3 is the package `vcc_tabicl` and needs a GPU.
Metrics for all three come from the same independent implementation of the PIE metrics ([METRICS](docs/METRICS.md)).

> **Paper:** *TODO: title, authors, venue/preprint link.*

## Repository layout

```text
README.md  LICENSE  CHANGELOG.md  THIRD_PARTY_NOTICES.md
pyproject.toml  requirements-lock.txt  requirements-tabicl.txt  environment.yml   # pinned environments
src/vcc_core/      analyses 1-2 (transfer model, shared/specific, metrics, snapshot, CLI)
src/vcc_tabicl/    analysis 3 (adapter, scoring, aggregation)
configs/tabicl/    hyper-parameters, pinned data revisions, seed
src/vcc_core/configs/   pinned data manifest and published reference values for analyses 1-2
data/              downloaded inputs (git-ignored); see data/README.md
scripts/           reproduce_private.py, compare_results.py; scripts/tabicl/ for analysis 3
examples/  notebooks/  tests/
expected_results/  verified outputs: top level = analyses 1-2, tabicl/ = analysis 3
docs/              method, metrics, data, reproduction notes
```

## Environment

Analyses 1-2 (CPU, Python >= 3.10; reference platform CPython 3.12.3):

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-lock.txt && python -m pip install -e . --no-deps
```

Analysis 3 (Python 3.12, NVIDIA GPU, CUDA 12.8 wheels):

```bash
conda env create -f environment.yml && conda activate vcc-tabicl
```

## Data

| Input | Source | Used by |
|---|---|---|
| Response tables, splits, knowledge sources | public Hugging Face datasets `arcinstitute/PIE_*`, revisions pinned in `src/vcc_core/configs/manifest.json` and `configs/tabicl/five_source.json` | all |
| Compact runtime snapshot (244 MB) | split into four parts under `private_runtime/`, checksummed | 1, 2 |
| Raw DE p-values | rebuilt from the public `de/*.parquet` by `scripts/tabicl/build_raw_pvalues.py` | 3 |
| TabICL checkpoint | cited: `jingang/TabICL`, `tabicl-regressor-v2-20260212.ckpt`, SHA-256 checked at run time | 3 |

Download commands: [data/README.md](data/README.md) and [DATA.md](docs/DATA.md).

## Run and reproduce

**Analyses 1 and 2** (minutes on a CPU, offline after installation; open `results/report.html` afterwards):

```bash
python scripts/reproduce_private.py
python scripts/compare_results.py        # diff against expected_results/
python -m pytest                         # unit tests
```

**Analysis 3** (about 1.5 GPU-hours per held-out line):

```bash
python scripts/tabicl/download_data.py --with-de
python scripts/tabicl/build_raw_pvalues.py
python -c "from huggingface_hub import hf_hub_download as d; d('jingang/TabICL', 'tabicl-regressor-v2-20260212.ckpt', local_dir='data/checkpoints')"
scripts/tabicl/run_tabicl.sh data/checkpoints/tabicl-regressor-v2-20260212.ckpt data/raw_pvalues_pie_20c9fae.npy
python scripts/tabicl/compare_tabicl.py results/tabicl/four_fold_summary.json
```

Scoring another model's predictions with the same evaluator: [PREDICTIONS](docs/PREDICTIONS.md).

## Reproducibility

- Analyses 1-2 are deterministic: zero-initialised parameters, a hand-written Adam loop, no random numbers. Versions pinned in `requirements-lock.txt`.
- Analysis 3 fixes the seed to 42 everywhere (`configs/tabicl/five_source.json`). GPU inference is not bit-reproducible across hardware, so `compare_tabicl.py` allows 0.01 per metric.
- What was and was not re-verified for each analysis is stated in [REFERENCE_RESULTS](docs/REFERENCE_RESULTS.md) and [TABICL](docs/TABICL.md).

## Citation

```bibtex
@misc{TODO_vcc_core_repro,
  title  = {TODO},
  author = {TODO},
  year   = {2026},
  url    = {https://github.com/GUOSHU-COOL/vcc-core-repro}
}
```

## License

Code: MIT ([LICENSE](LICENSE)). Data, the PIE metric fixture and the TabICL checkpoint keep their own terms: [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES.md).
