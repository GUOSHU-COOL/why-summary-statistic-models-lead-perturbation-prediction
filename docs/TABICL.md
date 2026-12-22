# TabICL five-source adapter

This is the TabICL entry compared in the paper's Fig. 3e and Fig. 4d: our own five-source
adapter, not the TabICL pipeline of Palla et al. This page covers its reproduction: what it computes, how to run it, what it was
checked against, and which inputs you have to obtain yourself.

## What it does

TabICL is a frozen tabular foundation model. For each held-out cell line the adapter
builds one feature row per (cell line, perturbation) pair from **five knowledge sources**
(ESM2, STRING, DepMap gene effect, perturbation text, NCBI text; each standardised and
reduced to 128 principal components on training perturbations only), the **basal
expression** PCA of the training cell lines, and one **missing-source flag** per source.
The support set is the three other cell lines (`unseen_ctx/<fold>/train.json`).

The responses (log-fold-change, delta, −log10 p) are each projected onto 128 principal
components; one `TabICLRegressor` (8 ensemble members, seed 42) predicts each component;
predictions are projected back. Predicted p-values are BH-corrected per row and turned
into the probability `p_de = q0 / (q + q0)` with `q0 = nextafter(0.05, 0)`.
Three PIE settings are scored: `unseen_ctx` (held-out cell line, seen perturbations),
`unseen_pert`, `unseen_ctx_pert`.

Nothing is tuned on test data. Every scaler and PCA is fitted on training rows; the code
asserts that train and query rows are disjoint and the held-out line is absent from training.

| Piece | File |
|---|---|
| Hyper-parameters, pinned data/checkpoint revisions, seed | [`configs/tabicl/five_source.json`](../configs/tabicl/five_source.json) |
| Features, TabICL per-component fitting, prediction | [`src/vcc_tabicl/adapter.py`](../src/vcc_tabicl/adapter.py) |
| BH correction | [`src/vcc_tabicl/bh.py`](../src/vcc_tabicl/bh.py) |
| Scoring with this repo's PIE metrics | [`src/vcc_tabicl/score.py`](../src/vcc_tabicl/score.py) |
| Four-fold mean ± sample SD | [`src/vcc_tabicl/aggregate.py`](../src/vcc_tabicl/aggregate.py) |
| Reference outputs | [`expected_results/tabicl/`](../expected_results/tabicl/) |

## Environment

```bash
conda env create -f environment.yml          # Python 3.12; or: python -m pip install -r requirements-tabicl.txt && python -m pip install -e . --no-deps
conda activate vcc-tabicl
```

Versions are pinned in [`requirements-tabicl.txt`](../requirements-tabicl.txt). The
reference runs used one NVIDIA A800 80 GB with CUDA 12.8 wheels. The full four-fold run
issues 4 folds × 3 views × 128 regressors; each fold took about 1.5 hours there (recorded as `elapsed_seconds`). A GPU is required for
the adapter; scoring runs on a CPU.

## Inputs beyond the standard download

1. **TabICL checkpoint** (cited, not redistributed). We use the public file
   `tabicl-regressor-v2-20260212.ckpt` from <https://huggingface.co/jingang/TabICL>, with the `tabicl==2.2.0` package
   (Qu, Holzmüller, Le Morvan, Varoquaux; BSD-3-Clause). 114,324,594 bytes, SHA-256
   `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a` (identical to the hash Hugging Face lists for that file).
   Download it with
   ```bash
   python -c "from huggingface_hub import hf_hub_download as d; print(d('jingang/TabICL', 'tabicl-regressor-v2-20260212.ckpt', local_dir='data/checkpoints'))"
   ```
   The code refuses to run unless the SHA-256 matches, and auto-download is switched off, so a different checkpoint cannot be picked up silently.
2. **Raw DE p-values** `raw_pvalues_pie_20c9fae.npy` (5459 x 6642, float32). These are the `p_value` column of the public
   PIE files `de/{K562,RPE1,hepg2,jurkat}.parquet` (arcinstitute/PIE_replogle_nadig_essential, about 1.2 GB), arranged
   to match `preprocessed/lfc_true.npy`; the `preprocessed/` folder itself only ships FDRs. Rebuild it with
   ```bash
   python scripts/tabicl/download_data.py --with-de
   python scripts/tabicl/build_raw_pvalues.py
   ```
   The rebuilt file was compared with the matrix used for the reference runs and is **identical**
   (`numpy.array_equal`). It is used only for the `neglogp` view that yields the predicted DE probability.

## Run

```bash
python scripts/tabicl/download_data.py --with-de             # public inputs -> data/
python scripts/tabicl/build_raw_pvalues.py                  # raw p-values from the public de/*.parquet
scripts/tabicl/run_tabicl.sh data/checkpoints/tabicl-regressor-v2-20260212.ckpt data/raw_pvalues_pie_20c9fae.npy
python scripts/tabicl/compare_tabicl.py results/tabicl/four_fold_summary.json
```

Only one fold, or a quick smoke test (2 components, 1 ensemble member; minutes):

```bash
scripts/tabicl/run_tabicl.sh CKPT RAWP --folds hepg2 --components 2 --estimators 1
```

Runs are resumable: finished output components are cached as `.npy` files and reused.

Scoring a predictions file you already have:

```bash
python -m vcc_tabicl.score --responses data/responses/preprocessed \
    --predictions PATH/predictions.npz --output k562_scored.json
```

## Reference results (`unseen_ctx`, mean ± sample SD over four held-out lines)

| Metric | Value |
|---|---|
| binary_auprc | 0.225 ± 0.034 |
| sig_jaccard | 0.160 ± 0.016 |
| direction_match | 0.803 ± 0.014 |
| spearman_nsig | 0.711 ± 0.068 |
| spearman_lfc | 0.565 ± 0.038 |
| discrimination_score_l1 | 0.672 ± 0.069 |

All three settings and every per-fold value are in
[`expected_results/tabicl/four_fold_summary.csv`](../expected_results/tabicl/four_fold_summary.csv).
These are the paper's TabICL numbers for the `unseen_ctx` task. They are not the PIE paper's
published TabICL numbers: the adapter is our own re-implementation, not the published
tfm-perturbation benchmark. In the shared/specific decomposition (Fig. 3e) the same
predictions give total / shared / specific partial Pearson of 0.348 / 0.630 / 0.176.

## What was verified, and what was not

- **Scoring: exact.** `vcc_tabicl.score` was run on the four original prediction files; the 72
  per-fold metrics agree with the originals (scored by the PIE package) to **2.8e-8**.
  The reference JSONs in `expected_results/tabicl/per_fold/` are those re-scored values.
- **Adapter: checked on a small case, not end to end.** A 2-component, 1-member run of
  this code on the `hepg2` fold was compared with the earlier run of the original script. Rows are identical; predictions
  correlate at 0.999996 (mean absolute difference 3e-4 on LFC values spanning ±14.5, largest 0.05); two repeats of this code on the same GPU
  are bit-identical. The residual comes from the path/seed refactor and is not fully explained.
  The complete 4 × 128-component, 8-member run has **not** been repeated with this code, so
  `expected_results/tabicl/` are the original run's predictions, re-scored here.
- GPU inference is not bit-reproducible across hardware and CUDA versions;
  `compare_tabicl.py` therefore uses a 0.01 absolute tolerance.
