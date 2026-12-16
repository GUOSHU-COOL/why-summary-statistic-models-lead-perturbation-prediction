# The eight-parameter transfer model

For each target cell line, the four public folds use `replogle_wdataset/unseen_ctx_pert/<target>` from the pinned PIE split repository. The donor is chosen only from control expression: maximize the Pearson correlation of `log1p(control mean)` with the target. The canonical donor pairs are HepG2 ← RPE1, Jurkat ← K562, K562 ← Jurkat, and RPE1 ← HepG2.

For target queries and donor training genes, construct seven pairwise similarity matrices: cosine similarity after source-specific centering for ESM2, STRING embeddings, DepMap gene effect, NCBI text, and perturbation text; HGNC gene-family Jaccard similarity; and the STRING network edge score divided by 1000. A missing embedding has cosine similarity zero to every gene. Family intersections and the undirected maximum network score follow the original construction.

The model is

$$
w_k = \operatorname{softmax}(a_k), \qquad q_{ij} = \operatorname{softmax}_j\left(\frac{\sum_k w_k S_{kij}}{\tau}\right), \qquad \hat y_i = \sum_j q_{ij} y_j.
$$

There are seven `a_k` logits and one temperature `tau`: eight learned scalars. During fitting, predictions and responses are donor training data only. For donor gene `i`, its exact self pair is removed before the neighbour softmax. Initialize all logits to zero and `log(tau)` at 0.05, then minimize `1 - mean Pearson(predicted row, true row)` for 400 Adam steps with learning rate 0.05. The command uses seed 0. Note that the eight independently stored scalars are seven softmax-normalized weights plus `tau`; the seven weights sum to one.

Target prediction reuses these eight values without refitting. LFC predictions average donor LFC values only where LFC is observable and renormalize by the observed weights. Delta predictions average `nan_to_num(delta)`. `P(DE)` averages the donor indicator `FDR < 0.05 and tested`. The target gene is excluded inside every metric. Target labels are loaded only after predictions are saved in memory.

The implementation lives in `src/vcc_core/transfer.py`. It uses NumPy float32 matrix products and writes the reverse-mode derivative of the correlation objective explicitly, so the result does not depend on an autodiff library. The default command uses the compact, pinned prior vectors under `assets/priors/`; `vcc-core build-priors` documents and rebuilds that derivative from `arcinstitute/PIE_sources`.

# The shared and cell-line-specific decomposition

This analysis runs on a **different perturbation set from the transfer model**, and the
distinction decides whether a number can be compared with the paper.

For target line `c` and perturbation `p`, `common` is the mean delta response of `p` in the
other three lines and `specific` is what is left of the target response after removing it.
A prediction is scored on three quantities, all computed across genes for one fixed `(c, p)`
pair with the perturbed target gene excluded, and then averaged over perturbations within a
fold and over the four folds:

- **total** — Pearson correlation between prediction and target truth;
- **common** — Pearson correlation between prediction and the other-three-line mean;
- **specific** — partial Pearson correlation between prediction and truth given the
  other-three-line mean, that is the correlation of the two residuals after both are
  regressed on it. It is reported as undefined when the prediction's residual carries no
  variance, which is exactly the case for the other-three-line mean itself.

The published figure is defined on `replogle_wdataset/unseen_ctx/<target>`, the
**seen-perturbation / unseen-cell-line** task, restricted to the perturbations measured in
all four cell lines: 461, 452, 448 and 463 pairs for HepG2, Jurkat, K562 and RPE1. This is
the default of `vcc-core shared-specific`, and the other-three-line mean computed on it
reproduces the published total of 0.32424 (see `docs/REFERENCE_RESULTS.md`); the automatic
verification fails if either the value or the four pair counts drift.

The eight-parameter transfer model predicts **unseen** perturbations, so it has no
predictions on that set at all. Its shared/specific row is therefore computed on
`unseen_ctx_pert` (177, 186, 190 and 175 pairs), together with the other-three-line mean on
the same set so that the two are comparable. Those numbers have no published counterpart and
must not be read against the published table: scoring the identical definition on
`unseen_ctx_pert` moves the baseline total from 0.32424 to 0.31042.

The implementation lives in `src/vcc_core/shared_specific.py`, where the two settings are
named `PUBLISHED_SETTING` and `TRANSFER_SETTING`. Every summary JSON, the summary CSV and
the report record which one produced each row.

For reading rather than running, `examples/shared_specific_minimal.py` contains the same
definition with the file handling stripped away: three short functions, then the same
computation applied to one fold of real data, printing a per-fold total that matches
`expected_results/shared_specific/baseline_other3_mean.per_fold.csv`. Its synthetic
fallback also shows why the specific score has to be a partial correlation — a prediction
correlated with nothing scores near zero there, where
`pearson(prediction - common, truth - common)` would reward it.
