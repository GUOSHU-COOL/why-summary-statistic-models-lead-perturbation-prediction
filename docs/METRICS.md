# Metric contract

All metrics are implemented in `src/vcc_core/metrics.py` with NumPy, SciPy, and the equations below. The 13 nonduplicate headline metrics combine six PIE definitions, five additional VCC-style definitions, and two DEG-weighted definitions. VCC Jaccard is omitted because it equals PIE significant Jaccard.

## PIE-style metrics

For each perturbation, the metric is computed over the curated gene axis and then averaged across perturbations.

| Name | Definition | Direction |
|---|---|---|
| `binary_auprc` | Average precision of `P(DE)` for true significant genes among tested genes; tied scores share one threshold. Rows with no positives or only positives score zero. | higher |
| `sig_jaccard` | Jaccard of predicted significant genes (`P(DE) ≥ 0.5`, tested) and true DE genes; the target gene leaves both sets. | higher |
| `direction_match` | Fraction of true DE genes whose predicted LFC is defined and has the truth's sign. | higher |
| `spearman_nsig` | Spearman correlation across perturbations between true and predicted significant-gene counts. | higher |
| `spearman_lfc` | Mean per-perturbation Spearman correlation of LFC over true DE genes, using average ranks. Undefined perturbation correlations are skipped. | higher |
| `discrimination_score_l1` | For each perturbation, compute nonnegative bulk effects, exclude the target gene, rank L1 distances of true bulk effects to the predicted effect, and average `1 - rank / n`. | higher |

`P(DE)` is set to zero where predicted LFC is NaN. A true DE gene means `FDR < 0.05`, tested, and finite true LFC. These edge policies follow the frozen PIE metric contract.

## Additional VCC-style metrics

The target gene is excluded. `lfc_nmae` uses perturbations with at least ten true DE genes. `fidelity_yield` is agreed nonzero true signs divided by the larger of counted predictions and true DE genes. `reach` orders true DE genes by predicted significance, probability, and absolute LFC, then records the deepest prefix with at least 90% sign agreement. `mse_delta_uncorrected` normalizes squared delta error by the squared true delta.

`pds_cosine` computes nonnegative bulk effects, drops every target gene appearing in the evaluated perturbation list, ranks cosine-distance matches with midranks for ties, and averages `1 - rank / n`.

## Weighted metrics

For each perturbation, let `z = isf(FDR / 2)` for tested genes, set untested genes and the target gene to zero, min–max scale `z` to `[0,1]`, square it, and normalize the result to sum to one. `wmse` is weighted squared delta error. `wr2_dctrl` is one minus weighted error divided by weighted variance around the perturbation's weighted truth mean. The headline mean uses perturbations with at least ten true DE genes after target exclusion.

## Shared and cell-line-specific evaluation

For target line `c` and perturbation `p`, let `y` be target truth and `m` the mean response of the same perturbation in the other three lines. The three summaries are:

- total Pearson: `corr(prediction, y)`;
- common Pearson: `corr(prediction, m)`;
- specific partial Pearson: Pearson correlation between the residuals of prediction and truth after ordinary least-squares regression on `m` with an intercept.

All calculations exclude the perturbed target gene and first average over perturbations in each fold. Four fold means are reported. The other-three-line-mean baseline has a constant residual after regression on `m`; its specific partial correlation is undefined.
