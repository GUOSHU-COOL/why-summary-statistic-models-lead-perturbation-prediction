# VCC core reproduction report

This report contains values computed in this run. The PIE/Rhaister/TabICL comparison table below is published context and is not recomputed by this command.

Automatic verification: **pass** (16/16 checks). Details are in `verification.json`.

## Eight-parameter response transfer

Each fold fits seven similarity weights and one temperature on donor training genes only. Target labels are read after prediction to compute metrics.

| Target | Donor | binary_auprc | sig_jaccard | direction_match | spearman_nsig | spearman_lfc | discrimination_score_l1 | lfc_nmae | fidelity_yield | reach | mse_delta_uncorrected | pds_cosine | wmse | wr2_dctrl |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hepg2 | rpe1 | 0.2466 | 0.1063 | 0.7110 | 0.6104 | 0.4942 | 0.5758 | 0.8099 | 0.4194 | 0.4576 | 1.3511 | 0.5522 | 0.0655 | 0.2457 |
| jurkat | k562 | 0.2217 | 0.1066 | 0.6971 | 0.4400 | 0.3442 | 0.5381 | 0.8910 | 0.1315 | 0.3440 | 0.9627 | 0.5988 | 0.1080 | -0.0069 |
| k562 | jurkat | 0.2024 | 0.1186 | 0.6973 | 0.4849 | 0.3040 | 0.5429 | 0.8616 | 0.1482 | 0.2977 | 1.1437 | 0.6011 | 0.0705 | 0.1124 |
| rpe1 | hepg2 | 0.3368 | 0.0784 | 0.7427 | 0.4650 | 0.5309 | 0.5175 | 0.8384 | 0.0873 | 0.4502 | 0.9796 | 0.5359 | 0.1397 | 0.1038 |

Learned parameters are saved in `learned_parameters.csv` and `transfer/summary.json`.

## Shared and cell-line-specific responses

The common response is the mean delta in the other three lines. Specificity is the partial Pearson correlation with truth given this common response.

**Published perturbation set** (`unseen_ctx`: the seen-perturbation query of each fold, restricted to the perturbations measured in all four lines). This is the set the published figure is defined on, and the row below is recomputed from the data rather than quoted.

| Model | Pairs per fold | Total Pearson | Common Pearson | Specific partial Pearson | Published total |
|---|---|---:|---:|---:|---:|
| Other-three-line mean | 461/452/448/463 | 0.3242 | 1.000 | undefined | 0.3242 |

**Transfer perturbation set** (`unseen_ctx_pert`: the unseen-perturbation query of each fold, where this package's transfer model predicts). The published figure has no row on this set, so the numbers below are internally comparable only and must not be read against the published values.

| Model | Pairs per fold | Total Pearson | Common Pearson | Specific partial Pearson | Published total |
|---|---|---:|---:|---:|---:|
| Other-three-line mean | 177/186/190/175 | 0.3104 | 1.000 | undefined | n/a |
| Eight-parameter transfer | 177/186/190/175 | 0.2968 | 0.417 | 0.178 | n/a |

Published comparison values on the published set (four-fold means; not recomputed here, because they need the competitors' prediction files):

| Published model | Total | Common | Specific partial |
|---|---:|---:|---:|
| PIE | 0.315 | 0.531 | 0.155 |
| Rhaister-O | 0.315 | 0.951 | 0.027 |
| TabICL five source | 0.348 | 0.630 | 0.176 |

To recompute another model, provide four `<target>.npz` files containing `perturbations` and a full-gene-axis `delta` array; see docs/PREDICTIONS.md.
