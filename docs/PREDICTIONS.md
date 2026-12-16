# Evaluating another shared/specific model

The shared/specific evaluator makes no model assumptions. Put one compressed NumPy file per fold in a directory. For example, for a model called `my_model`:

```text
predictions/my_model/hepg2.npz
predictions/my_model/jurkat.npz
predictions/my_model/k562.npz
predictions/my_model/rpe1.npz
```

Each file contains:

- `perturbations`: one-dimensional string array;
- `delta`: numeric array with shape `(n_perturbations, n_genes)` in the exact gene order from the PIE `preprocessed/meta.json` file.

Rows may be in any order and may include extra perturbations. Every canonical target test perturbation measurable in all four lines must be present, and every required prediction must be finite. Missing output axes are not silently zero-filled because that changes both correlation and variance.

Choose the setting to match what the model predicts, because the two sets are different perturbations and their scores are not comparable:

- `--setting unseen_ctx` — the seen-perturbation query of each fold (461/452/448/463 pairs). Use this for any model evaluated on the unseen-cell-line task; it is the set the published table is defined on, so only these numbers may be held against it.
- `--setting unseen_ctx_pert` — the unseen-perturbation query (177/186/190/175 pairs), the default for predictions, and where this package's own transfer model predicts. No published counterpart.

Run:

```bash
vcc-core shared-specific --data-dir .vcc_core/data --predictions predictions --model my_model --setting unseen_ctx --output-dir results
```

The output contains `per_pair.csv`, `per_fold.csv`, and `summary.json`. The transfer command writes this schema directly under `results/transfer/<target>/predictions.npz`; the default reproduction command scores it alongside the other-three-line baseline. These outputs demonstrate the generic evaluator. They are not a substitute for the published PIE, Rhaister-O, or TabICL prediction files, which are not included in the public PIE response datasets.
