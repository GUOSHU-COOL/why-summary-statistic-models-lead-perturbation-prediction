# Reference run

These are the outputs of a verified run of this package, committed so that anyone can
tell whether their own run produced the same numbers. **Nothing here is an input.** No
code in `src/vcc_core/` reads this directory; the pipeline cannot be tuned towards it.

Compare a fresh run against it with:

```bash
python scripts/compare_results.py
```

The script checks every learned scalar, all 13 metrics per fold and in the four-fold
mean, every shared/specific row keyed by model *and* perturbation set, and the state of
every automatic check. It exits non-zero on the first disagreement beyond the tolerance
(1e-06 by default) and names the value that moved.

| File | What it holds |
|---|---|
| `verification.json` | the 16 automatic checks, including the published anchors and their residuals |
| `transfer_metrics_by_target.csv` | the 13 metrics for each of the four folds |
| `transfer_mean_metrics.json` | the four-fold mean of those 13 metrics — the row that corresponds to the published table |
| `learned_parameters.csv` | the seven similarity weights and the temperature for each fold |
| `shared_specific_summary.csv` | total, common and specific correlations, one row per model and perturbation set |
| `shared_specific/*.per_fold.csv` | the same per fold, with the number of scored perturbations |
| `report.md` | the human-readable report of that run |

Produced on CPython 3.12.3, arm64 macOS, with the versions in `requirements-lock.txt`.
The eight-parameter model is deterministic — parameters start at zero, the Adam loop is
written out by hand, and no random number is drawn anywhere — so a rerun on the same
platform reproduces these files exactly. Across platforms expect differences at the
1e-07 level from floating-point reduction order; `compare_results.py --tolerance` exists
for that case.
