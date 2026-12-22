# Reproducing the results

Two paths. Both are offline after dependencies are installed, and both end in
`results/report.html` plus a set of machine-readable tables.

## From the repository (what collaborators use)

```bash
python -m pip install -e .
python scripts/reproduce_private.py --experiment shared_specific   # experiment 1: seen perturbations
python scripts/reproduce_private.py --experiment transfer          # experiment 2: unseen perturbations
python scripts/reproduce_private.py --experiment report            # combine, verify, write the report
```

Without `--experiment` the script runs all three steps. Each experiment writes its own
`verification_<experiment>.json`; the combined `verification.json` and `report.html` come from `report`.

`reproduce_private.py` reassembles the runtime input from the four committed files in
`private_runtime/`, verifies each part and the whole against `private_runtime/manifest.json`,
unpacks the read-only snapshot, refits all four transfer folds, recomputes every metric
and both shared/specific settings, runs the automatic checks and writes the report. It
derives every path from its own location, so an absolute call from another directory
works. Expect a few minutes on an ordinary CPU; nothing touches the network.

## From public data

```bash
python -m pip install -e .
vcc-core reproduce --data-dir .vcc_core/data --output-dir results
```

This downloads the checksum-pinned snapshot from the release URL in
`src/vcc_core/configs/manifest.json`, or falls back to the pinned full PIE tables with
`--full-pie`. See [DATA.md](DATA.md) for what is pinned to which revision.

## Checking that your run matches ours

The automatic checks inside the run compare against the **paper**: they fail if a
published anchor drifts. To compare against **our machine**, value by value:

```bash
python scripts/compare_results.py
```

```text
OK — 182 values agree within 1e-06.
```

It reads `expected_results/`, which holds the outputs of a verified run, and reports the
first disagreement beyond the tolerance by name. Across platforms, differences at the
1e-07 level are normal and come from floating-point reduction order; pass
`--tolerance 1e-5` if you are comparing across architectures. `requirements-lock.txt`
pins the exact versions that produced `expected_results/`.

The model is deterministic by construction: all parameters start at zero, the Adam loop
is written out explicitly in NumPy, and no random number is drawn anywhere. There is no
seed to set and no autodiff library to match.

## What each path proves, and what it does not

| Claim | Status |
|---|---|
| The 13 metrics of the transfer model | recomputed from data; four per-fold Spearman LFC values are checked against published three-decimal anchors |
| The other-three-line shared/specific baseline | recomputed from data; checked against the published 0.32423593197524836 to 4.2e-08 |
| The number of perturbations scored per fold | checked against the published 461/452/448/463 |
| The published PIE, Rhaister-O and TabICL shared/specific rows | **quoted, not recomputed** — their prediction files are not in the public PIE datasets. Supply them as described in [PREDICTIONS.md](PREDICTIONS.md) and the evaluator will recompute them |
| The published cross-model mean ranks | **quoted** — they need every competing method's predictions |
| The eight-parameter model's own shared/specific row | computed on the unseen-perturbation set, where the model predicts. No published counterpart; do not read it against the table above |

## Tests

```bash
python -m pip install -e '.[dev]'
python -m pytest
```

Twelve tests: the PIE metric contract against a frozen upstream oracle, tied ranks and
metric direction, the exact eight-parameter gradient against central differences, the
snapshot's handling of both splits, and the checksums of the committed prior assets.
