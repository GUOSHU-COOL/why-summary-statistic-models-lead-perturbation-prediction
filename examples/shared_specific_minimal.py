#!/usr/bin/env python3
"""The shared / cell-line-specific decomposition, written out in full.

This file exists to be read. `src/vcc_core/shared_specific.py` is the version that runs
in the pipeline, with the file handling, alignment checks and output tables that a real
run needs; everything it actually computes is the twenty lines of `decompose` below.

Run it to see the definition applied to real data:

    python examples/shared_specific_minimal.py

With the snapshot in place it scores the other-three-line mean on one fold and prints a
number that matches the pipeline. Without it, it falls back to a synthetic example so the
arithmetic is still visible.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# The definition. Nothing else in this file is load-bearing.
# ---------------------------------------------------------------------------


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    a, b = a - a.mean(), b - b.mean()
    denominator = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denominator) if denominator > 0 else math.nan


def residual(values: np.ndarray, common: np.ndarray) -> np.ndarray:
    """What is left of `values` once the shared response is regressed out of it."""
    c = common - common.mean()
    v = values - values.mean()
    energy = float((c * c).sum())
    if energy == 0:
        return v
    return v - c * float((v * c).sum() / energy)


def decompose(prediction: np.ndarray, truth: np.ndarray, common: np.ndarray) -> dict[str, float]:
    """Score one (cell line, perturbation) pair across genes.

    prediction, truth, common : 1-D arrays over the same genes, with the perturbed
    target gene already removed.  `common` is the mean response of this perturbation
    in the other three cell lines.
    """
    prediction_residual = residual(prediction, common)
    truth_residual = residual(truth, common)

    # A prediction that *is* the shared response has nothing left after regressing it
    # out, so its specific correlation is undefined rather than zero.  The guard is
    # relative to the prediction's own variance, so it does not depend on the scale.
    centered = prediction - prediction.mean()
    defined = float((prediction_residual**2).sum()) > 1e-8 * float((centered**2).sum())

    return {
        # How much of the target response the prediction recovers at all.
        "total": pearson(prediction, truth),
        # How much of it is just the response shared with the other three lines.
        "common": pearson(prediction, common),
        # What the prediction knows about this line beyond the shared response:
        # the partial correlation of prediction and truth given the shared response.
        "specific": pearson(prediction_residual, truth_residual) if defined else math.nan,
    }


# A run reports the mean over perturbations within a fold, then the mean over the four
# folds.  Correlations are never pooled across perturbations: each is computed across
# genes for one fixed pair first.


# ---------------------------------------------------------------------------
# Applying it.
# ---------------------------------------------------------------------------


def synthetic() -> None:
    generator = np.random.default_rng(0)
    genes = 2000
    common = generator.normal(size=genes)
    specific_part = generator.normal(scale=0.5, size=genes)
    truth = common + specific_part

    print("Synthetic example: truth = shared + line-specific part.\n")
    for name, prediction in (
        ("the shared response itself", common),
        ("truth plus noise", truth + generator.normal(scale=0.5, size=genes)),
        ("pure noise", generator.normal(size=genes)),
    ):
        scores = decompose(prediction, truth, common)
        formatted = ", ".join(
            f"{key}={'undefined' if math.isnan(value) else f'{value:+.3f}'}" for key, value in scores.items()
        )
        print(f"  prediction = {name:<26} {formatted}")
    print(
        "\nNote the third row: a prediction that correlates with nothing still scores a "
        "specific correlation near zero rather than a misleadingly small positive one,\n"
        "which is why the specific score is a partial correlation and not "
        "pearson(prediction - common, truth - common)."
    )


def real_data(data_dir: Path, fold: str = "hepg2") -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from vcc_core.config import CONTEXTS
    from vcc_core.data import PIEResponses
    from vcc_core.shared_specific import PUBLISHED_SETTING, shared_perturbations

    responses = PIEResponses(data_dir / "responses/preprocessed")
    split_root = data_dir / "splits/replogle_wdataset"
    perturbations = shared_perturbations(responses, split_root, fold, PUBLISHED_SETTING)
    others = [context for context in CONTEXTS if context != fold]
    gene_index = {gene: index for index, gene in enumerate(responses.genes)}

    print(f"Fold {fold}: {len(perturbations)} perturbations measured in all four cell lines.")
    print(f"Prediction scored here = the other-three-line mean ({', '.join(others)}).\n")

    rows = []
    for perturbation in perturbations:
        truth = np.asarray(responses.delta[responses.delta_row(fold, perturbation)], np.float64)
        common = np.mean(
            [responses.delta[responses.delta_row(context, perturbation)] for context in others], axis=0
        )
        keep = np.ones(len(responses.genes), bool)
        if perturbation in gene_index:  # the perturbed gene is never a feature
            keep[gene_index[perturbation]] = False
        rows.append(decompose(common[keep], truth[keep], common[keep]))

    print(f"  mean total    = {np.mean([row['total'] for row in rows]):.6f}")
    print(f"  mean common   = {np.mean([row['common'] for row in rows]):.6f}   (one by construction)")
    print("  mean specific = undefined             (this prediction is the shared response)")
    print(
        "\nThe four-fold mean of `total` is the number checked against the published "
        "0.32423593197524836.\nThe pipeline's own value for this fold is in "
        "expected_results/shared_specific/baseline_other3_mean.per_fold.csv."
    )


def main() -> None:
    repository = Path(__file__).resolve().parents[1]
    for candidate in (
        repository / ".vcc_core_private/runtime/data",  # scripts/reproduce_private.py
        repository / ".vcc_core/data",                 # vcc-core download / reproduce
        repository / "work/data",                      # a manual full-PIE checkout
    ):
        if (candidate / "responses/preprocessed").exists():
            real_data(candidate)
            return
    print("No snapshot found, so here is the arithmetic on synthetic arrays instead.")
    print("Run scripts/reproduce_private.py once to see it on real data.\n")
    synthetic()


if __name__ == "__main__":
    main()
