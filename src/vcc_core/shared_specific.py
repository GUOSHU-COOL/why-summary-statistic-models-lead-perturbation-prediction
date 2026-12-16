"""Evaluate shared and cell-line-specific responses with public prediction files.

For target line c and perturbation p, ``common`` is the mean delta response of
the same perturbation in the other three lines. Specificity is the correlation
between prediction and truth after both are residualized on this common term.

Two perturbation sets exist and they are not interchangeable.  ``PUBLISHED_SETTING``
("unseen_ctx", the seen-perturbation / unseen-cell-line task) is the one the paper's
shared-versus-specific figure is defined on: its four query sets, restricted to the
perturbations measured in all four cell lines, give 461/452/448/463 pairs per fold.
``TRANSFER_SETTING`` ("unseen_ctx_pert", the unseen-perturbation task) is where the
eight-parameter transfer model makes predictions at all; it yields a different and
smaller set (177/186/190/175) and therefore different numbers, which have no
published counterpart.  Always state which set a reported value came from.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CONTEXTS
from .data import PIEResponses

#: Split the published shared/specific decomposition is defined on (seen perturbations).
PUBLISHED_SETTING = "unseen_ctx"
#: Split the eight-parameter transfer model is trained and evaluated on.
TRANSFER_SETTING = "unseen_ctx_pert"


def _pearson(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    left_centered, right_centered = left - left.mean(), right - right.mean()
    denominator = math.sqrt(float((left_centered**2).sum() * (right_centered**2).sum()))
    return float((left_centered * right_centered).sum() / denominator) if denominator > 0 else math.nan


def _residual(values: np.ndarray, common: np.ndarray) -> np.ndarray:
    common_centered = common - common.mean()
    values_centered = values - values.mean()
    variance = float((common_centered**2).sum())
    if variance == 0:
        return values_centered
    return values_centered - common_centered * float((values_centered * common_centered).sum() / variance)


def shared_perturbations(
    responses: PIEResponses, split_root: Path, target: str, setting: str = PUBLISHED_SETTING
) -> list[str]:
    """Canonical target test perturbations that are measurable in all four lines."""
    _, target_test = responses.read_split(split_root, target, setting)
    return sorted(
        perturbation
        for perturbation in set(target_test)
        if perturbation in responses.pert_to_id and all(responses.has_delta(context, perturbation) for context in CONTEXTS)
    )


def truth_decomposition(
    responses: PIEResponses, split_root: Path, target: str, setting: str = PUBLISHED_SETTING
) -> tuple[list[str], np.ndarray, np.ndarray]:
    perturbations = shared_perturbations(responses, split_root, target, setting)
    target_rows = np.asarray([responses.delta_row(target, perturbation) for perturbation in perturbations])
    other_rows = np.asarray(
        [
            [responses.delta_row(context, perturbation) for perturbation in perturbations]
            for context in CONTEXTS
            if context != target
        ]
    )
    target_delta = np.asarray(responses.delta[target_rows], dtype=np.float32)
    common = np.asarray(responses.delta[other_rows], dtype=np.float32).mean(axis=0)
    return perturbations, target_delta, common


def _score_pairs(
    predictions: np.ndarray,
    target_truth: np.ndarray,
    common: np.ndarray,
    genes: list[str],
    perturbations: list[str],
) -> pd.DataFrame:
    gene_index = {gene: index for index, gene in enumerate(genes)}
    rows = []
    for index, perturbation in enumerate(perturbations):
        keep = np.ones(len(genes), dtype=bool)
        if perturbation in gene_index:
            keep[gene_index[perturbation]] = False
        pred = predictions[index, keep].astype(np.float64)
        truth = target_truth[index, keep].astype(np.float64)
        other_mean = common[index, keep].astype(np.float64)
        pred_residual = _residual(pred, other_mean)
        truth_residual = _residual(truth, other_mean)
        centered_pred = pred - pred.mean()
        pred_energy = float((centered_pred**2).sum())
        residual_energy = float((pred_residual**2).sum())
        specific = _pearson(pred_residual, truth_residual) if residual_energy > 1e-8 * pred_energy else math.nan
        rows.append(
            {
                "fold": None,
                "perturbation": perturbation,
                "n_genes": int(keep.sum()),
                "total_pearson": _pearson(pred, truth),
                "common_pearson": _pearson(pred, other_mean),
                "specific_partial_pearson": specific,
            }
        )
    return pd.DataFrame(rows)


def _locate_prediction(root: Path, target: str, model: str | None) -> Path:
    bases = [root / model, root] if model else [root]
    candidates = [candidate for base in bases for candidate in (base / f"{target}.npz", base / target / "predictions.npz")]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no delta predictions for {target}; looked for {candidates}")


def evaluate_model(
    data_dir: str | Path,
    prediction_root: str | Path,
    output_dir: str | Path,
    *,
    model: str | None = None,
    targets: list[str] | tuple[str, ...] = CONTEXTS,
    setting: str = TRANSFER_SETTING,
) -> dict[str, object]:
    """Score NPZ predictions containing ``perturbations`` and full-axis ``delta`` arrays.

    ``setting`` selects the perturbation set.  It defaults to the unseen-perturbation
    task because that is where this package's own transfer model predicts; pass
    ``PUBLISHED_SETTING`` for predictions on the task the paper's figure is defined on.
    """
    data_dir, prediction_root, output_dir = Path(data_dir), Path(prediction_root), Path(output_dir)
    responses = PIEResponses(data_dir / "responses/preprocessed")
    split_root = data_dir / "splits/replogle_wdataset"
    records: list[pd.DataFrame] = []
    fold_table = []
    for target in targets:
        perturbations, truth, common = truth_decomposition(responses, split_root, target, setting)
        source = _locate_prediction(prediction_root, target, model)
        archive = np.load(source)
        if "perturbations" not in archive or "delta" not in archive:
            raise ValueError(f"{source}: expected arrays named perturbations and delta")
        supplied = [str(value) for value in archive["perturbations"]]
        if len(set(supplied)) != len(supplied):
            raise ValueError(f"{source}: duplicate perturbations")
        supplied_index = {name: i for i, name in enumerate(supplied)}
        missing = sorted(set(perturbations) - set(supplied))
        if missing:
            raise ValueError(f"{source}: missing {len(missing)} required perturbations, e.g. {missing[:3]}")
        delta = np.asarray(archive["delta"])
        if delta.ndim != 2 or delta.shape != (len(supplied), len(responses.genes)):
            raise ValueError(f"{source}: delta must have shape {(len(supplied), len(responses.genes))}, got {delta.shape}")
        aligned = delta[[supplied_index[name] for name in perturbations]]
        if not np.isfinite(aligned).all():
            raise ValueError(f"{source}: required predictions contain NaN or infinity")
        scores = _score_pairs(np.asarray(aligned, dtype=np.float32), truth, common, responses.genes, perturbations)
        scores["fold"] = target
        target_mean = {
            column: float(scores[column].mean())
            for column in ("total_pearson", "common_pearson", "specific_partial_pearson")
        }
        fold_table.append({"fold": target, "n_perturbations": len(perturbations), **target_mean})
        records.append(scores)

    model_name = model or prediction_root.name
    output_dir = output_dir / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    per_pair = pd.concat(records, ignore_index=True)
    per_pair[['fold', 'perturbation', 'n_genes', 'total_pearson', 'common_pearson', 'specific_partial_pearson']].to_csv(
        output_dir / "per_pair.csv", index=False
    )
    per_fold = pd.DataFrame(fold_table)
    per_fold.to_csv(output_dir / "per_fold.csv", index=False)
    summary = {
        "model": model_name,
        "setting": setting,
        "definition": "common = mean delta in the other three lines; specific = partial Pearson given common",
        "excluded_features": "the perturbed target gene",
        "fold_mean": {
            column: float(per_fold[column].mean())
            for column in ("total_pearson", "common_pearson", "specific_partial_pearson")
        },
        "folds": fold_table,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def evaluate_baseline(
    data_dir: str | Path, output_dir: str | Path, *, setting: str = PUBLISHED_SETTING
) -> dict[str, object]:
    """Evaluate the other-three-line mean, whose specific residual is undefined.

    With the default ``setting`` the total correlation reproduces the published
    shared-versus-specific figure; see ``configs/published_reference.json``.
    """
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    responses = PIEResponses(data_dir / "responses/preprocessed")
    split_root = data_dir / "splits/replogle_wdataset"
    records, folds = [], []
    for target in CONTEXTS:
        perturbations, truth, common = truth_decomposition(responses, split_root, target, setting)
        score = _score_pairs(common, truth, common, responses.genes, perturbations)
        score["fold"] = target
        records.append(score)
        folds.append(
            {
                "fold": target,
                "n_perturbations": len(perturbations),
                **{column: float(score[column].mean()) for column in ("total_pearson", "common_pearson", "specific_partial_pearson")},
            }
        )
    suffix = "" if setting == PUBLISHED_SETTING else f"_{setting}"
    destination = output_dir / f"baseline_other3_mean{suffix}"
    destination.mkdir(parents=True, exist_ok=True)
    pd.concat(records, ignore_index=True).to_csv(destination / "per_pair.csv", index=False)
    per_fold = pd.DataFrame(folds)
    per_fold.to_csv(destination / "per_fold.csv", index=False)
    def clean(value: float) -> float | None:
        return None if math.isnan(value) else value

    summary = {
        "model": f"baseline_other3_mean{suffix}",
        "setting": setting,
        "note": "Specific partial correlation is undefined because the baseline residual is constant.",
        "fold_mean": {
            column: (None if math.isnan(value := float(per_fold[column].mean())) else value)
            for column in ("total_pearson", "common_pearson", "specific_partial_pearson")
        },
        "folds": [
            {
                key: clean(float(value)) if key in {"total_pearson", "common_pearson", "specific_partial_pearson"} else value
                for key, value in fold.items()
            }
            for fold in folds
        ],
    }
    (destination / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary
