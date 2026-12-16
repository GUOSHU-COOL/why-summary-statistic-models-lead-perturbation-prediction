"""Eight-parameter transfer model with an explicit donor/target boundary.

The seven similarity weights and the softmax temperature are fitted using donor
training responses only. Target labels enter later, in :func:`score_target`.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CONTEXTS, SOURCES, package_root
from .data import PIEResponses, load_dense_priors, sha256
from .metrics import CANONICAL_13, canonical_13

DONOR_BY_TARGET = {"hepg2": "rpe1", "jurkat": "k562", "k562": "jurkat", "rpe1": "hepg2"}


@dataclass(frozen=True)
class LearnedParameters:
    weights: tuple[float, ...]
    temperature: float

    def manifest(self) -> dict[str, object]:
        return {
            "weights": dict(zip(SOURCES, self.weights)),
            "temperature": self.temperature,
            "n_learned_scalars": len(self.weights) + 1,
        }


def select_donor(responses: PIEResponses, target: str) -> tuple[str, dict[str, float]]:
    """Select a donor using control expression only, without perturbation labels."""
    if target not in CONTEXTS:
        raise ValueError(f"unknown target: {target}")
    target_ctrl = responses.ctrl[responses.context_to_id[target]]
    scores = {}
    for context in CONTEXTS:
        if context != target:
            ctrl = responses.ctrl[responses.context_to_id[context]]
            scores[context] = float(np.corrcoef(np.log1p(ctrl), np.log1p(target_ctrl))[0, 1])
    return max(scores, key=scores.get), scores


def _dense_cosine(values: np.ndarray, have: np.ndarray, rows: list[int]) -> np.ndarray:
    matrix = np.nan_to_num(values[rows].astype(np.float32, copy=True), copy=False)
    covered = have[rows]
    if covered.any():
        matrix[covered] -= matrix[covered].mean(axis=0, keepdims=True)
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix /= np.maximum(lengths, 1e-8)
    matrix[~covered] = 0.0
    return (matrix @ matrix.T).astype(np.float32)


def _family_similarity(universe: list[str]) -> np.ndarray:
    table = pd.read_csv(package_root() / "assets/hgnc/gene_groups.tsv", sep="\t", dtype=str, keep_default_na=False)
    families = {
        symbol: set(groups.split("|"))
        for symbol, groups in zip(table["symbol"], table["gene_group_id"])
        if groups
    }
    aliases: dict[str, str] = {}
    for symbol, alias, previous in zip(table["symbol"], table["alias_symbol"], table["prev_symbol"]):
        for column in (alias, previous):
            for name in filter(None, column.split("|")):
                aliases.setdefault(name, symbol)
    assigned = [families.get(gene if gene in families else aliases.get(gene, ""), set()) for gene in universe]
    similarity = np.zeros((len(universe), len(universe)), dtype=np.float32)
    for i, left in enumerate(assigned):
        if left:
            for j, right in enumerate(assigned):
                if right and left & right:
                    similarity[i, j] = len(left & right) / len(left | right)
    return similarity


def _network_similarity(universe: list[str]) -> np.ndarray:
    index = {gene: i for i, gene in enumerate(universe)}
    similarity = np.zeros((len(universe), len(universe)), dtype=np.float32)
    edges = pd.read_csv(package_root() / "assets/string/string_edges_perts_ge400.tsv", sep="\t")
    for left, right, score in zip(edges["g1"], edges["g2"], edges["score"]):
        if left in index and right in index and left != right:
            i, j = index[left], index[right]
            similarity[i, j] = similarity[j, i] = max(similarity[i, j], float(score) / 1000.0)
    return similarity


def build_similarity_tensor(donor_genes: list[str], target_genes: list[str]) -> np.ndarray:
    """Return the seven source matrices for donors followed by target queries."""
    universe = donor_genes + target_genes
    dense = load_dense_priors()
    prior_genes = [str(g) for g in np.load(package_root() / "assets/priors/embeddings.npz")["genes"]]
    row_of = {gene: i for i, gene in enumerate(prior_genes)}
    rows = [row_of[gene] for gene in universe]
    similarities = [_dense_cosine(*dense[name], rows) for name in SOURCES[:5]]
    similarities.extend((_family_similarity(universe), _network_similarity(universe)))
    return np.stack(similarities).astype(np.float32, copy=False)


def _softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = values - values.max(axis=axis, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum(axis=axis, keepdims=True)


def _loss_and_gradient(
    theta: np.ndarray, train_similarity: np.ndarray, training_lfc: np.ndarray
) -> tuple[float, np.ndarray]:
    """Forward pass and exact reverse-mode derivative for eight scalar parameters.

    The long derivation is written out here so the method does not depend on an
    autodiff framework and its eight gradients remain reviewable.
    """
    weights = _softmax(theta[: len(SOURCES)])
    inverse_temperature = np.exp(-theta[-1])
    combined = np.tensordot(weights, train_similarity, axes=(0, 0))
    scaled = combined * inverse_temperature
    same_gene = np.eye(training_lfc.shape[0], dtype=bool)
    scaled[same_gene] = -1e9
    neighbour = _softmax(scaled, axis=1)
    prediction = neighbour @ training_lfc

    pred_centered = prediction - prediction.mean(axis=1, keepdims=True)
    truth_centered = training_lfc - training_lfc.mean(axis=1, keepdims=True)
    pred_norm = np.linalg.norm(pred_centered, axis=1)
    truth_norm = np.linalg.norm(truth_centered, axis=1)
    denominator = pred_norm * truth_norm + 1e-8
    correlation = (pred_centered * truth_centered).sum(axis=1) / denominator
    loss = float(1 - correlation.mean())

    # Backpropagate mean correlation through centering, norm, neighbour softmax,
    # response mixture, and finally through the eight parameters.
    grad_pred_centered = (-1.0 / len(correlation)) * (
        truth_centered / denominator[:, None]
        - correlation[:, None] * pred_centered / (pred_norm[:, None] ** 2)
    )
    grad_prediction = grad_pred_centered - grad_pred_centered.mean(axis=1, keepdims=True)
    grad_neighbour = grad_prediction @ training_lfc.T
    grad_neighbour_scaled = neighbour * (
        grad_neighbour - (grad_neighbour * neighbour).sum(axis=1, keepdims=True)
    )
    # The diagonal was replaced by a constant; gradients at those entries are zero.
    grad_combined = grad_neighbour_scaled * inverse_temperature
    grad_weighted_sources = (grad_combined[None, :, :] * train_similarity).sum(axis=(1, 2))
    grad_logits = weights * (grad_weighted_sources - weights @ grad_weighted_sources)
    grad_log_temperature = float((grad_neighbour_scaled * (-combined * inverse_temperature)).sum())
    return loss, np.r_[grad_logits, grad_log_temperature].astype(np.float32)


def fit_parameters(similarities: np.ndarray, donor_lfc: np.ndarray, *, steps: int = 400) -> LearnedParameters:
    """Fit seven softmax weights and one temperature by donor leave-one-out prediction."""
    n_donor = donor_lfc.shape[0]
    train_similarity = np.asarray(similarities[:, :n_donor, :n_donor], dtype=np.float32)
    training_lfc = np.nan_to_num(donor_lfc).astype(np.float32, copy=False)
    theta = np.r_[np.zeros(len(SOURCES), dtype=np.float32), np.float32(math.log(0.05))]
    first_moment = np.zeros_like(theta)
    second_moment = np.zeros_like(theta)
    beta1, beta2, epsilon, learning_rate = np.float32(0.9), np.float32(0.999), np.float32(1e-8), np.float32(0.05)
    for step in range(1, steps + 1):
        _, gradient = _loss_and_gradient(theta, train_similarity, training_lfc)
        first_moment = beta1 * first_moment + (1 - beta1) * gradient
        second_moment = beta2 * second_moment + (1 - beta2) * gradient**2
        corrected_first = first_moment / (1 - beta1**step)
        corrected_second = second_moment / (1 - beta2**step)
        theta -= learning_rate * corrected_first / (np.sqrt(corrected_second) + epsilon)
    final_weights = _softmax(theta[: len(SOURCES)].astype(np.float64))
    return LearnedParameters(tuple(map(float, final_weights)), float(np.exp(theta[-1].astype(np.float64))))


def neighbour_weights(
    similarities: np.ndarray,
    parameters: LearnedParameters,
    query_indices: list[int],
    neighbour_indices: list[int],
) -> np.ndarray:
    weights = np.asarray(parameters.weights, dtype=np.float32)
    index = similarities[:, query_indices][:, :, neighbour_indices]
    scores = np.tensordot(weights, index, axes=(0, 0)) / parameters.temperature
    scores -= scores.max(axis=1, keepdims=True)
    exponentiated = np.exp(scores)
    return exponentiated / exponentiated.sum(axis=1, keepdims=True)


def predict_from_weights(
    responses: PIEResponses, donor: str, donor_genes: list[str], target_genes: list[str], weights: np.ndarray
) -> dict[str, np.ndarray]:
    donor_rows = np.asarray([responses.row(donor, gene) for gene in donor_genes])
    lfc = np.asarray(responses.lfc[donor_rows], dtype=np.float32)
    delta = np.nan_to_num(np.asarray(responses.delta[donor_rows], dtype=np.float32))
    significant = responses.significant_for_rows(donor_rows)
    observed = np.isfinite(lfc)
    predicted_lfc = (weights @ np.where(observed, lfc, 0.0)) / np.maximum(weights @ observed, 1e-12)
    return {
        "lfc": predicted_lfc.astype(np.float32),
        "delta": (weights @ delta).astype(np.float32),
        "prob": (weights @ significant.astype(np.float32)).astype(np.float32),
    }


def truth_for_target(responses: PIEResponses, target: str, target_genes: list[str]) -> dict[str, np.ndarray]:
    rows = np.asarray([responses.row(target, gene) for gene in target_genes])
    fdr, tested = responses.full_stats(target, target_genes)
    return {
        "lfc": np.asarray(responses.lfc[rows], dtype=np.float64),
        "delta": np.asarray(responses.delta[rows], dtype=np.float32),
        "de": (fdr < 0.05) & tested,
        "fdr": fdr,
        "tested": tested,
    }


def run_target(
    data_dir: str | Path, output_dir: str | Path, target: str, *, steps: int = 400
) -> dict[str, object]:
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    responses = PIEResponses(data_dir / "responses/preprocessed")
    donor, correlations = select_donor(responses, target)
    if donor != DONOR_BY_TARGET[target]:
        raise RuntimeError(f"control-expression donor changed for {target}: got {donor}")
    train, test = responses.read_split(data_dir / "splits/replogle_wdataset", target, "unseen_ctx_pert")
    donor_genes = sorted(set(train[f"replogle.{donor}"]))
    leakage = set(donor_genes) & set(test)
    if leakage:
        raise RuntimeError(f"donor training and target test genes overlap: {sorted(leakage)[:5]}")

    similarities = build_similarity_tensor(donor_genes, test)
    donor_rows = np.asarray([responses.row(donor, gene) for gene in donor_genes])
    donor_lfc = np.asarray(responses.lfc[donor_rows], dtype=np.float32)
    parameters = fit_parameters(similarities, donor_lfc, steps=steps)
    weights = neighbour_weights(
        similarities, parameters, list(range(len(donor_genes), len(donor_genes) + len(test))), list(range(len(donor_genes)))
    )
    prediction = predict_from_weights(responses, donor, donor_genes, test, weights)
    truth = truth_for_target(responses, target, test)
    ctrl = responses.ctrl[responses.context_to_id[target]]
    scores = canonical_13(prediction, truth, responses.genes, test, ctrl)

    destination = output_dir / "transfer" / target
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination / "predictions.npz", perturbations=np.asarray(test), lfc=prediction["lfc"], delta=prediction["delta"], prob=prediction["prob"]
    )
    result = {
        "target": target,
        "donor": donor,
        "donor_selection": {"criterion": "Pearson(log1p(control mean), log1p(target control mean))", "correlations": correlations},
        "n_donor_train": len(donor_genes),
        "n_target_test": len(test),
        "parameters": parameters.manifest(),
        "optimizer": {"name": "Adam", "steps": steps, "learning_rate": 0.05, "betas": [0.9, 0.999], "epsilon": 1e-8},
        "metrics": scores,
        "metric_definitions": "docs/METRICS.md",
        "prediction_sha256": sha256(destination / "predictions.npz"),
    }
    (destination / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def run_transfer(
    data_dir: str | Path, output_dir: str | Path, targets: list[str] | tuple[str, ...] = CONTEXTS, *, steps: int = 400
) -> dict[str, object]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = [run_target(data_dir, output_dir, target, steps=steps) for target in targets]
    mean_metrics = {
        key: float(np.mean([result["metrics"][key] for result in results if math.isfinite(result["metrics"][key])]))
        for key in CANONICAL_13
    }
    manifest = {
        "method": "seven similarity weights plus one temperature; donor-only fit",
        "targets": {result["target"]: result for result in results},
        "mean_metrics": mean_metrics,
    }
    (output_dir / "transfer" / "summary.json").write_text(json.dumps(manifest, indent=2) + "\n")
    flat = [{"target": result["target"], **result["metrics"]} for result in results]
    pd.DataFrame(flat).to_csv(output_dir / "transfer" / "metrics_by_target.csv", index=False)
    return manifest
