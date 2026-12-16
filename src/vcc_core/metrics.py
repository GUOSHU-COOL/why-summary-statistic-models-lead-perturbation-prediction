"""Independent implementation of the PIE, VCC-style, and DEG-weighted metrics.

The functions operate on NumPy arrays and do not import any upstream model package.
The definitions follow the frozen evaluation contract described in docs/METRICS.md.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import norm, rankdata

PIE_KEYS = (
    "binary_auprc",
    "sig_jaccard",
    "direction_match",
    "spearman_nsig",
    "spearman_lfc",
    "discrimination_score_l1",
)
VCC_EXTRA_KEYS = (
    "lfc_nmae",
    "fidelity_yield",
    "reach",
    "mse_delta_uncorrected",
    "pds_cosine",
)
WEIGHTED_KEYS = ("wmse", "wr2_dctrl")
CANONICAL_13 = PIE_KEYS + VCC_EXTRA_KEYS + WEIGHTED_KEYS


def target_index(perturbation: str, gene_index: dict[str, int]) -> int:
    return int(gene_index.get(perturbation, -1))


def _ranks(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    nan = np.isnan(values)
    result = np.empty(values.shape, dtype=np.float64)
    count = int((~nan).sum())
    if count:
        result[~nan] = rankdata(values[~nan], method="average")
    if nan.any():
        result[nan] = (count + 1 + values.size) / 2.0
    return result


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.size < 2:
        return math.nan
    xr, yr = _ranks(x), _ranks(y)
    if np.ptp(xr) == 0 or np.ptp(yr) == 0:
        return math.nan
    return float(np.corrcoef(xr, yr)[0, 1])


def _average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Binary average precision with tied scores handled as one threshold."""
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    order = np.argsort(-scores, kind="stable")
    scores, labels = scores[order], labels[order]
    ends = np.r_[np.flatnonzero(scores[1:] != scores[:-1]), labels.size - 1]
    tps = np.cumsum(labels, dtype=np.float64)[ends]
    fps = 1 + ends - tps
    precision = np.r_[(tps / (tps + fps))[::-1], 1.0]
    recall = np.r_[(tps / tps[-1])[::-1], 0.0]
    return float(-np.sum((recall[1:] - recall[:-1]) * precision[:-1]))


def _probabilities(p_de: np.ndarray, lfc_pred: np.ndarray) -> np.ndarray:
    prob = np.nan_to_num(np.asarray(p_de, dtype=np.float32), nan=0.0)
    prob[np.isnan(lfc_pred)] = 0.0
    return prob


def _discrimination_l1(
    pred_delta: np.ndarray,
    true_delta: np.ndarray,
    ctrl: np.ndarray,
    perts: list[str],
    genes: list[str],
) -> float:
    control = np.asarray(ctrl, dtype=np.float64)
    pred_effect = np.maximum(control + np.asarray(pred_delta, dtype=np.float64), 0.0) - control
    true_effect = np.maximum(control + np.asarray(true_delta, dtype=np.float64), 0.0) - control
    gene_names = np.asarray(genes, dtype=object)
    scores = []
    for i, pert in enumerate(perts):
        keep = np.flatnonzero(gene_names != pert)
        distances = cdist(true_effect[:, keep], pred_effect[i, keep].reshape(1, -1), "cityblock").ravel()
        rank = int(np.flatnonzero(np.argsort(distances) == i)[0])
        scores.append(1 - rank / len(perts))
    return float(np.mean(scores)) if scores else math.nan


def pie_metrics(
    pred: dict[str, np.ndarray],
    truth: dict[str, np.ndarray],
    genes: list[str],
    perts: list[str],
    ctrl: np.ndarray,
) -> dict[str, float]:
    """Six official PIE-style context metrics for one held-out context."""
    prob = _probabilities(np.asarray(pred["prob"], np.float32), np.asarray(pred["lfc"], np.float32))
    lfc_pred = np.asarray(pred["lfc"], dtype=np.float32)
    delta_pred = np.asarray(pred["delta"], dtype=np.float32)
    tested = np.asarray(truth["tested"], dtype=bool)
    lfc_true = np.asarray(truth["lfc"], dtype=np.float64)
    delta_true = np.asarray(truth["delta"], dtype=np.float32)
    true_de = np.asarray(truth["de"], dtype=bool) & tested & ~np.isnan(lfc_true)
    gene_index = {gene: i for i, gene in enumerate(genes)}

    rows: dict[str, list[float]] = {key: [] for key in PIE_KEYS[:-1]}
    true_counts, pred_counts = [], []
    for i, pert in enumerate(perts):
        labels = true_de[i, tested[i]]
        auprc = _average_precision(prob[i, tested[i]], labels) if labels.any() and not labels.all() else 0.0
        target = target_index(pert, gene_index)
        pred_sig = (prob[i] >= 0.5) & tested[i]
        real_sig = true_de[i].copy()
        if target >= 0:
            pred_sig[target] = False
            real_sig[target] = False
        union, inter = int((pred_sig | real_sig).sum()), int((pred_sig & real_sig).sum())
        jaccard = float(np.float32(inter) / np.float32(union)) if union else 1.0
        n_de = int(true_de[i].sum())
        if n_de:
            values = lfc_pred[i, true_de[i]]
            hits = ~np.isnan(values) & (np.sign(lfc_true[i, true_de[i]]) == np.sign(values))
            direction = float(np.float32(int(hits.sum())) / np.float32(n_de))
        else:
            direction = 0.0
        rho = spearman(lfc_true[i, true_de[i]], lfc_pred[i, true_de[i]])
        rows["binary_auprc"].append(auprc)
        rows["sig_jaccard"].append(jaccard)
        rows["direction_match"].append(direction)
        rows["spearman_lfc"].append(rho)
        true_counts.append(n_de)
        pred_counts.append(int(((prob[i] >= 0.5) & tested[i]).sum()))

    def mean_defined(values: list[float]) -> float:
        kept = [v for v in values if not math.isnan(v)]
        return float(np.mean(kept)) if kept else math.nan

    result = {key: float(np.float32(mean_defined(rows[key]))) for key in PIE_KEYS[:-2]}
    result["spearman_lfc"] = float(np.float32(mean_defined(rows["spearman_lfc"])))
    real = np.asarray(true_counts, dtype=np.float64)
    predicted = np.asarray(pred_counts, dtype=np.float64)
    keep = real > 0
    nsig_rho = 1.0 if not keep.any() else float(np.float32(spearman(real[keep], predicted[keep])))
    result["spearman_nsig"] = nsig_rho
    result["discrimination_score_l1"] = _discrimination_l1(delta_pred, delta_true, ctrl, perts, genes)
    return {key: result[key] for key in PIE_KEYS}


def _vcc_row(
    prob: np.ndarray,
    lfc_pred: np.ndarray,
    delta_pred: np.ndarray,
    lfc_true: np.ndarray,
    delta_true: np.ndarray,
    sig_true: np.ndarray,
    target: int,
) -> dict[str, float]:
    keep = np.ones(prob.size, dtype=bool)
    if target >= 0:
        keep[target] = False
    pred_sig = (prob >= 0.5) & keep
    real_sig = sig_true & keep & np.isfinite(lfc_true)
    n_real = int(real_sig.sum())
    result: dict[str, float] = {}
    denom = np.abs(lfc_true[real_sig]).sum()
    result["lfc_nmae"] = (
        float(np.abs(lfc_pred[real_sig] - lfc_true[real_sig]).sum() / denom)
        if n_real >= 10 and denom > 0
        else math.nan
    )
    defined = pred_sig & np.isfinite(lfc_true) & (lfc_true != 0)
    n_pred = int(defined.sum())
    hits = int((np.sign(lfc_pred[defined]) == np.sign(lfc_true[defined])).sum())
    result["fidelity_yield"] = hits / max(n_pred, n_real) if max(n_pred, n_real) else math.nan
    if n_real:
        indices = np.flatnonzero(real_sig)
        order = np.lexsort((-np.abs(lfc_pred[indices]), -prob[indices], ~pred_sig[indices]))
        indices = indices[order]
        hit = (np.sign(lfc_pred[indices]) == np.sign(lfc_true[indices])) & (lfc_true[indices] != 0)
        rates = np.cumsum(hit) / np.arange(1, indices.size + 1)
        good = np.flatnonzero(rates >= 0.9)
        result["reach"] = float((good[-1] + 1) / n_real) if good.size else 0.0
    else:
        result["reach"] = math.nan
    union = int((pred_sig | real_sig).sum())
    result["sig_jaccard"] = float((pred_sig & real_sig).sum() / union) if union else 1.0
    denominator = float((delta_true[keep] ** 2).sum())
    result["mse_delta_uncorrected"] = (
        float(((delta_pred[keep] - delta_true[keep]) ** 2).sum() / denominator)
        if denominator > 0
        else math.nan
    )
    return result


def _pds_cosine(pred_effect: np.ndarray, true_effect: np.ndarray, perts: list[str], genes: list[str]) -> float:
    gene_index = {gene: i for i, gene in enumerate(genes)}
    drop = {gene_index[pert] for pert in perts if pert in gene_index}
    keep = np.asarray([i for i in range(len(genes)) if i not in drop])
    pred = np.asarray(pred_effect[:, keep], dtype=np.float64)
    true = np.asarray(true_effect[:, keep], dtype=np.float64)
    norms = np.linalg.norm(pred, axis=1)[:, None] * np.linalg.norm(true, axis=1)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = 1 - pred @ true.T / norms
    distance[~np.isfinite(distance)] = 1.0
    n = len(perts)
    scores = []
    for i in range(n):
        own = distance[i, i]
        rank = np.count_nonzero(distance[i] < own) + (np.count_nonzero(distance[i] == own) - 1) / 2
        scores.append(1 - rank / n)
    return float(np.mean(scores))


def vcc_metrics(
    pred: dict[str, np.ndarray],
    truth: dict[str, np.ndarray],
    genes: list[str],
    perts: list[str],
    ctrl: np.ndarray,
) -> dict[str, float]:
    """Five unique VCC-style metrics. The sixth score is identical to PIE sig_jaccard."""
    prob = _probabilities(np.asarray(pred["prob"], np.float32), np.asarray(pred["lfc"], np.float32))
    lfc_pred = np.asarray(pred["lfc"], dtype=np.float32)
    delta_pred = np.asarray(pred["delta"], dtype=np.float32)
    lfc_true = np.asarray(truth["lfc"], dtype=np.float64)
    delta_true = np.asarray(truth["delta"], dtype=np.float32)
    sig_true = np.asarray(truth["de"], dtype=bool)
    gene_index = {gene: i for i, gene in enumerate(genes)}
    values: dict[str, list[float]] = {key: [] for key in (*VCC_EXTRA_KEYS[:-1], "sig_jaccard")}
    for i, pert in enumerate(perts):
        row = _vcc_row(
            prob[i], lfc_pred[i], delta_pred[i], lfc_true[i], delta_true[i], sig_true[i], target_index(pert, gene_index)
        )
        for key in values:
            values[key].append(row[key])
    result = {key: float(np.nanmean(series)) for key, series in values.items()}
    control = np.asarray(ctrl, dtype=np.float64)
    pred_effect = np.maximum(control + delta_pred, 0) - control
    true_effect = np.maximum(control + delta_true, 0) - control
    result["pds_cosine"] = _pds_cosine(pred_effect, true_effect, perts, genes)
    return result


def weighted_metrics(
    pred_delta: np.ndarray,
    truth: dict[str, np.ndarray],
    perts: list[str],
    gene_index: dict[str, int],
    gate_min_de: int = 10,
) -> dict[str, float]:
    """WMSE and weighted R2 using the frozen stored-FDR weighting rule."""
    delta_pred = np.asarray(pred_delta, dtype=np.float64)
    delta_true = np.asarray(truth["delta"], dtype=np.float64)
    fdr = np.asarray(truth["fdr"], dtype=np.float64)
    tested = np.asarray(truth["tested"], dtype=bool)
    score = norm.isf(np.clip(np.nan_to_num(fdr, nan=1.0), 1e-300, 1.0) / 2)
    score[~tested] = 0.0
    targets = [target_index(pert, gene_index) for pert in perts]
    for i, target in enumerate(targets):
        if target >= 0:
            score[i, target] = 0.0
    low, high = score.min(1, keepdims=True), score.max(1, keepdims=True)
    weights = ((score - low) / np.maximum(high - low, 1e-12)) ** 2
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-30)
    error = (weights * (delta_pred - delta_true) ** 2).sum(1)
    center = (weights * delta_true).sum(1, keepdims=True)
    total = (weights * (delta_true - center) ** 2).sum(1)
    r2 = np.where(total > 0, 1 - error / np.maximum(total, 1e-30), np.nan)
    significant = np.asarray(truth["de"], dtype=bool).copy()
    for i, target in enumerate(targets):
        if target >= 0:
            significant[i, target] = False
    gate = significant.sum(1) >= gate_min_de
    return {
        "wmse": float(np.nanmean(error[gate])),
        "wr2_dctrl": float(np.nanmean(r2[gate])),
        "n_rows": int(delta_true.shape[0]),
        "n_gated_rows": int(gate.sum()),
    }


def canonical_13(
    pred: dict[str, np.ndarray],
    truth: dict[str, np.ndarray],
    genes: list[str],
    perts: list[str],
    ctrl: np.ndarray,
) -> dict[str, float]:
    """The paper's 13 non-duplicate metrics: PIE 6 + VCC 5 + weighted 2."""
    result = pie_metrics(pred, truth, genes, perts, ctrl)
    vcc = vcc_metrics(pred, truth, genes, perts, ctrl)
    result.update({key: vcc[key] for key in VCC_EXTRA_KEYS})
    weighted = weighted_metrics(pred["delta"], truth, perts, {gene: i for i, gene in enumerate(genes)})
    result.update({key: weighted[key] for key in WEIGHTED_KEYS})
    return result


def mean_rank_table(rows: list[dict], metrics: tuple[str, ...] = CANONICAL_13) -> dict[str, dict[str, float]]:
    """Within-column direction-aware mean rank and number of first places."""
    lower = {"lfc_nmae", "mse_delta_uncorrected", "wmse"}
    models = list(dict.fromkeys(row["model"] for row in rows))
    rank_sums = {model: 0.0 for model in models}
    counted = {model: 0 for model in models}
    wins = {model: 0 for model in models}
    for metric in metrics:
        values = {row["model"]: row[metric] for row in rows if not math.isnan(row[metric])}
        ordered = sorted(values, key=lambda model: values[model], reverse=metric not in lower)
        rank = 1
        position = 0
        while position < len(ordered):
            end = position + 1
            while end < len(ordered) and values[ordered[end]] == values[ordered[position]]:
                end += 1
            mean_position = (position + 1 + end) / 2
            for model in ordered[position:end]:
                rank_sums[model] += mean_position
                counted[model] += 1
            if position == 0:
                for model in ordered[position:end]:
                    wins[model] += 1
            position = end
    return {
        model: {
            "mean_rank": rank_sums[model] / counted[model] if counted[model] else math.nan,
            "wins": wins[model],
            "ranked_metrics": counted[model],
        }
        for model in models
    }
