import math
import json
from pathlib import Path

import numpy as np

from vcc_core.metrics import _average_precision, mean_rank_table, pie_metrics, spearman, weighted_metrics


def test_average_precision_groups_tied_scores():
    # At the tied top threshold precision is 1/2 at recall 1/2. The next
    # threshold has precision 2/3 at recall 1, so AP = 1/4 + 1/3 = 7/12.
    scores = np.array([0.9, 0.9, 0.2, 0.1], dtype=np.float32)
    labels = np.array([1, 0, 1, 0])
    assert math.isclose(_average_precision(scores, labels), 7 / 12)


def test_spearman_handles_ties_and_undefined_rows():
    assert spearman(np.array([1, 2, 2, 3]), np.array([1, 3, 2, 4])) > 0.9
    assert math.isnan(spearman(np.array([1, 1, 1]), np.array([1, 2, 3])))
    assert math.isnan(spearman(np.array([1]), np.array([2])))


def test_mean_rank_is_direction_aware_and_uses_midranks():
    rows = [
        {"model": "higher", "wmse": 1.0, "spearman_lfc": 0.9},
        {"model": "lower", "wmse": 0.1, "spearman_lfc": 0.7},
    ]
    table = mean_rank_table(rows, metrics=("wmse", "spearman_lfc"))
    # Both models win one metric.
    assert table["higher"]["mean_rank"] == 1.5
    assert table["lower"]["wins"] == 1


def test_pie_metrics_match_upstream_frozen_oracle():
    fixture = json.loads((Path(__file__).parent / "fixtures/pie_metric_oracle.json").read_text())
    for case in fixture["oracle_cases"]:
        genes = [f"g{index}" for index in range(len(case["p_de"][0]))]
        perts = [genes[index] for index in range(len(case["p_de"]))]
        actual = pie_metrics(
            {
                "prob": np.asarray(case["p_de"]),
                "lfc": np.asarray(case["lfc_pred"]),
                "delta": np.zeros_like(np.asarray(case["p_de"])),
            },
            {
                "de": np.asarray(case["de_true"]),
                "tested": np.asarray(case["tested"]),
                "lfc": np.asarray(case["lfc_true"]),
                "delta": np.zeros_like(np.asarray(case["p_de"])),
            },
            genes,
            perts,
            np.ones(len(genes), dtype=np.float32),
        )
        for key, expected in case["expected"].items():
            if math.isnan(expected):
                assert math.isnan(actual[key]), (case["name"], key)
            else:
                assert math.isclose(actual[key], expected, abs_tol=1e-7), (case["name"], key, actual[key], expected)


def test_weighted_metrics_are_zero_and_one_for_perfect_delta_prediction():
    delta = np.arange(24, dtype=np.float32).reshape(2, 12)
    fdr = np.full((2, 12), 0.01)
    truth = {
        "delta": delta,
        "fdr": fdr,
        "tested": np.ones((2, 12), dtype=bool),
        "de": fdr < 0.05,
    }
    result = weighted_metrics(delta, truth, ["g0", "p2"], {f"g{i}": i for i in range(12)})
    assert result["wmse"] == 0
    assert result["wr2_dctrl"] == 1
