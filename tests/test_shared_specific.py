import math

import numpy as np

from vcc_core.shared_specific import _score_pairs


def test_partial_correlation_removes_common_component():
    common = np.array([[1.0, -1.0, 0.0, 0.0, 0.0]])
    truth = 3.0 * common + np.array([[0.0, 0.0, 1.0, -1.0, 0.0]])
    prediction = 20.0 * common + 4.0 * np.array([[0.0, 0.0, 1.0, -1.0, 0.0]])
    scores = _score_pairs(prediction, truth, common, ["g1", "g2", "g3", "g4", "target"], ["target"])
    assert scores.loc[0, "total_pearson"] > 0.95
    assert math.isclose(scores.loc[0, "specific_partial_pearson"], 1.0, abs_tol=1e-12)
    assert scores.loc[0, "n_genes"] == 4


def test_other_lines_mean_has_undefined_specific_residual():
    common = np.array([[1.0, 2.0, 0.0, -1.0]])
    truth = np.array([[2.0, 1.0, 0.5, -1.5]])
    scores = _score_pairs(common, truth, common, ["a", "b", "c", "d"], ["p"])
    assert math.isfinite(scores.loc[0, "total_pearson"])
    assert math.isclose(scores.loc[0, "common_pearson"], 1.0, abs_tol=1e-12)
    assert math.isnan(scores.loc[0, "specific_partial_pearson"])
