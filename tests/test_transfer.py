import numpy as np

from vcc_core.transfer import _loss_and_gradient, fit_parameters, neighbour_weights


def test_exact_eight_parameter_gradient_matches_central_difference():
    rng = np.random.default_rng(2)
    similarities = rng.normal(size=(7, 5, 5)).astype(np.float32)
    for matrix in similarities:
        np.fill_diagonal(matrix, 0)
    response = rng.normal(size=(5, 4)).astype(np.float32)
    theta = np.r_[np.zeros(7, dtype=np.float32), np.float32(np.log(0.05))]
    _, analytic = _loss_and_gradient(theta, similarities, response)
    epsilon = 1e-3
    for index in range(8):
        plus, minus = theta.copy(), theta.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        numeric = (
            _loss_and_gradient(plus, similarities, response)[0]
            - _loss_and_gradient(minus, similarities, response)[0]
        ) / (2 * epsilon)
        assert np.isclose(analytic[index], numeric, atol=1e-4), index


def test_fit_returns_seven_normalized_weights_and_one_positive_temperature():
    # Seven sources; strong donor responses make the softmax neighbour rule learnable.
    rng = np.random.default_rng(4)
    n = 12
    response = rng.normal(size=(n, 8)).astype(np.float32)
    similarities = []
    for source in range(7):
        if source == 2:
            logits = response @ response.T / 4
        else:
            logits = rng.normal(size=(n, n)).astype(np.float32) * 0.01
        similarities.append(logits)
    fitted = fit_parameters(np.stack(similarities), response, steps=8)
    assert len(fitted.weights) == 7
    assert np.isclose(sum(fitted.weights), 1.0)
    assert fitted.temperature > 0
    assert fitted.manifest()["n_learned_scalars"] == 8


def test_target_weights_are_a_probability_distribution():
    similarities = np.repeat(np.eye(5, dtype=np.float32)[None], 7, axis=0)
    from vcc_core.transfer import LearnedParameters

    fitted = LearnedParameters((1 / 7,) * 7, 0.05)
    weights = neighbour_weights(similarities, fitted, [3, 4], [0, 1])
    assert np.allclose(weights.sum(axis=1), 1.0)
    # Donor and target indices are disjoint here; all donor neighbours remain eligible.
    assert np.all(weights > 0)
