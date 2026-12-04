import numpy as np
from analysis import build_error_curve, find_minimum_k


def test_error_decreases_with_rank():
    image = np.arange(1, 26, dtype=float).reshape(5, 5)
    ks, errors = build_error_curve(image)
    assert len(ks) == 5
    assert errors[-1] < 1e-10
    assert all(errors[i] >= errors[i + 1] - 1e-10 for i in range(len(errors)-1))


def test_minimum_k_for_zero_matrix():
    k, error = find_minimum_k(np.zeros((3, 3)), 0.05)
    assert k == 1
    assert error == 0
