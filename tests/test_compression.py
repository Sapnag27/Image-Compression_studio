import numpy as np
import pytest
from svd_engine import compress_grayscale, compress_rgb, estimate_storage


def test_full_rank_reconstructs_matrix():
    matrix = np.array([[1., 2.], [3., 4.]])
    rebuilt, info = compress_grayscale(matrix, 2)
    assert np.allclose(rebuilt, matrix)
    assert info["relative_error"] < 1e-10


def test_rank_one_has_valid_shape_and_error():
    matrix = np.arange(1, 17, dtype=float).reshape(4, 4)
    rebuilt, info = compress_grayscale(matrix, 1)
    assert rebuilt.shape == matrix.shape
    assert info["error"] >= 0


def test_invalid_k_raises():
    with pytest.raises(ValueError):
        compress_grayscale(np.ones((3, 3)), 0)


def test_rgb_returns_three_channels():
    image = np.zeros((5, 6, 3), dtype=np.uint8)
    rebuilt, info = compress_rgb(image, 2)
    assert rebuilt.shape == image.shape
    assert len(info["channel_errors"]) == 3


def test_storage_estimate():
    original, compressed = estimate_storage(10, 20, 2)
    assert original == 200
    assert compressed == 2 * (10 + 20 + 1)
