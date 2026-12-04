"""Analysis helpers for SVD image compression."""
import numpy as np


def build_singular_values(image):
    """Compute singular values for a 2-D image matrix."""
    matrix = np.asarray(image, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("Expected a 2-D matrix.")
    return np.linalg.svd(matrix, compute_uv=False)


def build_error_curve(image, U=None, s=None, Vt=None):
    """Return k values and relative Frobenius errors for all possible ranks."""
    matrix = np.asarray(image, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("Expected a 2-D matrix.")
    if U is None or s is None or Vt is None:
        U, s, Vt = np.linalg.svd(matrix, full_matrices=False)
    max_k = len(s)
    denominator = np.linalg.norm(matrix, ord="fro")
    ks, errors = [], []
    for k in range(1, max_k + 1):
        approx = (U[:, :k] * s[:k]) @ Vt[:k, :]
        error = np.linalg.norm(matrix - approx, ord="fro")
        ks.append(k)
        errors.append(float(error / denominator) if denominator else 0.0)
    return ks, errors


def find_minimum_k(image, max_relative_error: float):
    """Find the smallest k whose relative Frobenius error meets the target."""
    if not 0 <= max_relative_error <= 1:
        raise ValueError("max_relative_error must be between 0 and 1.")
    ks, errors = build_error_curve(image)
    for k, error in zip(ks, errors):
        if error <= max_relative_error:
            return k, error
    return None, None
