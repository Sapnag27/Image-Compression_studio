"""SVD-based grayscale and RGB image compression utilities."""
import numpy as np


def compress_grayscale(image: np.ndarray, k: int):
    """Return rank-k reconstruction and diagnostic information for a 2-D image."""
    matrix = np.asarray(image, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("compress_grayscale expects a 2-D grayscale matrix.")
    if matrix.size == 0:
        raise ValueError("Image matrix cannot be empty.")
    max_k = min(matrix.shape)
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= max_k:
        raise ValueError(f"k must be an integer between 1 and {max_k}.")

    U, s, Vt = np.linalg.svd(matrix, full_matrices=False)
    reconstruction = (U[:, :k] * s[:k]) @ Vt[:k, :]
    error = float(np.linalg.norm(matrix - reconstruction, ord="fro"))
    norm = float(np.linalg.norm(matrix, ord="fro"))
    relative_error = error / norm if norm else 0.0

    info = {
        "U": U, "s": s, "Vt": Vt,
        "singular_values": s,
        "error": error,
        "relative_error": relative_error,
        "stored_values": int(k * (matrix.shape[0] + matrix.shape[1] + 1)),
        "original_values": int(matrix.shape[0] * matrix.shape[1]),
    }
    return reconstruction, info


def compress_rgb(image: np.ndarray, k: int):
    """Compress RGB image by applying SVD independently to its three channels."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("Expected a grayscale or RGB image.")
    arr = arr[:, :, :3].astype(np.float64)

    channels = []
    singular_values = []
    channel_errors = []
    stored = 0
    original = 0
    for channel_index in range(3):
        reconstructed, info = compress_grayscale(arr[:, :, channel_index], k)
        channels.append(reconstructed)
        singular_values.append(info["singular_values"])
        channel_errors.append(info["relative_error"])
        stored += info["stored_values"]
        original += info["original_values"]

    result = np.stack(channels, axis=-1)
    return result, {
        "singular_values": singular_values[0],
        "channel_singular_values": singular_values,
        "channel_errors": channel_errors,
        "stored_values": stored,
        "original_values": original,
    }


def estimate_storage(height: int, width: int, k: int, channels: int = 1):
    """Return (original scalar count, low-rank scalar count)."""
    if min(height, width, k, channels) <= 0 or k > min(height, width):
        raise ValueError("Dimensions, channels and k must be positive; k cannot exceed min(height, width).")
    original = height * width * channels
    compressed = k * (height + width + 1) * channels
    return original, compressed
