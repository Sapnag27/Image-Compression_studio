"""Image loading and preprocessing helpers."""
import numpy as np
from PIL import Image, ImageOps


def load_image(file_obj):
    """Load a file-like image object as an RGB uint8 NumPy array."""
    image = Image.open(file_obj)
    image = ImageOps.exif_transpose(image).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def to_grayscale(image: np.ndarray):
    """Convert a grayscale or RGB array to a 2-D grayscale uint8 matrix."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        return np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("Expected a 2-D grayscale or 3-channel RGB image.")
    rgb = arr[:, :, :3].astype(np.float64)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    return np.clip(gray, 0, 255).astype(np.uint8)


def resize_image(image: np.ndarray, max_dimension: int):
    """Resize while preserving aspect ratio; do not enlarge small images."""
    if max_dimension <= 0:
        raise ValueError("max_dimension must be positive.")
    arr = np.asarray(image)
    height, width = arr.shape[:2]
    scale = min(1.0, max_dimension / max(height, width))
    if scale == 1.0:
        return arr
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return np.asarray(Image.fromarray(arr).resize(new_size, Image.Resampling.LANCZOS))
