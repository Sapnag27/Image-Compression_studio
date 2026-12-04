import numpy as np
from PIL import Image
from image_utils import to_grayscale, resize_image


def test_grayscale_input_stays_2d():
    image = np.zeros((4, 5), dtype=np.uint8)
    assert to_grayscale(image).shape == (4, 5)


def test_rgb_converts_to_grayscale():
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    result = to_grayscale(image)
    assert result.shape == (4, 5)
    assert result.dtype == np.uint8


def test_resize_preserves_small_image():
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    result = resize_image(image, 100)
    assert result.shape == image.shape
