import numpy as np
from PIL import Image, ImageDraw, ImageOps

from hcr.preprocess import BOX, SIZE, to_emnist


def seven(width=14):
    image = Image.new("L", (240, 320), 255)
    ImageDraw.Draw(image).line([(40, 50), (190, 50), (100, 280)], fill=0, width=width, joint="curve")
    return image


def ink_box(pixels):
    mask = pixels > 0.2
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    return rows[0], rows[-1], cols[0], cols[-1]


def test_output_shape_and_range():
    pixels = to_emnist(seven())
    assert pixels.shape == (SIZE, SIZE)
    assert pixels.min() >= 0 and pixels.max() == 1


def test_character_is_scaled_and_centered():
    top, bottom, left, right = ink_box(to_emnist(seven()))
    assert abs((bottom - top + 1) - BOX) <= 1
    assert abs((top + bottom) / 2 - (SIZE - 1) / 2) <= 1
    assert abs((left + right) / 2 - (SIZE - 1) / 2) <= 1


def test_dark_and_light_backgrounds_match():
    light = to_emnist(seven())
    dark = to_emnist(ImageOps.invert(seven()))
    assert np.abs(light - dark).max() < 1e-6


def test_thin_strokes_are_thickened():
    thin = to_emnist(seven(width=3))
    thick = to_emnist(seven(width=14))
    assert (thin > 0.5).sum() > 0.6 * (thick > 0.5).sum()


def test_blank_image():
    assert not to_emnist(Image.new("L", (64, 64), 255)).any()
