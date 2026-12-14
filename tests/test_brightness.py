"""Проверяем асимметрию на клетках с известной яркостью."""

import numpy as np
import pytest

from malaria_cells.hypotheses.brightness import extract
from malaria_cells.images import Cell


def grayscale(rows):
    gray = np.asarray(rows, dtype=np.uint8)
    return Cell(np.repeat(gray[:, :, None], 3, axis=2), gray > 0)


def test_brightness_asymmetry_uses_opposite_pixels_inside_the_cell():
    symmetric = grayscale([[0, 50, 200, 0, 0], [0, 200, 50, 0, 0]])
    assert extract(symmetric)["brightness_asymmetry"] == 0

    spot = grayscale([[0, 50, 200, 0, 0], [0, 200, 200, 0, 0]])
    assert extract(spot)["brightness_asymmetry"] == pytest.approx(75 / 255)

    uneven_outline = grayscale([[100, 100, 100], [100, 100, 0]])
    assert extract(uneven_outline)["brightness_asymmetry"] == 0

    no_pairs = grayscale([[0, 100, 0, 0], [100, 100, 0, 100], [0, 0, 0, 0], [0, 100, 0, 0]])
    assert extract(no_pairs)["brightness_asymmetry"] == 0
