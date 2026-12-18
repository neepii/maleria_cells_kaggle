"""Проверки признаков насыщенности на вырожденных изображениях."""

import numpy as np
import pytest

from malaria_cells.hypotheses.saturation import extract
from malaria_cells.images import Cell


def uniform_cell(shape: tuple[int, ...], color: tuple[int, int, int]) -> Cell:
    rgb = np.full((*shape, 3), color, dtype=np.uint8)
    return Cell(rgb, np.ones(shape, dtype=bool))


@pytest.mark.parametrize("shape", [(1, 1), (1, 5), (4, 3)])
def test_single_or_uniform_image_has_zero_spread(shape):
    values = extract(uniform_cell(shape, (160, 30, 90)))
    assert all(np.isfinite(value) for value in values.values())
    assert values["stddev_saturation"] == pytest.approx(0)
    assert values["zscore_saturation"] == pytest.approx(0)


def test_max_saturation_matches_pillow_scale():
    cell = uniform_cell((2, 2), (255, 0, 0))
    assert extract(cell)["max_saturation"] == pytest.approx(255)


def test_bright_outlier_raises_zscore():
    rgb = np.array([[[160, 30, 90]] * 4 + [[255, 0, 0]]], dtype=np.uint8)
    cell = Cell(rgb, np.ones((1, 5), dtype=bool))
    values = extract(cell)
    assert values["zscore_saturation"] > 0
    assert values["stddev_saturation"] > 0
