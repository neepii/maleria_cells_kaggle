"""Проверки средней яркости на изображениях с известными цветами."""

import numpy as np
import pytest

from malaria_cells.hypotheses.mean_brightness import extract
from malaria_cells.images import Cell


def test_weighted_rgb_and_mask():
    rgb = np.array([[(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)]], dtype=np.uint8)
    cell = Cell(rgb, np.array([[True, True, True, False]]))
    assert extract(cell) == {"mean_brightness": pytest.approx(1 / 3)}


@pytest.mark.parametrize("value", [1, 64, 128, 255])
def test_single_pixel_preserves_absolute_brightness(value):
    cell = Cell(np.full((1, 1, 3), value, dtype=np.uint8), np.ones((1, 1), dtype=bool))
    assert extract(cell) == {"mean_brightness": pytest.approx(value / 255)}


def test_red_and_green_have_different_weights():
    mask = np.ones((1, 1), dtype=bool)
    red = Cell(np.array([[[255, 0, 0]]], dtype=np.uint8), mask)
    green = Cell(np.array([[[0, 255, 0]]], dtype=np.uint8), mask)
    assert extract(red)["mean_brightness"] == pytest.approx(0.2125)
    assert extract(green)["mean_brightness"] == pytest.approx(0.7154)
