"""Проверки RMS-контраста без влияния фона и средней яркости."""

import numpy as np
import pytest

from malaria_cells.hypotheses.rms_contrast import extract
from malaria_cells.images import Cell


@pytest.mark.parametrize("shape", [(1, 1), (3, 5)])
def test_uniform_cell_has_zero_contrast(shape):
    cell = Cell(np.full((*shape, 3), 128, dtype=np.uint8), np.ones(shape, dtype=bool))
    assert extract(cell)["rms_contrast"] == pytest.approx(0, abs=1e-15)


def test_known_contrast_excludes_background():
    rgb = np.repeat(np.array([[50, 150, 255]], dtype=np.uint8)[..., None], 3, axis=2)
    cell = Cell(rgb, np.array([[True, True, False]]))
    assert extract(cell) == {"rms_contrast": pytest.approx(50 / 255)}


def test_equal_mean_does_not_imply_equal_contrast():
    mask = np.ones((1, 2), dtype=bool)
    uniform = Cell(np.full((1, 2, 3), 100, dtype=np.uint8), mask)
    varied = Cell(np.array([[[50] * 3, [150] * 3]], dtype=np.uint8), mask)
    assert extract(varied)["rms_contrast"] > extract(uniform)["rms_contrast"]


def test_additive_brightness_shift_preserves_contrast():
    rgb = np.array([[[20] * 3, [100] * 3, [160] * 3]], dtype=np.uint8)
    mask = np.ones((1, 3), dtype=bool)
    assert extract(Cell(rgb, mask))["rms_contrast"] == pytest.approx(
        extract(Cell(rgb + 30, mask))["rms_contrast"]
    )
