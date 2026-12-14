"""Проверки энтропии на клетках с известными значениями яркости."""

import numpy as np
import pytest

from malaria_cells.hypotheses.entropy import extract
from malaria_cells.images import Cell

KEYS = {
    "gray_entropy",
    "gray_entropy_norm",
    "red_entropy",
    "green_entropy",
    "blue_entropy",
}


def make_cell(gray: np.ndarray, mask: np.ndarray | None = None) -> Cell:
    gray = np.asarray(gray, dtype=np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    if mask is None:
        mask = np.ones(gray.shape, dtype=bool)
    return Cell(rgb, np.asarray(mask, dtype=bool))


def test_fixed_keys_and_zero_entropy_for_constant_cell():
    values = extract(make_cell(np.full((4, 4), 128)))
    assert set(values) == KEYS
    assert values == dict.fromkeys(KEYS, 0.0)


def test_two_equally_frequent_values_give_one_bit():
    values = extract(make_cell([[0, 255]]))
    assert values["gray_entropy"] == pytest.approx(1.0)
    assert values["gray_entropy_norm"] == pytest.approx(1 / 8)


def test_background_values_are_excluded():
    values = extract(make_cell([[10, 20, 30]], mask=[[True, False, False]]))
    assert values["gray_entropy"] == values["gray_entropy_norm"] == 0.0


def test_single_pixel_has_zero_entropy():
    values = extract(make_cell([[255]]))
    assert set(values) == KEYS
    assert all(value == 0.0 for value in values.values())


def test_channels_use_their_own_histograms():
    rgb = np.array([[[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    values = extract(Cell(rgb, np.ones(rgb.shape[:2], dtype=bool)))
    expected = -0.25 * np.log2(0.25) - 0.75 * np.log2(0.75)
    for name in ("red_entropy", "green_entropy", "blue_entropy"):
        assert values[name] == pytest.approx(expected)


def test_cell_arrays_are_not_modified():
    cell = make_cell([[0, 64], [128, 255]])
    before_rgb, before_mask = cell.rgb.copy(), cell.mask.copy()
    cell.rgb.setflags(write=False)
    cell.mask.setflags(write=False)
    extract(cell)
    np.testing.assert_array_equal(cell.rgb, before_rgb)
    np.testing.assert_array_equal(cell.mask, before_mask)
