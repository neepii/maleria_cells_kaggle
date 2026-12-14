"""Проверки LBP-гистограммы на синтетических клетках."""

import numpy as np
import pytest

from malaria_cells.hypotheses.lbp import extract
from malaria_cells.images import Cell

KEYS = {f"lbp_{index}" for index in range(10)}


def make_cell(gray: np.ndarray, mask: np.ndarray | None = None) -> Cell:
    gray = np.asarray(gray, dtype=np.uint8)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    if mask is None:
        mask = np.ones(gray.shape, dtype=bool)
    return Cell(rgb, np.asarray(mask, dtype=bool))


def patterned_cell() -> Cell:
    gray = np.zeros((9, 9), dtype=np.uint8)
    gray[2:7, 2:7] = np.arange(1, 26, dtype=np.uint8).reshape(5, 5) * 10
    mask = np.zeros((9, 9), dtype=bool)
    mask[2:7, 2:7] = True
    return make_cell(gray, mask)


def test_fixed_keys_and_small_cells_are_zero():
    for shape in ((1, 1), (2, 2), (1, 5)):
        values = extract(make_cell(np.full(shape, 128)))
        assert set(values) == KEYS
        assert all(value == 0.0 for value in values.values())


def test_histogram_is_normalized():
    values = extract(patterned_cell())
    assert sum(values.values()) == pytest.approx(1.0)
    assert all(value >= 0.0 for value in values.values())
    assert max(values.values()) > 0.0


def test_uniform_cell_has_a_normalized_histogram():
    values = extract(make_cell(np.full((9, 9), 128)))
    assert sum(values.values()) == pytest.approx(1.0)
    assert 0.0 < max(values.values()) <= 1.0


def test_background_padding_does_not_change_the_histogram():
    cell = patterned_cell()
    padded = Cell(
        np.pad(cell.rgb, ((3, 4), (2, 5), (0, 0)), constant_values=255),
        np.pad(cell.mask, ((3, 4), (2, 5))),
    )
    assert extract(padded) == pytest.approx(extract(cell))


def test_background_values_outside_mask_are_ignored():
    gray = np.zeros((9, 9), dtype=np.uint8)
    mask = np.zeros((9, 9), dtype=bool)
    gray[2:7, 2:7] = 90
    mask[2:7, 2:7] = True
    noisy = gray.copy()
    noisy[~mask] = 255
    assert extract(make_cell(gray, mask)) == pytest.approx(extract(make_cell(noisy, mask)))


def test_cell_arrays_are_not_modified():
    cell = patterned_cell()
    before_rgb, before_mask = cell.rgb.copy(), cell.mask.copy()
    cell.rgb.setflags(write=False)
    cell.mask.setflags(write=False)
    extract(cell)
    np.testing.assert_array_equal(cell.rgb, before_rgb)
    np.testing.assert_array_equal(cell.mask, before_mask)
