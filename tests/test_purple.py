"""Проверки доли фиолетовых пикселей на известных цветах."""

import numpy as np
import pytest

from malaria_cells.hypotheses.purple import extract
from malaria_cells.images import Cell

KEYS = {
    "purple_hue_fraction",
    "purple_hue_dark_fraction",
    "purple_hue_wide_fraction",
}


def single_pixel(rgb: tuple[int, int, int]) -> Cell:
    pixels = np.array([[rgb]], dtype=np.uint8)
    return Cell(pixels, np.ones((1, 1), dtype=bool))


@pytest.mark.parametrize(
    ("rgb", "purple", "dark", "wide"),
    [
        ((200, 0, 200), 1.0, 0.0, 1.0),
        ((75, 0, 130), 1.0, 1.0, 1.0),
        ((0, 0, 200), 0.0, 0.0, 1.0),
        ((255, 0, 255), 0.0, 0.0, 0.0),
        ((230, 0, 230), 0.0, 0.0, 0.0),
        ((229, 0, 229), 1.0, 0.0, 1.0),
        ((0, 0, 255), 0.0, 0.0, 0.0),
        ((255, 0, 0), 0.0, 0.0, 0.0),
        ((0, 255, 0), 0.0, 0.0, 0.0),
        ((255, 255, 255), 0.0, 0.0, 0.0),
        ((0, 0, 0), 0.0, 0.0, 0.0),
    ],
)
def test_known_colors(rgb, purple, dark, wide):
    assert extract(single_pixel(rgb)) == pytest.approx(
        {
            "purple_hue_fraction": purple,
            "purple_hue_dark_fraction": dark,
            "purple_hue_wide_fraction": wide,
        }
    )


def test_bright_pixels_are_excluded_from_all_features():
    values = extract(single_pixel((255, 0, 255)))
    assert all(value == 0.0 for value in values.values())


def test_fraction_is_counted_only_inside_the_mask():
    rgb = np.array([[[200, 0, 200], [200, 0, 200]]], dtype=np.uint8)
    values = extract(Cell(rgb, np.array([[True, False]])))
    assert values["purple_hue_fraction"] == 1.0


def test_fraction_is_share_of_masked_pixels():
    rgb = np.array([[[200, 0, 200], [200, 0, 200], [255, 255, 255], [0, 0, 0]]], dtype=np.uint8)
    values = extract(Cell(rgb, np.ones(rgb.shape[:2], dtype=bool)))
    assert values["purple_hue_fraction"] == pytest.approx(0.5)


def test_empty_mask_returns_fixed_zero_features():
    values = extract(Cell(np.zeros((2, 2, 3), dtype=np.uint8), np.zeros((2, 2), dtype=bool)))
    assert set(values) == KEYS
    assert all(value == 0.0 for value in values.values())


def test_cell_arrays_are_not_modified():
    cell = single_pixel((100, 40, 140))
    before_rgb, before_mask = cell.rgb.copy(), cell.mask.copy()
    cell.rgb.setflags(write=False)
    cell.mask.setflags(write=False)
    extract(cell)
    np.testing.assert_array_equal(cell.rgb, before_rgb)
    np.testing.assert_array_equal(cell.mask, before_mask)
