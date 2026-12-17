"""Проверки общего представления яркости клетки."""

import numpy as np
import pytest

from malaria_cells import images
from malaria_cells.features import extract_features
from malaria_cells.images import Cell


def test_gray_is_normalized_and_preserves_geometry():
    rgb = np.array([[(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 0, 0)]], dtype=np.uint8)
    cell = Cell(rgb, rgb.any(axis=2))
    assert cell.gray.shape == cell.mask.shape
    assert cell.gray.dtype == np.float64
    np.testing.assert_allclose(cell.gray, [[0.2125, 0.7154, 0.0721, 0]])


def test_extractors_share_one_gray_conversion(monkeypatch):
    rgb = np.full((5, 5, 3), 128, dtype=np.uint8)
    cell = Cell(rgb, np.ones((5, 5), dtype=bool))
    convert = images.rgb2gray
    calls = []

    def counted(array):
        calls.append(array)
        return convert(array)

    monkeypatch.setattr(images, "rgb2gray", counted)
    assert not calls
    first = extract_features(cell)
    gray = cell.gray
    second = extract_features(cell)
    assert len(calls) == 1
    assert cell.gray is gray
    assert first == second
    assert first["mean_brightness"] == pytest.approx(128 / 255)


def test_hsv_is_available_without_changing_cell_constructor():
    rgb = np.array([[(255, 0, 0), (0, 255, 0), (128, 128, 128)]], dtype=np.uint8)
    before = rgb.copy()
    cell = Cell(rgb, rgb.any(axis=2))
    np.testing.assert_array_equal(cell.hsv, [[[0, 255, 255], [85, 255, 255], [0, 0, 128]]])
    assert cell.hsv.dtype == np.uint8
    assert cell.hsv is cell.hsv
    np.testing.assert_array_equal(rgb, before)
