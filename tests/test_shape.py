import numpy as np
import pytest

from malaria_cells.hypotheses.shape import extract
from malaria_cells.images import Cell


def from_mask(mask):
    rgb = np.repeat(mask[:, :, None], 3, axis=2).astype(np.uint8)
    return Cell(rgb, mask)


def test_notch_reduces_solidity_and_circularity():
    square = np.ones((20, 20), dtype=bool)
    smooth = extract(from_mask(square))
    square[:10, 8:12] = False
    notched = extract(from_mask(square))
    assert smooth["solidity"] == 1
    assert notched["solidity"] == pytest.approx(0.9)
    assert smooth["circularity"] == pytest.approx(0.90, abs=0.01)
    assert 0 < notched["circularity"] < smooth["circularity"] < 1


def test_single_pixel_is_compact():
    features = extract(from_mask(np.ones((1, 1), dtype=bool)))
    assert features["solidity"] == features["circularity"] == 1
