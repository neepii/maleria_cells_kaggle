"""Проверки геометрического показателя центрального просветления."""

import numpy as np
import pytest

from malaria_cells.hypotheses.central_pallor import extract
from malaria_cells.images import Cell


def square_cell(center: int, periphery: int) -> Cell:
    rgb = np.full((5, 5, 3), periphery, dtype=np.uint8)
    rgb[1:4, 1:4] = center
    return Cell(rgb, np.ones((5, 5), dtype=bool))


@pytest.mark.parametrize(("center", "periphery"), [(200, 100), (100, 200), (128, 128)])
def test_known_center_and_periphery(center, periphery):
    assert extract(square_cell(center, periphery)) == {
        "center_periphery_difference": pytest.approx((center - periphery) / 255),
        "center_periphery_valid": 1.0,
    }


def test_position_and_background_do_not_change_pallor():
    cell = square_cell(200, 100)
    padded = Cell(
        np.pad(cell.rgb, ((2, 4), (1, 5), (0, 0)), constant_values=255),
        np.pad(cell.mask, ((2, 4), (1, 5))),
    )
    assert extract(padded) == extract(cell)


def test_quarter_turn_does_not_change_pallor():
    cell = square_cell(200, 100)
    rgb = cell.rgb.copy()
    rgb[0, :2] = 50
    assert extract(Cell(np.rot90(rgb), np.rot90(cell.mask))) == pytest.approx(
        extract(Cell(rgb, cell.mask))
    )


@pytest.mark.parametrize("shape", [(1, 1), (1, 5), (5, 1)])
def test_cell_without_separate_regions_is_marked_invalid(shape):
    cell = Cell(np.full((*shape, 3), 128, dtype=np.uint8), np.ones(shape, dtype=bool))
    assert extract(cell) == {"center_periphery_difference": 0.0, "center_periphery_valid": 0.0}
