import numpy as np
import pytest

from malaria_cells.hypotheses.dark_spots import extract
from malaria_cells.images import Cell

PURPLE = (100, 40, 120)


@pytest.mark.parametrize("scale", [1, 2])
def test_spots_relative_to_cell_brightness_ignore_padding(scale):
    rgb = np.full((1, 5, 3), (120, 100, 120), dtype=np.uint8)
    rgb[0, 0] = (100, 70, 100)
    rgb[0, 1] = (110, 90, 110)
    rgb = np.pad(rgb * scale, ((0, 0), (0, 6), (0, 0)))
    assert extract(Cell(rgb, rgb.any(axis=2)))["dark_purple_fraction"] == 1 / 5


def test_uniform_purple_cell_has_no_dark_spots():
    rgb = np.full((5, 5, 3), PURPLE, dtype=np.uint8)
    assert extract(Cell(rgb, rgb.any(axis=2)))["dark_purple_fraction"] == 0


def test_spot_fraction_counts_only_dark_purple_inside_the_cell():
    rgb = np.array(
        [[PURPLE, (230, 190, 240), (60, 60, 90), (90, 60, 60), (0, 0, 0)] + [(200, 200, 200)] * 3],
        dtype=np.uint8,
    )
    features = extract(Cell(rgb, rgb.any(axis=2)))
    assert features["dark_purple_fraction"] == 1 / 7


@pytest.mark.parametrize(
    ("spots", "density"),
    [
        ([], 0),
        ([(1, 1)], 0),
        ([(0, 0), (0, 3), (3, 0), (3, 3)], 0),
        ([(0, 0), (1, 1)], 1 / 8),
        ([(0, 1), (1, 0)], 1 / 8),
        ([(0, 0), (0, 1), (3, 3)], 2 / 24),
        ([(0, 0), (0, 1), (0, 2), (0, 3)], 1.5 / 8),
        ([(0, 0), (0, 1), (1, 0), (1, 1)], 3 / 8),
    ],
)
def test_local_density_counts_eight_neighbors_without_self(spots, density):
    rgb = np.full((4, 4, 3), 200, dtype=np.uint8)
    for point in spots:
        rgb[point] = PURPLE
    features = extract(Cell(rgb, rgb.any(axis=2)))
    assert features == {
        "dark_purple_fraction": len(spots) / 16,
        "dark_purple_in_range": float(bool(spots)),
        "local_density": density,
    }


@pytest.mark.parametrize(("area", "expected"), [(0, 0), (2, 0), (3, 1), (4, 1), (250, 1)])
def test_dark_purple_interval_includes_lower_endpoint(area, expected):
    rgb = np.full((20, 25, 3), 200, dtype=np.uint8)
    rgb.reshape(-1, 3)[:area] = PURPLE
    features = extract(Cell(rgb, rgb.any(axis=2)))
    assert features["dark_purple_in_range"] == expected
