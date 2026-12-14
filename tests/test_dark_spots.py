import numpy as np
import pytest

from malaria_cells.hypotheses.dark_spots import extract
from malaria_cells.images import Cell

PURPLE = (100, 40, 120)


def test_spot_mask_includes_half_brightness():
    # У первого пикселя яркость ровно 0,5, у второго чуть выше.
    rgb = np.array([[(124, 117, 242), (125, 117, 242)]], dtype=np.uint8)
    assert extract(Cell(rgb, rgb.any(axis=2)))["dark_purple_fraction"] == 0.5


def test_spot_fraction_counts_only_dark_purple_inside_the_cell():
    rgb = np.array(
        [[PURPLE, (230, 190, 240), (60, 60, 90), (90, 60, 60), (0, 0, 0)]],
        dtype=np.uint8,
    )
    features = extract(Cell(rgb, rgb.any(axis=2)))
    assert features["dark_purple_fraction"] == 1 / 4


@pytest.mark.parametrize(
    ("spots", "share"),
    [([], 0), ([(0, 0), (1, 1), (2, 2)], 1), ([(0, 0), (1, 1), (3, 3)], 2 / 3)],
)
def test_largest_spot_share_measures_clustering_at_equal_area(spots, share):
    rgb = np.full((4, 4, 3), 200, dtype=np.uint8)
    for point in spots:
        rgb[point] = PURPLE
    features = extract(Cell(rgb, rgb.any(axis=2)))
    assert features["dark_purple_fraction"] == len(spots) / 16
    assert features["largest_spot_share"] == share


@pytest.mark.parametrize(
    ("area", "expected"), [(0, 0), (2, 0), (3, 1), (470, 1), (471, 0), (500, 0)]
)
def test_dark_purple_interval_includes_both_endpoints(area, expected):
    rgb = np.full((20, 25, 3), 200, dtype=np.uint8)
    rgb.reshape(-1, 3)[:area] = PURPLE
    features = extract(Cell(rgb, rgb.any(axis=2)))
    assert features["dark_purple_in_range"] == expected
