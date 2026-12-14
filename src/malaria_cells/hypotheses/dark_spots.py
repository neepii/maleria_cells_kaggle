"""Гипотеза о площади и кучности тёмно-фиолетовых пятен."""

import numpy as np
from numpy.typing import NDArray

from ..images import Cell

DARK_PURPLE_INTERVAL = (0.006, 0.94)
BRIGHTNESS_RATIO = 0.85


def _local_density(spots: NDArray[np.bool_], area: int) -> float:
    """Средняя доля тёмных пикселей среди восьми соседей каждого тёмного пикселя."""
    if area < 2:
        return 0.0
    # Четыре направления дают каждую пару один раз. Соседство взаимно.
    pairs = (
        np.count_nonzero(spots[:, :-1] & spots[:, 1:])
        + np.count_nonzero(spots[:-1, :] & spots[1:, :])
        + np.count_nonzero(spots[:-1, :-1] & spots[1:, 1:])
        + np.count_nonzero(spots[:-1, 1:] & spots[1:, :-1])
    )
    return 2 * pairs / (8 * area)


def extract(cell: Cell) -> dict[str, float]:
    """Оцениваем долю тёмных пикселей, попадание в интервал и локальную плотность."""
    red, green, blue = cell.rgb.transpose(2, 0, 1)
    threshold = BRIGHTNESS_RATIO * np.median(cell.gray[cell.mask])
    spots = cell.mask & (cell.gray <= threshold) & (red > green) & (blue > green)
    area = int(np.count_nonzero(spots))
    fraction = area / int(np.count_nonzero(cell.mask))
    lower, upper = DARK_PURPLE_INTERVAL
    return {
        "dark_purple_fraction": fraction,
        "dark_purple_in_range": float(lower <= fraction <= upper),
        "local_density": _local_density(spots, area),
    }
