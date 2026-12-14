"""Гипотеза о площади и кучности тёмно-фиолетовых пятен."""

import numpy as np
from skimage.measure import label

from ..images import Cell

DARK_PURPLE_INTERVAL = (0.006, 0.94)
BRIGHTNESS_RATIO = 0.85


def extract(cell: Cell) -> dict[str, float]:
    """Оцениваем площадь пятен, попадание в интервал и долю крупнейшего пятна."""
    red, green, blue = cell.rgb.transpose(2, 0, 1)
    threshold = BRIGHTNESS_RATIO * np.median(cell.gray[cell.mask])
    spots = cell.mask & (cell.gray <= threshold) & (red > green) & (blue > green)
    components = label(spots, connectivity=2)
    sizes = np.bincount(components.ravel())[1:]
    area = int(sizes.sum())
    fraction = area / int(np.count_nonzero(cell.mask))
    lower, upper = DARK_PURPLE_INTERVAL
    return {
        "dark_purple_fraction": fraction,
        "dark_purple_in_range": float(lower <= fraction <= upper),
        "largest_spot_share": float(sizes.max() / area) if area else 0.0,
    }
