"""Гипотеза о менее гладком контуре заражённых клеток."""

from math import pi

import numpy as np
from skimage.measure import regionprops

from ..images import Cell


def extract(cell: Cell) -> dict[str, float]:
    """Измеряем выпуклость и округлость маски по площади и периметру Крофтона."""
    (body,) = regionprops(cell.mask.astype(np.uint8))
    circularity = 4 * pi * body.area / body.perimeter_crofton**2
    return {
        "solidity": float(body.solidity),
        "circularity": min(1.0, float(circularity)),
    }
