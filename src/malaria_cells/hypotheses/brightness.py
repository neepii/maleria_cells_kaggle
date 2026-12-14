"""Гипотеза о меньшей симметрии яркости заражённых клеток."""

import numpy as np
from scipy.ndimage import find_objects

from ..images import Cell


def extract(cell: Cell) -> dict[str, float]:
    """Сравниваем яркость при повороте на 180° вокруг центра рамки клетки."""
    (box,) = find_objects(cell.mask, max_label=1)
    mask = cell.mask[box]
    gray = cell.gray[box]
    overlap = mask & mask[::-1, ::-1]
    difference = np.abs(gray - gray[::-1, ::-1])
    return {"brightness_asymmetry": float(difference[overlap].mean()) if overlap.any() else 0.0}
