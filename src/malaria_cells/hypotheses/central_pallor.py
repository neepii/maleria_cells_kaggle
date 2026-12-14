"""Гипотеза: центр заражённой клетки светлее периферии в меньшей степени."""

import numpy as np
from scipy.ndimage import distance_transform_edt

from ..images import Cell
from ._brightness import brightness

CORE_DEPTH_FRACTION = 0.5


def extract(cell: Cell) -> dict[str, float]:
    """Разность яркости глубокой внутренней области и остальной части маски."""
    distance = distance_transform_edt(np.pad(cell.mask, 1))[1:-1, 1:-1]
    core = cell.mask & (distance > CORE_DEPTH_FRACTION * distance.max())
    periphery = cell.mask & ~core
    if not core.any() or not periphery.any():
        return {"central_pallor": 0.0, "central_pallor_valid": 0.0}

    gray = brightness(cell)
    return {
        "central_pallor": float(gray[core].mean() - gray[periphery].mean()),
        "central_pallor_valid": 1.0,
    }
