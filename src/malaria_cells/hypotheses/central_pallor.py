"""Геометрический показатель для исследования центрального просветления."""

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt

from ..images import Cell

CORE_DEPTH_FRACTION = 0.5


def regions(cell: Cell) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Маски центра и периферии для измерения и визуальной проверки."""
    distance = distance_transform_edt(np.pad(cell.mask, 1))[1:-1, 1:-1]
    core = cell.mask & (distance > CORE_DEPTH_FRACTION * distance.max())
    periphery = cell.mask & ~core
    return core, periphery


def extract(cell: Cell) -> dict[str, float]:
    """Разность яркости глубокой внутренней области и остальной части маски."""
    core, periphery = regions(cell)
    if not core.any() or not periphery.any():
        return {"center_periphery_difference": 0.0, "center_periphery_valid": 0.0}

    gray = cell.gray
    return {
        "center_periphery_difference": float(gray[core].mean() - gray[periphery].mean()),
        "center_periphery_valid": 1.0,
    }
