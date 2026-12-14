"""Единая шкала яркости для признаков клетки."""

import numpy as np
from numpy.typing import NDArray
from skimage.color import rgb2gray

from ..images import Cell


def brightness(cell: Cell) -> NDArray[np.float64]:
    """Взвешенная сумма RGB в [0, 1], без нормализации отдельной клетки."""
    return rgb2gray(cell.rgb)
