"""Гипотеза: энтропия текстуры выше у заражённых клеток."""

import numpy as np
from skimage.color import rgb2gray

from ..images import Cell

BINS = 256
LOG_BINS = float(np.log2(BINS))


def _entropy(values: np.ndarray) -> float:
    """Shannon entropy в битах для массива значений в диапазоне 0..255."""
    if values.size == 0:
        return 0.0
    counts = np.bincount(values, minlength=BINS)
    probabilities = counts[counts > 0] / values.size
    return float(-(probabilities * np.log2(probabilities)).sum())


def _quantize(gray: np.ndarray) -> np.ndarray:
    """Переводим яркость из [0, 1] в те же 256 уровней, что и каналы RGB."""
    return np.clip(np.rint(gray * 255), 0, 255).astype(np.uint8)


def extract(cell: Cell) -> dict[str, float]:
    """Считаем энтропию яркости и каналов только по пикселям клетки."""
    if not cell.mask.any():
        return {
            "gray_entropy": 0.0,
            "gray_entropy_norm": 0.0,
            "red_entropy": 0.0,
            "green_entropy": 0.0,
            "blue_entropy": 0.0,
        }

    gray = _quantize(rgb2gray(cell.rgb))
    gray_entropy = _entropy(gray[cell.mask])
    red, green, blue = cell.rgb.transpose(2, 0, 1)
    return {
        "gray_entropy": gray_entropy,
        "gray_entropy_norm": gray_entropy / LOG_BINS,
        "red_entropy": _entropy(red[cell.mask]),
        "green_entropy": _entropy(green[cell.mask]),
        "blue_entropy": _entropy(blue[cell.mask]),
    }
