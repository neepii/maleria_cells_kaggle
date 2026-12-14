"""Гипотеза: LBP-гистограмма отличается между классами."""

import numpy as np
from skimage.color import rgb2gray
from skimage.feature import local_binary_pattern

from ..images import Cell

POINTS = 8
RADIUS = 1
METHOD = "uniform"
BINS = POINTS + 2


def _gray_for_lbp(cell: Cell) -> np.ndarray:
    """Заменяем фон медианой клетки, чтобы край маски не зависел от чёрного фона."""
    gray = rgb2gray(cell.rgb)
    if cell.mask.all():
        return gray
    filled = gray.copy()
    filled[~cell.mask] = np.median(gray[cell.mask])
    return filled


def _empty_features() -> dict[str, float]:
    return {f"lbp_{index}": 0.0 for index in range(BINS)}


def extract(cell: Cell) -> dict[str, float]:
    """Считаем нормированную uniform-гистограмму LBP внутри маски клетки."""
    if not cell.mask.any() or min(cell.rgb.shape[:2]) < 3:
        return _empty_features()

    gray = _gray_for_lbp(cell)
    gray_u8 = np.clip(np.rint(gray * 255), 0, 255).astype(np.uint8)
    codes = local_binary_pattern(gray_u8, POINTS, RADIUS, method=METHOD)
    counts = np.bincount(codes[cell.mask].astype(np.intp), minlength=BINS)[:BINS]
    total = counts.sum()
    if total == 0:
        return _empty_features()
    return {f"lbp_{index}": float(counts[index] / total) for index in range(BINS)}
