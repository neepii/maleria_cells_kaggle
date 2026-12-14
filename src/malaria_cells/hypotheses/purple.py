"""Гипотеза: доля пикселей с фиолетовым оттенком выше у заражённых клеток."""

import numpy as np
from numpy.typing import NDArray
from skimage.color import rgb2hsv

from ..images import Cell

PURPLE_HUE = (0.70, 0.90)
PURPLE_SATURATION = 0.30
PURPLE_MAX_VALUE = 0.90
DARK_VALUE = 0.65
WIDE_HUE = (0.60, 0.95)
WIDE_SATURATION = 0.20


def _fraction(
    pixels: NDArray[np.float64],
    hue_range: tuple[float, float],
    saturation: float,
    value: float | None = None,
) -> float:
    """Доля пикселей в заданном диапазоне hue, насыщенности и яркости."""
    hue, sat, val = pixels.T
    selected = (hue >= hue_range[0]) & (hue <= hue_range[1]) & (sat >= saturation)
    if value is not None:
        selected &= val <= value
    return float(selected.mean())


def extract(cell: Cell) -> dict[str, float]:
    """Считаем доли фиолетовых пикселей внутри маски клетки."""
    if not cell.mask.any():
        return {
            "purple_hue_fraction": 0.0,
            "purple_hue_dark_fraction": 0.0,
            "purple_hue_wide_fraction": 0.0,
        }

    pixels = rgb2hsv(cell.rgb)[cell.mask].astype(np.float64)
    return {
        "purple_hue_fraction": _fraction(pixels, PURPLE_HUE, PURPLE_SATURATION, PURPLE_MAX_VALUE),
        "purple_hue_dark_fraction": _fraction(pixels, PURPLE_HUE, PURPLE_SATURATION, DARK_VALUE),
        "purple_hue_wide_fraction": _fraction(pixels, WIDE_HUE, WIDE_SATURATION, PURPLE_MAX_VALUE),
    }
