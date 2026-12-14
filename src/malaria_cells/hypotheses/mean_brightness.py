"""Гипотеза: средняя яркость заражённой клетки ниже."""

from ..images import Cell
from ._brightness import brightness


def extract(cell: Cell) -> dict[str, float]:
    """Средняя яркость только по пикселям клетки."""
    return {"mean_brightness": float(brightness(cell)[cell.mask].mean())}
