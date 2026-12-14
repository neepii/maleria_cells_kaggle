"""Гипотеза: средняя яркость заражённой клетки ниже."""

from ..images import Cell


def extract(cell: Cell) -> dict[str, float]:
    """Средняя яркость только по пикселям клетки."""
    return {"mean_brightness": float(cell.gray[cell.mask].mean())}
