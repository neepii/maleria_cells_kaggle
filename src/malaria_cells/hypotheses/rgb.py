"""Базовые цветовые признаки клетки."""

from ..images import Cell


def extract(cell: Cell) -> dict[str, float]:
    """Средние значения каналов RGB внутри маски клетки."""
    red, green, blue = cell.rgb[cell.mask].mean(axis=0)
    return {"mean_red": float(red), "mean_green": float(green), "mean_blue": float(blue)}
