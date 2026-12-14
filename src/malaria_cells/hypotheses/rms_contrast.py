"""Гипотеза: RMS-контраст заражённой клетки выше."""

from ..images import Cell
from ._brightness import brightness


def extract(cell: Cell) -> dict[str, float]:
    """Стандартное отклонение яркости внутри клетки, без деления на среднее."""
    return {"rms_contrast": float(brightness(cell)[cell.mask].std())}
