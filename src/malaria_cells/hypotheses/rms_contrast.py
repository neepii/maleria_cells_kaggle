"""Гипотеза: RMS-контраст заражённой клетки выше."""

from ..images import Cell


def extract(cell: Cell) -> dict[str, float]:
    """Стандартное отклонение яркости внутри клетки, без деления на среднее."""
    return {"rms_contrast": float(cell.gray[cell.mask].std())}
