"""Гипотеза о насыщенности заражённых клеток."""

import numpy as np

from ..images import Cell

ZSCORE_THRESHOLD = 2.75


def extract(cell: Cell) -> dict[str, float]:
    """Максимум насыщенности, её разброс и робастный z-score выбросов."""
    data = cell.hsv[:, :, 1].astype(np.float64)
    median = np.median(data)
    mad = np.median(np.abs(data - median))
    if mad == 0:
        mad = 1e-9

    # Для одного пикселя ddof=1 даёт nan, поэтому разброс считаем по совокупности.
    ddof = 1 if data.size > 1 else 0
    modified_z_scores = 0.6745 * (data - median) / mad

    return {
        "max_saturation": float(data.max()),
        "zscore_saturation": float(np.linalg.norm(modified_z_scores > ZSCORE_THRESHOLD)),
        "stddev_saturation": float(data.std(ddof=ddof)),
    }
