import numpy as np

from ..images import Cell


def extract(cell: Cell) -> dict[str, float]:
    data = cell.hsv[:, :, 1]
    _max = np.max(data)
    median = np.nanmedian(data)
    mad = np.median(np.abs(data - median))
    _std = np.max(np.std(data, ddof=1))

    mad = np.where(mad == 0, 1e-9, mad)

    modified_z_scores = 0.6745 * (data - median) / mad
    zscore_data = modified_z_scores > 2.75
    _zscore = np.linalg.norm(zscore_data)

    return {
        "max_saturation": float(_max),
        "zscore_saturation": float(_zscore),
        "stddev_saturation": float(_std),
    }
