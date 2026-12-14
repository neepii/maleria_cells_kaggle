from ..images import Cell
import numpy as np
import scipy.stats as stats


def extract(cell: Cell) -> dict[str, float]:
    data = cell.hsv[:, :, 1]
    _max = np.max(data)
    median = np.nanmedian(data)
    mad = np.median(np.abs(data - median))

    mad = np.where(mad == 0, 1e-9, mad)

    modified_z_scores = 0.6745 * (data - median) / mad
    zscore_data = modified_z_scores > 2.75
    _zscore = np.linalg.norm(zscore_data)

    return {
        "max_saturation": float(_max),
        "zscore_saturation": float(_zscore),
    }
