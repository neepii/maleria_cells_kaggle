from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from malaria_cells.dataset import LABELS, build_index, find_root
from malaria_cells.features import extract_features
from malaria_cells.images import load_cell


def create_samples(value) -> tuple[list[float], list[float]]:
    """Подготовливает выборку с определённым признаком"""
    root = find_root(Path("data/raw"))
    index = build_index(root)
    samples = index[index["split"] == "train"]
    paths = (root / samples["path"]).to_numpy()
    is_parasitized = (samples["target"] == LABELS["Parasitized"]).to_numpy()

    def extract_value(path):
        cell = load_cell(path)
        return extract_features(cell)[value]

    values = np.asarray(
        Parallel(n_jobs=-1)(delayed(extract_value)(path) for path in paths),
        dtype=float,
    )

    parasitized = values[is_parasitized]
    uninfected = values[~is_parasitized]
    return parasitized, uninfected
