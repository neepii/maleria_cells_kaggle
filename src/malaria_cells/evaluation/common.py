"""Подготовка выборок признаков для оценки гипотез."""

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from malaria_cells.dataset import LABELS, build_index, find_root
from malaria_cells.features import extract_table

DATA_DIR = Path("data/raw")


@cache
def split_features(split: str = "train", data: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.Series]:
    """Считает признаки один раз для выбранной части набора вместе с метками классов."""
    root = find_root(data)
    samples = build_index(root)
    samples = samples[samples["split"] == split]
    return extract_table(root, samples), samples["target"]


def create_samples(
    feature: str,
    split: str = "train",
    data: Path = DATA_DIR,
) -> tuple[np.ndarray, np.ndarray]:
    """Делит значения признака на выборки заражённых и незаражённых клеток."""
    features, target = split_features(split, data)
    values = features[feature].to_numpy(dtype=float)
    is_parasitized = (target == LABELS["Parasitized"]).to_numpy()
    return values[is_parasitized], values[~is_parasitized]
