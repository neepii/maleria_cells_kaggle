"""Вычисление числовых признаков изображений эритроцитов."""

from collections.abc import Callable
from math import isfinite
from numbers import Real
from pathlib import Path

import pandas as pd

from .images import Cell, load_cell


def extract_features(cell: Cell) -> dict[str, float]:
    """Средние значения каналов RGB внутри маски клетки."""
    red, green, blue = cell.rgb[cell.mask].mean(axis=0)
    return {"mean_red": float(red), "mean_green": float(green), "mean_blue": float(blue)}


def extract_table(
    root: Path,
    samples: pd.DataFrame,
    extract: Callable[[Cell], dict[str, float]] = extract_features,
) -> pd.DataFrame:
    """Вычисляет признаки для заданных строк, сохраняя их индексы."""
    if samples.empty:
        raise ValueError("В выбранной части набора нет изображений")
    records = []
    for path in samples["path"]:
        values = extract(load_cell(root / path))
        if not values:
            raise ValueError(f"Пустой набор признаков для {path}")
        if records and records[0].keys() != values.keys():
            raise ValueError(f"Изменился набор признаков для {path}")
        if not all(isinstance(v, Real) and isfinite(v) for v in values.values()):
            raise ValueError(f"Некорректное значение признака для {path}")
        records.append(values)
    return pd.DataFrame(records, index=samples.index)
