"""Вычисление числовых признаков изображений эритроцитов."""

from collections.abc import Callable
from functools import cache
from importlib import import_module
from math import isfinite
from numbers import Real
from pathlib import Path
from pkgutil import iter_modules

import pandas as pd

from . import hypotheses
from .dataset import INDEX_COLUMNS
from .images import Cell, load_cell

type Extractor = Callable[[Cell], dict[str, float]]


@cache
def _extractors() -> tuple[Extractor, ...]:
    """Находим модули один раз за запуск, в порядке имён файлов."""
    names = sorted(
        name
        for _, name, package in iter_modules(hypotheses.__path__)
        if not package and not name.startswith("_")
    )
    extractors = []
    for name in names:
        module = import_module(f".{name}", hypotheses.__name__)
        extract = getattr(module, "extract", None)
        if not callable(extract):
            raise ValueError(f"В модуле {module.__name__} нужна функция extract(cell)")
        extractors.append(extract)
    return tuple(extractors)


def extract_features(cell: Cell) -> dict[str, float]:
    """Собирает признаки всех гипотез, не допуская совпадений имён."""
    features = {}
    for extract in _extractors():
        values = extract(cell)
        if not values:
            raise ValueError(f"Пустой набор признаков в {extract.__module__}")
        for name, value in values.items():
            if name in INDEX_COLUMNS or name in features:
                raise ValueError(f"Имя столбца {name} уже занято в {extract.__module__}")
            features[name] = value
    return features


def extract_table(
    root: Path,
    samples: pd.DataFrame,
    extract: Extractor = extract_features,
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
