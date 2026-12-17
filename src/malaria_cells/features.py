"""Вычисление числовых признаков изображений эритроцитов."""

from collections.abc import Callable
from functools import cache
from importlib import import_module
from math import isfinite
from numbers import Real
from pathlib import Path
from pkgutil import iter_modules

import pandas as pd
from joblib import Parallel, delayed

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


def extract_row(cell: Cell, extract: Extractor = extract_features) -> dict[str, float]:
    """Проверяет признаки одной клетки при обучении и прогнозе."""
    values = extract(cell)
    if not values:
        raise ValueError("Пустой набор признаков")
    if not all(isinstance(v, Real) and isfinite(v) for v in values.values()):
        raise ValueError("Некорректное значение признака")
    return values


def _extract_row(root: Path, path: str, extract: Extractor) -> dict[str, float]:
    """Считает признаки одной клетки, чтобы это можно было делать в пуле процессов."""
    try:
        return extract_row(load_cell(root / path), extract)
    except ValueError as error:
        raise ValueError(f"{error} ({path})") from error


def extract_table(
    root: Path,
    samples: pd.DataFrame,
    extract: Extractor = extract_features,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Вычисляет признаки для заданных строк, сохраняя их индексы и порядок.

    В пуле процессов считаем только встроенный набор признаков: своя функция
    ``extract`` может хранить состояние между клетками и должна видеть одни и те же
    объекты, поэтому такие вызовы остаются в текущем процессе.
    """
    if samples.empty:
        raise ValueError("В выбранной части набора нет изображений")
    # Процессы пула могут быть запущены из другого каталога, поэтому путь
    # фиксируем один раз в текущем процессе.
    root = Path(root).resolve()
    paths = samples["path"].tolist()
    if extract is extract_features:
        results = Parallel(n_jobs=n_jobs)(
            delayed(_extract_row)(root, path, extract) for path in paths
        )
    else:
        results = (_extract_row(root, path, extract) for path in paths)
    records = []
    for path, values in zip(paths, results, strict=True):
        if records and records[0].keys() != values.keys():
            raise ValueError(f"Изменился набор признаков для {path}")
        records.append(values)
    return pd.DataFrame(records, index=samples.index)
