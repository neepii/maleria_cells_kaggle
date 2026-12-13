"""Индексация изображений и разбиение выборки по группам."""

import re
from hashlib import sha256
from pathlib import Path

import pandas as pd

LABELS = {"Uninfected": 0, "Parasitized": 1}
SPLITS = ("train", "val", "test")
SPLIT_SEED = 4
INDEX_COLUMNS = ("path", "target", "group", "split")


def group_id(filename: str) -> str:
    """Объединяем все снимки с одним номером C, включая разные камеры."""
    match = re.match(r"C[0-9]+", filename)
    if not match:
        raise ValueError(f"Не удалось определить группу по имени {filename}")
    return match.group()


def group_split(group: str) -> str:
    """Закрепляем группу за частью выборки независимо от состава локальной папки."""
    key = f"{SPLIT_SEED}:{group}".encode()
    bucket = int(sha256(key).hexdigest(), 16) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


def find_root(directory: Path) -> Path:
    """Берём только первый полный набор, даже если в архиве есть вложенная копия."""
    root = directory
    for _ in range(3):
        if all((root / label).is_dir() for label in LABELS):
            return root
        root = root / "cell_images"
    raise FileNotFoundError(
        f"В {directory} не найдены папки Uninfected и Parasitized. "
        "Распакуйте архив Kaggle по инструкции в README.md."
    )


def build_index(directory: Path = Path("data/raw")) -> pd.DataFrame:
    """Одна строка на клетку. Путь отсчитывается от каталога с двумя классами."""
    root = find_root(directory)
    rows = []
    for label, target in LABELS.items():
        files = sorted(
            (p for p in (root / label).iterdir() if p.suffix.lower() == ".png" and p.is_file()),
            key=lambda p: p.name,
        )
        if not files:
            raise ValueError(f"Нет изображений PNG в {root / label}")
        for path in files:
            group = group_id(path.name)
            rows.append((path.relative_to(root).as_posix(), target, group, group_split(group)))
    return pd.DataFrame(rows, columns=INDEX_COLUMNS)
