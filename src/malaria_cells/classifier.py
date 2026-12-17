"""Обучение случайного леса и прогноз для отдельной клетки."""

from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .dataset import LABELS, build_index, find_root
from .features import extract_row, extract_table
from .images import Cell, load_cell


def train(data: Path, output: Path) -> tuple[dict[str, float], np.ndarray]:
    """Обучает лес на train и возвращает метрики на val."""
    root = find_root(data)
    index = build_index(root)
    training = index[index["split"] == "train"]
    validation = index[index["split"] == "val"]
    for split, samples in (("train", training), ("val", validation)):
        if set(samples["target"]) != set(LABELS.values()):
            raise ValueError(f"Для {split} нужны изображения обоих классов")

    # В таблицу признаков не входят служебные столбцы индекса.
    samples = pd.concat([training, validation])
    features = extract_table(root, samples)
    model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(features.loc[training.index], training["target"])

    actual = validation["target"]
    probabilities = model.predict_proba(features.loc[validation.index])
    predicted = model.classes_[probabilities.argmax(axis=1)]
    metrics = {
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(actual, predicted, zero_division=0),
        "Recall": recall_score(actual, predicted),
        "F1": f1_score(actual, predicted),
        "ROC-AUC": roc_auc_score(actual, probabilities[:, 1]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        temporary = Path(folder) / output.name
        joblib.dump(model, temporary, compress=3)
        temporary.replace(output)
    return metrics, confusion_matrix(actual, predicted)


def load_model(path: Path) -> RandomForestClassifier:
    """Открывает доверенный файл модели проекта."""
    model = joblib.load(path)
    if (
        not isinstance(model, RandomForestClassifier)
        or not hasattr(model, "feature_names_in_")
        or not np.array_equal(model.classes_, list(LABELS.values()))
    ):
        raise ValueError("Нужен обученный случайный лес для двух классов клеток.")
    return model


def predict_cell(model: RandomForestClassifier, cell: Cell) -> dict[str, float]:
    """Возвращает вероятности классов в порядке их числовых меток."""
    features = pd.DataFrame([extract_row(cell)])
    expected = model.feature_names_in_
    if set(features.columns) != set(expected):
        raise ValueError("Набор признаков изменился. Заново обучите модель командой train.")
    probabilities = model.predict_proba(features.loc[:, expected])[0]
    return {label: float(probabilities[target]) for label, target in LABELS.items()}


def predict(model_path: Path, image: Path) -> dict[str, float]:
    return predict_cell(load_model(model_path), load_cell(image))
