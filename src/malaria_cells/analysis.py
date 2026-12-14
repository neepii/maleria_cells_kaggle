"""Сравнение трёх гипотез с повторной выборкой целых групп изображений."""

import numpy as np
import pandas as pd

HYPOTHESES = {"mean_brightness": -1, "central_pallor": -1, "rms_contrast": 1}


def _bootstrap_difference(data, feature, n_resamples, seed):
    totals = data.groupby(["group", "target"])[feature].agg(["sum", "count"])
    sums = totals["sum"].unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0)
    counts = totals["count"].unstack(fill_value=0).reindex(columns=[0, 1], fill_value=0)
    n_groups = len(sums)
    weights = np.random.default_rng(seed).multinomial(
        n_groups, np.full(n_groups, 1 / n_groups), size=n_resamples
    )
    sizes = weights @ counts.to_numpy()
    usable = (sizes > 0).all(axis=1)
    means = (weights[usable] @ sums.to_numpy()) / sizes[usable]
    differences = means[:, 1] - means[:, 0]
    if not len(differences):
        return float("nan"), float("nan"), 0
    tail = 0.05 / (2 * len(HYPOTHESES))
    low, high = np.quantile(differences, [tail, 1 - tail])
    return float(low), float(high), len(differences)


def summarize_hypotheses(
    table: pd.DataFrame, *, n_resamples: int = 5000, seed: int = 4
) -> pd.DataFrame:
    """Разность средних 1−0 и percentile-интервалы с поправкой на три гипотезы.

    Все клетки выбранной группы получают один и тот же bootstrap-вес,
    включая случай, когда в группе представлены оба класса. Интервалы
    приближённые; при малом числе групп их надёжность ограничена.
    Для просветления используются только строки с флагом валидности 1.
    """
    if n_resamples < 100:
        raise ValueError("Для bootstrap нужно как минимум 100 повторов")
    required = ["target", "group", *HYPOTHESES, "central_pallor_valid"]
    missing = set(required) - set(table.columns)
    if missing:
        raise ValueError(f"Не хватает столбцов: {', '.join(sorted(missing))}")
    if table[required].isna().any().any():
        raise ValueError("В таблице есть пропущенные значения")
    if set(table["target"]) != {0, 1}:
        raise ValueError("Нужны оба класса с метками 0 и 1")
    if not table["central_pallor_valid"].isin([0, 1]).all():
        raise ValueError("Флаг central_pallor_valid должен быть 0 или 1")
    if not np.isfinite(table[list(HYPOTHESES)].to_numpy(dtype=float)).all():
        raise ValueError("Признаки должны содержать конечные числа")

    rows = []
    for feature, direction in HYPOTHESES.items():
        data = table if feature != "central_pallor" else table[table["central_pallor_valid"] == 1]
        row = {"feature": feature, "expected_sign": direction}
        for target in (0, 1):
            samples = data[data["target"] == target]
            row[f"n_{target}"] = len(samples)
            row[f"groups_{target}"] = samples["group"].nunique()
            row[f"mean_{target}"] = samples[feature].mean()
            row[f"median_{target}"] = samples[feature].median()
        row["difference"] = row["mean_1"] - row["mean_0"]
        row.update(ci_low=float("nan"), ci_high=float("nan"), bootstrap_valid=0)
        row["outcome"] = "Недостаточно групп"
        if min(row["groups_0"], row["groups_1"]) >= 2:
            low, high, valid = _bootstrap_difference(data, feature, n_resamples, seed)
            row.update(ci_low=low, ci_high=high, bootstrap_valid=valid)
            if not valid:
                row["outcome"] = "Нет пригодных повторов"
            elif (direction < 0 and high < 0) or (direction > 0 and low > 0):
                row["outcome"] = "Согласуется с гипотезой"
            elif (direction < 0 and low > 0) or (direction > 0 and high < 0):
                row["outcome"] = "Против ожидаемого направления"
            else:
                row["outcome"] = "Интервал включает ноль"
        rows.append(row)
    return pd.DataFrame(rows).set_index("feature")
