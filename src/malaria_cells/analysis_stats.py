"""Групповые статистические проверки гипотез о признаках клеток."""

from collections.abc import Mapping, Sequence
from math import isfinite

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

_EPSILON = 1e-12


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    """Поправка Holm с сохранением исходного порядка ключей."""
    if not p_values:
        return {}
    for name, value in p_values.items():
        if not isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"Некорректное p-value для {name}: {value}")

    ordered = sorted(p_values.items(), key=lambda item: item[1])
    total = len(ordered)
    adjusted = {}
    running = 0.0
    for position, (name, value) in enumerate(ordered):
        running = max(running, min(1.0, (total - position) * value))
        adjusted[name] = running
    return {name: adjusted[name] for name in p_values}


def _validate_columns(table: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"В таблице нет столбцов: {', '.join(missing)}")


def _validate_targets(targets: pd.Series) -> None:
    values = set(targets.unique())
    if not values <= {0, 1}:
        raise ValueError(f"Метка класса должна быть 0 или 1, получено: {sorted(values)}")


def _paired_group_values(
    table: pd.DataFrame,
    feature: str,
    agg: str,
) -> tuple[pd.Series, int, int]:
    if agg not in {"mean", "median"}:
        raise ValueError("agg должен быть 'mean' или 'median'")
    _validate_columns(table, ["group", "target", feature])
    _validate_targets(table["target"])
    values = pd.to_numeric(table[feature], errors="raise")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError(f"Признак {feature} содержит неконечные значения")

    working = table[["group", "target"]].copy()
    working[feature] = values
    grouped = working.groupby(["group", "target"], sort=True)[feature].agg(agg).unstack("target")
    both_classes = grouped.reindex(columns=[0, 1]).dropna(subset=[0, 1])
    if len(both_classes) < 2:
        raise ValueError("Нужно минимум две группы, в которых есть оба класса")

    included = working[working["group"].isin(both_classes.index)]
    counts = included.groupby("target").size()
    return both_classes[1] - both_classes[0], int(counts.get(0, 0)), int(counts.get(1, 0))


def paired_group_test(
    table: pd.DataFrame,
    feature: str,
    *,
    expected_direction: int = 1,
    agg: str = "mean",
    n_bootstrap: int = 2000,
    seed: int = 4,
) -> dict[str, float | int]:
    """Парный Wilcoxon по групповым разностям с кластерным бутстрэпом."""
    if expected_direction not in {-1, 1}:
        raise ValueError("expected_direction должен быть 1 или -1")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap должен быть положительным")

    diffs, n_cells_0, n_cells_1 = _paired_group_values(table, feature, agg)
    diff_values = diffs.to_numpy(dtype=float)
    effect = float(np.median(diff_values))

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diff_values), size=(n_bootstrap, len(diff_values)))
    bootstrap = np.median(diff_values[indices], axis=1)
    ci_low, ci_high = np.quantile(bootstrap, [0.025, 0.975])

    if np.all(diff_values == 0):
        p_value = 1.0
    else:
        p_value = float(wilcoxon(diff_values, zero_method="wilcox", alternative="two-sided").pvalue)

    positive = int(np.sum(diff_values > 0))
    negative = int(np.sum(diff_values < 0))
    zero = int(np.sum(diff_values == 0))
    expected_sign = positive if expected_direction > 0 else negative
    opposite_sign = negative if expected_direction > 0 else positive
    nonzero = expected_sign + opposite_sign
    sign_p = float(binomtest(expected_sign, nonzero, 0.5).pvalue) if nonzero else 1.0

    return {
        "n_groups": len(diff_values),
        "n_cells_0": n_cells_0,
        "n_cells_1": n_cells_1,
        "effect": effect,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_value,
        "n_groups_expected_sign": expected_sign,
        "n_groups_opposite_sign": opposite_sign,
        "n_groups_zero": zero,
        "sign_fraction": expected_sign / len(diff_values),
        "sign_p": sign_p,
    }


def _chi_square_distance(first: np.ndarray, second: np.ndarray) -> float:
    total = first + second
    denominator = np.where(total > 0, total, 1.0)
    return float(0.5 * np.sum((first - second) ** 2 / denominator))


def _jensen_shannon_divergence(first: np.ndarray, second: np.ndarray) -> float:
    middle = 0.5 * (first + second)
    terms = np.zeros_like(first)
    first_mask = first > 0
    second_mask = second > 0
    terms[first_mask] += first[first_mask] * np.log2(first[first_mask] / middle[first_mask])
    terms[second_mask] += second[second_mask] * np.log2(second[second_mask] / middle[second_mask])
    return float(0.5 * np.sum(terms))


def _histogram_distance(first: np.ndarray, second: np.ndarray, metric: str) -> float:
    if metric == "chi2":
        return _chi_square_distance(first, second)
    if metric == "js":
        return _jensen_shannon_divergence(first, second)
    raise ValueError("metric должен быть 'chi2' или 'js'")


def _lbp_groups(
    table: pd.DataFrame,
    bins: Sequence[str],
) -> tuple[list[tuple[np.ndarray, np.ndarray, int]], int]:
    if not bins:
        raise ValueError("Нужно передать хотя бы один бин LBP")
    _validate_columns(table, ["group", "target", *bins])
    _validate_targets(table["target"])
    values = table[list(bins)].apply(pd.to_numeric, errors="raise")
    array = values.to_numpy(dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("LBP содержит неконечные значения")
    if (array < 0).any():
        raise ValueError("LBP не может содержать отрицательные значения")
    sums = array.sum(axis=1)
    if (sums <= 0).any():
        raise ValueError("Сумма LBP-бинов должна быть положительной")
    normalized = array / sums[:, None]

    working = table[["group", "target"]].copy()
    working["_row"] = np.arange(len(table))
    groups = []
    included_rows = 0
    for _, rows in working.groupby("group", sort=True):
        targets = rows["target"].to_numpy()
        n1 = int(np.sum(targets == 1))
        n0 = int(np.sum(targets == 0))
        if n0 == 0 or n1 == 0:
            continue
        group_rows = normalized[rows["_row"].to_numpy()]
        groups.append((group_rows, targets == 1, n1))
        included_rows += len(group_rows)
    if len(groups) < 2:
        raise ValueError("Нужно минимум две группы, в которых есть оба класса")
    return groups, included_rows


def lbp_permutation_test(
    table: pd.DataFrame,
    bins: Sequence[str],
    *,
    metric: str = "chi2",
    n_permutations: int = 2000,
    seed: int = 4,
) -> dict[str, float | int | str]:
    """Проверка различия LBP-гистограмм перестановками меток внутри групп."""
    if n_permutations < 1:
        raise ValueError("n_permutations должен быть положительным")
    if metric not in {"chi2", "js"}:
        raise ValueError("metric должен быть 'chi2' или 'js'")

    groups, n_cells = _lbp_groups(table, bins)
    observed_distances = []
    for hists, is_parasitized, _ in groups:
        observed_distances.append(
            _histogram_distance(
                hists[is_parasitized].mean(axis=0),
                hists[~is_parasitized].mean(axis=0),
                metric,
            )
        )
    observed = float(np.mean(observed_distances))

    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations, dtype=float)
    for index in range(n_permutations):
        distances = []
        for hists, _, n1 in groups:
            order = rng.permutation(len(hists))
            first = hists[order[:n1]].mean(axis=0)
            second = hists[order[n1:]].mean(axis=0)
            distances.append(_histogram_distance(first, second, metric))
        null[index] = np.mean(distances)

    exceedances = int(np.sum(null >= observed - _EPSILON))
    p_value = (1 + exceedances) / (n_permutations + 1)
    null_median = float(np.median(null))
    return {
        "metric": metric,
        "n_groups": len(groups),
        "n_cells": n_cells,
        "observed": observed,
        "null_median": null_median,
        "null_q95": float(np.quantile(null, 0.95)),
        "effect": observed - null_median,
        "p_value": p_value,
    }
