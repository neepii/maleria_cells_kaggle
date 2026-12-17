"""Сравнение распределений признаков двух классов."""

from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from scipy.stats import false_discovery_control, mannwhitneyu

from ._markdown import render_report
from .dataset import LABELS
from .features import extract_table


def _describe(values: pd.Series) -> dict[str, float]:
    q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
    return {
        "count": len(values),
        "mean": values.mean(),
        "median": median,
        "std": values.std(),
        "iqr": q3 - q1,
    }


def summarize(features: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    """Одна строка на признак. Положительный класс — Parasitized."""
    if not features.index.equals(target.index):
        raise ValueError("Индексы признаков и меток не совпадают")
    if set(target) != set(LABELS.values()):
        raise ValueError("Для сравнения нужны оба класса Uninfected и Parasitized")

    is_parasitized = target == LABELS["Parasitized"]
    rows = []
    for name, values in features.items():
        parasitized = values[is_parasitized]
        uninfected = values[~is_parasitized]
        # Порядок выборок и расчёт AUC из evaluation/saturation_max.py (PR #3).
        n1, n2 = len(parasitized), len(uninfected)
        if values.min() == values.max():
            # При любой перестановке меток все ранги одинаковы.
            stat, p_value = n1 * n2 / 2, 1.0
        else:
            stat, p_value = mannwhitneyu(parasitized, uninfected, alternative="two-sided")
        auc_raw = stat / (n1 * n2)
        auc_strength = max(auc_raw, 1 - auc_raw)

        row = {"feature": name}
        for label, sample in (("Uninfected", uninfected), ("Parasitized", parasitized)):
            row.update({f"{label}_{key}": value for key, value in _describe(sample).items()})
        row.update(u=stat, p_value=p_value, directional_auc=auc_raw, separation_auc=auc_strength)
        rows.append(row)

    report = pd.DataFrame(rows)
    report["p_bh"] = false_discovery_control(report["p_value"], method="bh")
    return report


def _plot(features: pd.DataFrame, target: pd.Series, output: Path) -> None:
    plots = output / "plots"
    plots.mkdir(exist_ok=True)
    with PdfPages(output / "distributions.pdf") as pdf:
        for page, (name, values) in enumerate(features.items(), start=1):
            figure = Figure(figsize=(8, 5), layout="constrained")
            axes = figure.subplots()
            for label, code in LABELS.items():
                sample = values[target == code]
                axes.ecdf(sample, label=f"{label} (n = {len(sample)})")
            axes.set(xlabel=name, ylabel="Доля клеток со значением ≤ x", ylim=(-0.02, 1.02))
            axes.grid(alpha=0.25)
            axes.legend()
            pdf.savefig(figure)
            figure.savefig(plots / f"{page}.png", dpi=120)


def write_report(root: Path, samples: pd.DataFrame, output: Path) -> None:
    """Считает признаки один раз для таблицы и графиков."""
    features = extract_table(root, samples)
    target = samples["target"]
    report = summarize(features, target)
    output.mkdir(parents=True, exist_ok=True)
    report.to_csv(output / "statistics.csv", index=False)
    _plot(features, target, output)
    markdown = render_report(report, samples["split"].iloc[0])
    (output / "report.md").write_text(markdown, encoding="utf-8")
