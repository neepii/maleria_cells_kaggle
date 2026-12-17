"""Представление статистики признаков в Markdown."""

import pandas as pd


def _number(value: float) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:.5g}".replace(".", ",")


def _probability(value: float) -> str:
    return _number(value) if value else "ниже точности расчёта"


def render_report(report: pd.DataFrame, split: str) -> str:
    """Сохраняет порядок страниц PDF в деталях и сортирует сводку по силе разделения."""
    report = report.reset_index(drop=True)
    first = report.iloc[0]
    healthy, infected = first.Uninfected_count, first.Parasitized_count
    lines = [
        "# Сравнение признаков клеток",
        "",
        f"Выборка `{split}`. Всего клеток **{healthy + infected}**. "
        f"Здоровых **{healthy}**, заражённых **{infected}**.",
        "",
        "[Исходные числа (CSV)](statistics.csv) · [Все графики (PDF)](distributions.pdf)",
        "",
        "## Какие признаки лучше разделяют классы",
        "",
        "Строки упорядочены по силе разделения (`separation_auc`). "
        "При 0,5 признак ранжирует клетки на уровне случайного выбора, "
        "при 1 классы разделены полностью. Номер совпадает со страницей PDF.",
        "",
        "| № | Признак | Медиана здоровых | Медиана заражённых | AUC | Сила разделения |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in report.sort_values("separation_auc", ascending=False, kind="stable").itertuples():
        lines.append(
            f"| {row.Index + 1} | `{row.feature}` | {_number(row.Uninfected_median)} "
            f"| {_number(row.Parasitized_median)} | {_number(row.directional_auc)} "
            f"| {_number(row.separation_auc)} |"
        )
    lines.extend(
        [
            "",
            "AUC показывает, как часто в паре клеток значение у заражённой выше. "
            "Равные значения дают полбалла. Если AUC меньше 0,5, у заражённых "
            "значение чаще ниже. Сила разделения равна большему из AUC и 1 − AUC.",
            "",
            "## Как читать таблицы и графики",
            "",
            "- Линия показывает долю клеток со значением не выше выбранного по оси X. "
            "На высоте 0,5 можно найти медиану каждого класса.",
            "- Стандартное отклонение описывает разброс вокруг среднего. "
            "Для одной клетки оно не определено (—). "
            "IQR показывает разброс центральной половины значений. Для его расчёта "
            "из 75-го процентиля вычитают 25-й.",
            "- U — статистика Манна — Уитни. Чем меньше p, тем менее ожидаемо такое "
            "или более сильное отклонение при одинаковых распределениях. "
            "Поправка Бенджамини — Хохберга (BH) учитывает все признаки отчёта. "
            "Клетки одной группы могут быть зависимы, поэтому p служит ориентиром.",
            "",
            "## Подробности по признакам",
        ]
    )
    for page, row in enumerate(report.itertuples(), start=1):
        lines.extend(
            [
                "",
                f"### {page}. `{row.feature}`",
                "",
                "| Клетки | Среднее | Медиана | Стандартное отклонение | IQR |",
                "|---|---:|---:|---:|---:|",
                f"| Здоровые | {_number(row.Uninfected_mean)} | {_number(row.Uninfected_median)} "
                f"| {_number(row.Uninfected_std)} | {_number(row.Uninfected_iqr)} |",
                f"| Заражённые | {_number(row.Parasitized_mean)} "
                f"| {_number(row.Parasitized_median)} "
                f"| {_number(row.Parasitized_std)} | {_number(row.Parasitized_iqr)} |",
                "",
                f"U = {str(row.u).replace('.', ',')} · p = {_probability(row.p_value)} · "
                f"p после BH = {_probability(row.p_bh)}",
                "",
                f"![Распределения по классам, признак {page}](plots/{page}.png)",
            ]
        )
    return "\n".join(lines) + "\n"
