"""Сравнение признаков на искусственных данных."""

import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from malaria_cells._markdown import render_report
from malaria_cells.statistics import summarize


def test_summary_with_ties_and_reversed_direction():
    target = pd.Series([0, 1, 0, 1, 0, 1], index=[2, 5, 7, 9, 11, 14])
    features = pd.DataFrame(
        {"score": [0, 2, 1, 3, 2, 4], "inverse": [3, 0, 3, 0, 3, 0], "constant": 1},
        index=target.index,
    )
    report = summarize(features, target).set_index("feature")
    score = report.loc["score"]
    assert score["Uninfected_mean"] == 1
    assert score["Uninfected_std"] == 1
    assert score["Parasitized_median"] == 3
    assert score["Parasitized_iqr"] == 1
    assert score["u"] == 8.5
    for name in features:
        assert report.loc[name, "directional_auc"] == pytest.approx(
            roc_auc_score(target, features[name])
        )
    assert report.loc["inverse", "separation_auc"] == 1
    assert report.loc["constant", "separation_auc"] == 0.5
    assert report.loc["constant", "p_value"] == 1
    assert score["p_bh"] == pytest.approx(1.5 * score["p_value"])


def test_markdown_ranks_features_but_keeps_pdf_page_numbers():
    target = pd.Series([0, 0, 1, 1])
    features = pd.DataFrame({"constant": 1, "inverse": [4, 3, 2, 1]})
    report = summarize(features, target)
    report.loc[1, "p_value"] = 0.0
    text = render_report(report, "train")
    assert text.index("| 2 | `inverse` | 3,5 | 1,5 | 0 | 1 |") < text.index("| 1 | `constant`")
    assert text.index("### 1. `constant`") < text.index("### 2. `inverse`")
    assert "p = ниже точности расчёта" in text


def test_requires_both_classes_and_matching_indices():
    features = pd.DataFrame({"value": [0, 1]})
    with pytest.raises(ValueError, match="оба класса"):
        summarize(features, pd.Series([0, 0]))
    with pytest.raises(ValueError, match="Индексы"):
        summarize(features, pd.Series([0, 1], index=[1, 0]))
