"""Проверки сравнения классов и учёта зависимости внутри групп."""

import numpy as np
import pandas as pd
import pytest

from malaria_cells.analysis import summarize_hypotheses


@pytest.fixture
def table():
    rows = []
    for group, offset in enumerate([0.0, 0.1, 0.2, 0.3]):
        for target in (0, 1):
            rows.append(
                {
                    "group": f"C{group}",
                    "target": target,
                    "mean_brightness": 0.5 + offset - target * 0.2,
                    "center_periphery_difference": 0.1 - target * 0.1,
                    "rms_contrast": 0.1 + target * 0.1,
                    "center_periphery_valid": 1,
                }
            )
    return pd.DataFrame(rows)


def test_shared_groups_are_resampled_together(table):
    result = summarize_hypotheses(table, n_resamples=200)
    brightness = result.loc["mean_brightness"]
    assert brightness["difference"] == pytest.approx(-0.2)
    assert brightness["ci_low"] == pytest.approx(-0.2)
    assert brightness["ci_high"] == pytest.approx(-0.2)
    assert brightness["groups_0"] == brightness["groups_1"] == 4
    assert brightness["bootstrap_valid"] == 200
    assert result["outcome"].eq("Согласуется с гипотезой").all()


def test_repeating_cells_does_not_create_independent_groups(table):
    original = summarize_hypotheses(table, n_resamples=200)
    repeated = summarize_hypotheses(pd.concat([table] * 20), n_resamples=200)
    np.testing.assert_allclose(original[["ci_low", "ci_high"]], repeated[["ci_low", "ci_high"]])
    assert original["groups_0"].equals(repeated["groups_0"])
    assert (repeated["n_0"] == original["n_0"] * 20).all()


def test_invalid_pallor_is_excluded_without_dropping_other_features(table):
    table.loc[table["target"] == 1, "center_periphery_valid"] = 0
    table.loc[table["target"] == 1, "center_periphery_difference"] = 100
    result = summarize_hypotheses(table, n_resamples=200)
    assert result.loc["center_periphery_difference", "n_1"] == 0
    assert np.isnan(result.loc["center_periphery_difference", "difference"])
    assert result.loc["center_periphery_difference", "bootstrap_valid"] == 0
    assert result.loc["mean_brightness", "n_1"] == 4


def test_one_group_per_class_has_no_interval(table):
    result = summarize_hypotheses(table.iloc[:2], n_resamples=200)
    assert result["ci_low"].isna().all()
    assert result["bootstrap_valid"].eq(0).all()


def test_results_are_reproducible_and_do_not_mutate_input(table):
    before = table.copy(deep=True)
    first = summarize_hypotheses(table, n_resamples=200, seed=10)
    pd.testing.assert_frame_equal(first, summarize_hypotheses(table, n_resamples=200, seed=10))
    pd.testing.assert_frame_equal(table, before)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_features_are_rejected(table, value):
    table.loc[0, "mean_brightness"] = value
    with pytest.raises(ValueError):
        summarize_hypotheses(table)


def test_missing_class_is_rejected(table):
    with pytest.raises(ValueError, match="оба класса"):
        summarize_hypotheses(table[table["target"] == 0])


def test_missing_columns_are_rejected(table):
    with pytest.raises(ValueError, match="Не хватает"):
        summarize_hypotheses(table.drop(columns="group"))


def test_separate_class_groups_have_uncertainty_and_report_lost_replicates(table):
    table["group"] += "_" + table["target"].astype(str)
    result = summarize_hypotheses(table, n_resamples=2000, seed=10)
    row = result.loc["mean_brightness"]
    assert row["ci_low"] < row["difference"] < row["ci_high"]
    assert 0 < row["bootstrap_valid"] < 2000


def test_opposite_direction_is_not_reported_as_support(table):
    table["mean_brightness"] = 1 - table["mean_brightness"]
    result = summarize_hypotheses(table, n_resamples=200)
    assert result.loc["mean_brightness", "outcome"] == "Против ожидаемого направления"


def test_zero_difference_is_inconclusive(table):
    table["mean_brightness"] = 0.5
    result = summarize_hypotheses(table, n_resamples=200)
    assert result.loc["mean_brightness", "outcome"] == "Интервал включает ноль"


def test_paired_comparison_removes_between_group_offsets(table):
    # В каждом классе поровну групп, но их размеры различаются по классам.
    rows = [table[(table.group == "C0") & (table.target == 0)]] * 20
    rows += [table[(table.group == "C3") & (table.target == 1)]] * 20
    result = summarize_hypotheses(pd.concat([table, *rows]), n_resamples=200)
    row = result.loc["mean_brightness"]
    assert row["difference"] != pytest.approx(-0.2)
    assert row["paired_median"] == pytest.approx(-0.2)
    assert row["paired_ci_low"] == pytest.approx(-0.2)
    assert row["paired_ci_high"] == pytest.approx(-0.2)
    assert row["paired_groups"] == row["paired_expected"] == 4
    assert row["paired_opposite"] == row["paired_zero"] == 0


def test_unpaired_groups_are_excluded_from_paired_comparison(table):
    original = summarize_hypotheses(table, n_resamples=200)
    extra = table.iloc[[0]].assign(group="C99", mean_brightness=100)
    result = summarize_hypotheses(pd.concat([table, extra]), n_resamples=200)
    columns = [c for c in result.columns if c.startswith("paired_")]
    pd.testing.assert_frame_equal(original[columns], result[columns])
    assert result.loc["mean_brightness", "n_0"] == 5
