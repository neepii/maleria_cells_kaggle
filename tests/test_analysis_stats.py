"""Проверки групповых статистических тестов на синтетических данных."""

import numpy as np
import pandas as pd
import pytest

from malaria_cells.analysis_stats import (
    holm_adjust,
    lbp_permutation_test,
    paired_group_test,
)


def paired_table(
    effects: list[float],
    *,
    cells_per_class: int = 2,
) -> pd.DataFrame:
    rows = []
    for group_index, effect in enumerate(effects):
        group = f"C{group_index + 1}"
        for target, shift in ((0, 0.0), (1, effect)):
            for cell_index in range(cells_per_class):
                rows.append(
                    {
                        "group": group,
                        "target": target,
                        "feature": shift + cell_index * 0.01,
                    }
                )
    return pd.DataFrame(rows)


def lbp_table(*, shift: bool = True, extra_single_class_group: bool = False) -> pd.DataFrame:
    bins = tuple(f"lbp_{index}" for index in range(10))
    negative = np.array([0.1, 0.4, 0.2, 0.1, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0])
    positive = np.array([0.7, 0.1, 0.1, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0])
    if not shift:
        positive = negative.copy()
    rows = []
    for group_index in range(6):
        group = f"C{group_index + 1}"
        for target in (0, 1):
            histogram = positive if target == 1 else negative
            for _ in range(4):
                rows.append(
                    {
                        "group": group,
                        "target": target,
                        **dict(zip(bins, histogram, strict=True)),
                    }
                )
    if extra_single_class_group:
        for _ in range(4):
            rows.append(
                {
                    "group": "C99",
                    "target": 1,
                    **dict(zip(bins, positive, strict=True)),
                }
            )
    return pd.DataFrame(rows)


def test_paired_group_test_finds_positive_effect():
    result = paired_group_test(
        paired_table([0.1, 0.2, 0.4, 0.5, 0.6, 0.7]),
        "feature",
        n_bootstrap=500,
        seed=4,
    )

    assert result["n_groups"] == 6
    assert result["n_cells_0"] == result["n_cells_1"] == 12
    assert result["effect"] == pytest.approx(0.45)
    assert result["ci_low"] > 0
    assert result["p_value"] < 0.05
    assert result["n_groups_expected_sign"] == 6
    assert result["sign_fraction"] == 1.0


def test_paired_group_test_handles_zero_effect():
    result = paired_group_test(
        paired_table([0.0, 0.0, 0.0]),
        "feature",
        n_bootstrap=100,
        seed=4,
    )

    assert result["effect"] == 0.0
    assert result["p_value"] == 1.0
    assert result["n_groups_zero"] == 3
    assert result["sign_fraction"] == 0.0
    assert result["sign_p"] == 1.0


def test_cluster_bootstrap_does_not_depend_on_cells_inside_group():
    small = paired_group_test(
        paired_table([0.1, 0.3, 0.5, 0.7], cells_per_class=2),
        "feature",
        n_bootstrap=500,
        seed=4,
    )
    large = paired_group_test(
        paired_table([0.1, 0.3, 0.5, 0.7], cells_per_class=20),
        "feature",
        n_bootstrap=500,
        seed=4,
    )

    assert small["ci_low"] == pytest.approx(large["ci_low"])
    assert small["ci_high"] == pytest.approx(large["ci_high"])
    assert small["n_cells_0"] != large["n_cells_0"]


def test_paired_group_test_requires_both_classes():
    table = paired_table([0.2, 0.3]).query("target == 0")
    with pytest.raises(ValueError, match="оба класса"):
        paired_group_test(table, "feature")


def test_paired_group_test_does_not_modify_table():
    table = paired_table([0.1, 0.2, 0.3])
    before = table.copy()
    paired_group_test(table, "feature", n_bootstrap=20)
    pd.testing.assert_frame_equal(table, before)


def test_lbp_permutation_test_detects_shift():
    result = lbp_permutation_test(
        lbp_table(),
        [f"lbp_{index}" for index in range(10)],
        n_permutations=99,
        seed=4,
    )

    assert result["n_groups"] == 6
    assert result["n_cells"] == 48
    assert result["observed"] > result["null_q95"]
    assert result["p_value"] == pytest.approx(0.01)


def test_lbp_permutation_test_has_no_effect_for_identical_histograms():
    result = lbp_permutation_test(
        lbp_table(shift=False),
        [f"lbp_{index}" for index in range(10)],
        n_permutations=99,
        seed=4,
    )

    assert result["observed"] == 0.0
    assert result["p_value"] == 1.0


def test_lbp_permutation_test_excludes_groups_without_both_classes_and_is_reproducible():
    bins = [f"lbp_{index}" for index in range(10)]
    table = lbp_table(extra_single_class_group=True)
    first = lbp_permutation_test(table, bins, n_permutations=99, seed=4)
    second = lbp_permutation_test(table, bins, n_permutations=99, seed=4)

    assert first["n_groups"] == 6
    assert first["n_cells"] == 48
    assert first == second


def test_lbp_permutation_test_uses_jensen_shannon_metric():
    result = lbp_permutation_test(
        lbp_table(),
        [f"lbp_{index}" for index in range(10)],
        metric="js",
        n_permutations=99,
        seed=4,
    )

    assert result["metric"] == "js"
    assert result["p_value"] == pytest.approx(0.01)


def test_lbp_permutation_test_does_not_modify_table():
    table = lbp_table()
    before = table.copy()
    lbp_permutation_test(table, [f"lbp_{index}" for index in range(10)], n_permutations=19)
    pd.testing.assert_frame_equal(table, before)


def test_holm_adjust_preserves_order_and_limits_values():
    adjusted = holm_adjust({"a": 0.01, "b": 0.04, "c": 0.03})

    assert list(adjusted) == ["a", "b", "c"]
    assert adjusted == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})


@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan])
def test_holm_adjust_rejects_invalid_p_values(value):
    with pytest.raises(ValueError, match="Некорректное p-value"):
        holm_adjust({"a": value})
