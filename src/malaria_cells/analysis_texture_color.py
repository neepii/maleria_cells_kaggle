"""Статистическая проверка текстурных и цветовых гипотез."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis_stats import holm_adjust, lbp_permutation_test, paired_group_test
from .dataset import build_index, find_root
from .features import extract_table

ALLOWED_SPLITS = ("train", "val")
LBP_BINS = tuple(f"lbp_{index}" for index in range(10))


def build_analysis_table(root: Path, samples: pd.DataFrame) -> pd.DataFrame:
    """Считает признаки и сохраняет метку класса и группу для анализа."""
    features = extract_table(root, samples)
    return samples[["target", "group"]].join(features, how="left")


def load_analysis_table(data_dir: Path, split: str) -> pd.DataFrame:
    """Загружает признаки выбранной части набора без использования test."""
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"Разрешены только train и val, получено: {split}")
    root = find_root(data_dir)
    index = build_index(data_dir)
    samples = index[index["split"] == split]
    if samples.empty:
        raise ValueError(f"В части {split} нет изображений")
    return build_analysis_table(root, samples)


def _paired_decision(
    *,
    p_holm: float,
    effect: float,
    ci_low: float,
    ci_high: float,
    expected_direction: int,
) -> str:
    if p_holm < 0.05:
        if expected_direction > 0:
            expected = effect > 0 and ci_low > 0
            opposite = effect < 0 and ci_high < 0
        else:
            expected = effect < 0 and ci_high < 0
            opposite = effect > 0 and ci_low > 0
        if expected:
            return "supported"
        if opposite:
            return "opposite"
    return "inconclusive"


def _paired_row(
    table: pd.DataFrame,
    *,
    split: str,
    hypothesis: str,
    feature: str,
    aggregation: str,
    expected_direction: int,
    seed: int,
    n_bootstrap: int,
) -> dict[str, float | int | str]:
    result = paired_group_test(
        table,
        feature,
        expected_direction=expected_direction,
        agg=aggregation,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    return {
        "split": split,
        "hypothesis": hypothesis,
        "feature": feature,
        "aggregation": aggregation,
        **result,
        "p_holm": np.nan,
        "decision": "inconclusive",
    }


def analyze_table(
    table: pd.DataFrame,
    *,
    split: str = "train",
    n_permutations: int = 2000,
    n_bootstrap: int = 2000,
    seed: int = 4,
) -> dict[str, pd.DataFrame]:
    """Запускает primary-проверки по трём гипотезам."""
    paired_rows = [
        _paired_row(
            table,
            split=split,
            hypothesis="entropy",
            feature="gray_entropy",
            aggregation="mean",
            expected_direction=1,
            seed=seed,
            n_bootstrap=n_bootstrap,
        ),
        _paired_row(
            table,
            split=split,
            hypothesis="purple",
            feature="purple_hue_fraction",
            aggregation="mean",
            expected_direction=1,
            seed=seed,
            n_bootstrap=n_bootstrap,
        ),
    ]
    lbp_result = lbp_permutation_test(
        table,
        LBP_BINS,
        n_permutations=n_permutations,
        seed=seed,
    )

    paired = pd.DataFrame(paired_rows)
    lbp = pd.DataFrame(
        [
            {
                "split": split,
                **lbp_result,
                "p_holm": np.nan,
                "decision": "inconclusive",
            }
        ]
    )
    indexed = paired.set_index("hypothesis")
    adjusted = holm_adjust(
        {
            "entropy": float(indexed.loc["entropy", "p_value"]),
            "lbp": float(lbp_result["p_value"]),
            "purple": float(indexed.loc["purple", "p_value"]),
        }
    )

    for hypothesis in ("entropy", "purple"):
        mask = paired["hypothesis"] == hypothesis
        p_holm = adjusted[hypothesis]
        paired.loc[mask, "p_holm"] = p_holm
        row = paired.loc[mask].iloc[0]
        paired.loc[mask, "decision"] = _paired_decision(
            p_holm=p_holm,
            effect=float(row["effect"]),
            ci_low=float(row["ci_low"]),
            ci_high=float(row["ci_high"]),
            expected_direction=1,
        )

    lbp_p_holm = adjusted["lbp"]
    lbp.loc[0, "p_holm"] = lbp_p_holm
    lbp.loc[0, "decision"] = (
        "supported"
        if lbp_p_holm < 0.05 and lbp_result["observed"] > lbp_result["null_q95"]
        else "inconclusive"
    )

    paired_columns = [
        "split",
        "hypothesis",
        "feature",
        "aggregation",
        "n_groups",
        "n_cells_0",
        "n_cells_1",
        "effect",
        "ci_low",
        "ci_high",
        "p_value",
        "p_holm",
        "n_groups_expected_sign",
        "n_groups_opposite_sign",
        "n_groups_zero",
        "sign_fraction",
        "sign_p",
        "decision",
    ]
    lbp_columns = [
        "split",
        "n_groups",
        "n_cells",
        "observed",
        "null_median",
        "null_q95",
        "effect",
        "p_value",
        "p_holm",
        "decision",
    ]
    paired = paired[paired_columns]
    lbp = lbp[lbp_columns]

    summary_rows = []
    for _, row in paired.iterrows():
        summary_rows.append(
            {
                "split": row["split"],
                "hypothesis": row["hypothesis"],
                "test": "paired Wilcoxon signed-rank",
                "effect": row["effect"],
                "ci_low": row["ci_low"],
                "ci_high": row["ci_high"],
                "null_q95": np.nan,
                "p_value": row["p_value"],
                "p_holm": row["p_holm"],
                "decision": row["decision"],
            }
        )
    summary_rows.append(
        {
            "split": split,
            "hypothesis": "lbp",
            "test": "within-group permutation (chi2)",
            "effect": lbp_result["effect"],
            "ci_low": np.nan,
            "ci_high": np.nan,
            "null_q95": lbp_result["null_q95"],
            "p_value": lbp_result["p_value"],
            "p_holm": lbp_p_holm,
            "decision": lbp.loc[0, "decision"],
        }
    )
    summary = pd.DataFrame(summary_rows)
    return {"paired": paired, "lbp": lbp, "summary": summary}


def run_analysis(
    data_dir: Path,
    split: str,
    out_dir: Path,
    *,
    n_permutations: int = 2000,
    n_bootstrap: int = 2000,
    seed: int = 4,
) -> None:
    """Считает признаки, запускает primary-проверки и сохраняет результаты в CSV."""
    table = load_analysis_table(data_dir, split)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = analyze_table(
        table,
        split=split,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    for name, frame in results.items():
        frame.to_csv(out_dir / f"{name}.csv", index=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m malaria_cells.analysis_texture_color",
        description=__doc__,
    )
    parser.add_argument("--split", choices=ALLOWED_SPLITS, required=True, help="Часть набора")
    parser.add_argument(
        "--data", type=Path, default=Path("data/raw"), metavar="КАТАЛОГ", help="Каталог с данными"
    )
    parser.add_argument(
        "--out",
        type=Path,
        metavar="КАТАЛОГ",
        help="Каталог для CSV; по умолчанию artifacts/texture_color/<split>",
    )
    parser.add_argument("--n-permutations", type=int, default=2000, help="Число перестановок LBP")
    parser.add_argument("--n-bootstrap", type=int, default=2000, help="Число bootstrap-выборок")
    parser.add_argument("--seed", type=int, default=4, help="Зерно генератора")
    args = parser.parse_args(argv)
    out_dir = args.out or Path("artifacts/texture_color") / args.split
    try:
        run_analysis(
            args.data,
            args.split,
            out_dir,
            n_permutations=args.n_permutations,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    print(f"Результаты сохранены в {out_dir}")


if __name__ == "__main__":
    main()
