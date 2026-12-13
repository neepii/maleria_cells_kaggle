"""Проверка структуры набора и расчёт признаков на обучающей выборке."""

import argparse
from pathlib import Path

import pandas as pd

from .dataset import LABELS, SPLITS, build_index, find_root
from .features import extract_table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m malaria_cells",
        description=__doc__,
        add_help=False,
        usage=argparse.SUPPRESS,
    )
    options = parser.add_argument_group("Параметры")
    options.add_argument("-h", "--help", action="help", help="Показать справку и выйти")
    options.add_argument(
        "--data", type=Path, metavar="КАТАЛОГ", default=Path("data/raw"), help="Каталог с данными"
    )
    options.add_argument(
        "--features", type=Path, metavar="CSV", help="Сохранить признаки обучающей выборки в CSV"
    )
    options.add_argument(
        "--limit", type=int, metavar="ЧИСЛО", help="Максимум клеток каждого класса для пробы"
    )
    args = parser.parse_args(argv)
    if args.limit is not None and (args.limit < 1 or not args.features):
        parser.error("Для --limit укажите положительное число и путь к файлу через --features")

    try:
        root = find_root(args.data)
        index = build_index(root)
        counts = pd.crosstab(index["split"], index["target"])
        labels = {target: label for label, target in LABELS.items()}
        print(counts.reindex(SPLITS, fill_value=0).rename(columns=labels))
        print(f"Изображений {len(index)}, групп {index['group'].nunique()}")
        if args.features is None:
            return

        train = index[index["split"] == "train"]
        if args.limit:
            train = train.groupby("target").head(args.limit)
        features = extract_table(root, train)
        args.features.parent.mkdir(parents=True, exist_ok=True)
        train.join(features).to_csv(args.features, index=False)
        print(f"Сохранено строк {len(train)} в {args.features}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
