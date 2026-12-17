"""Проверка набора, признаки клеток, сравнение классов и прогноз."""

import argparse
from pathlib import Path

import pandas as pd

from .dataset import LABELS, SPLITS, build_index, find_root
from .features import extract_table

DEFAULT_MODEL = Path("artifacts/random_forest.joblib")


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
    commands = parser.add_subparsers(dest="command", title="Команды")
    statistics = commands.add_parser("statistics", help="Сравнить признаки двух классов")
    statistics.add_argument(
        "--data", type=Path, default=argparse.SUPPRESS, help="Каталог с данными"
    )
    statistics.add_argument("--split", choices=("train", "val"), default="train")
    train_parser = commands.add_parser("train", help="Обучить модель и оценить её на val")
    train_parser.add_argument(
        "--data", type=Path, default=argparse.SUPPRESS, help="Каталог с данными"
    )
    predict_parser = commands.add_parser("predict", help="Определить класс клетки")
    predict_parser.add_argument("image", type=Path, help="Изображение клетки")
    for command in (train_parser, predict_parser):
        command.add_argument(
            "--model", type=Path, default=DEFAULT_MODEL, help=f"Файл модели ({DEFAULT_MODEL})"
        )
    args = parser.parse_args(argv)
    if args.command and (args.features or args.limit is not None):
        parser.error("--features и --limit применяются только при выгрузке признаков")
    if args.limit is not None and (args.limit < 1 or not args.features):
        parser.error("Для --limit укажите положительное число и путь к файлу через --features")

    try:
        if args.command == "train":
            from .classifier import train

            metrics, matrix = train(args.data, args.model)
            for name, value in metrics.items():
                print(f"val {name} = {value:.4f}")
            print("Матрица ошибок (строки — факт, столбцы — прогноз, порядок 0, 1)")
            print(matrix)
            print(f"Модель сохранена в {args.model}")
            return
        if args.command == "predict":
            from .classifier import predict

            probabilities = predict(args.model, args.image)
            for label, probability in probabilities.items():
                print(f"{label} = {probability:.6f}")
            print(f"Класс {max(probabilities, key=probabilities.get)}")
            return

        root = find_root(args.data)
        index = build_index(root)
        if args.command == "statistics":
            from .statistics import write_report

            output = Path("artifacts/statistics") / args.split
            write_report(root, index[index["split"] == args.split], output)
            print(f"Отчёт сохранён в {output / 'report.md'}")
            return

        counts = pd.crosstab(index["split"], index["target"])
        labels = {target: label for label, target in LABELS.items()}
        print(counts.reindex(SPLITS, fill_value=0).rename(columns=labels))
        print(f"Изображений {len(index)}, групп {index['group'].nunique()}")
        if args.features is None:
            return

        training = index[index["split"] == "train"]
        if args.limit:
            training = training.groupby("target").head(args.limit)
        features = extract_table(root, training)
        args.features.parent.mkdir(parents=True, exist_ok=True)
        training.join(features).to_csv(args.features, index=False)
        print(f"Сохранено строк {len(training)} в {args.features}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
