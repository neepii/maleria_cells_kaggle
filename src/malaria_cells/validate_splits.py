"""Проверка качества при смене групп и перемешивании меток train."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from .dataset import build_index, find_root
from .features import extract_table


def compare_splits(data: Path) -> pd.DataFrame:
    root = find_root(data)
    index = build_index(data)
    pool = index[index["split"].isin(["train", "val"])].reset_index(drop=True)
    train = pool.index[pool["split"] == "train"]
    val = pool.index[pool["split"] == "val"]
    groups = pool["group"]
    targets = pool["target"]
    features = extract_table(root, pool)
    results = []

    def evaluate(name, training, validation, train_labels):
        if not set(groups.loc[training]).isdisjoint(groups.loc[validation]):
            raise ValueError(f"{name}: группы train и val пересекаются")
        model = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
        x_train = features.loc[training]
        model.fit(x_train, train_labels)
        probabilities = model.predict_proba(features.loc[validation])
        predicted = model.classes_[probabilities.argmax(axis=1)]
        actual = targets.loc[validation]
        results.append(
            {
                "run": name,
                "train": len(training),
                "val": len(validation),
                "val_positive": actual.mean(),
                "train_accuracy": model.score(x_train, train_labels),
                "accuracy": accuracy_score(actual, predicted),
                "f1": f1_score(actual, predicted),
                "roc_auc": roc_auc_score(actual, probabilities[:, 1]),
            }
        )

    evaluate("original", train, val, targets.loc[train])
    n_val = groups.loc[val].nunique()
    for seed in range(5, 10):
        splitter = GroupShuffleSplit(n_splits=1, test_size=n_val, random_state=seed)
        training, validation = next(splitter.split(pool, groups=groups))
        evaluate(f"group_{seed}", training, validation, targets.loc[training])

    for seed in range(42, 52):
        shuffled = targets.loc[train].sample(frac=1, random_state=seed).to_numpy()
        evaluate(f"shuffled_train_labels_{seed}", train, val, shuffled)
    return pd.DataFrame(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--report", type=Path, default=Path("artifacts/split_experiment/results.csv")
    )
    args = parser.parse_args()
    results = compare_splits(args.data)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.report, index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
