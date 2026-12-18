"""Проверка яркостных признаков на train/val и сравнение наборов признаков."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .analysis import HYPOTHESES, summarize_hypotheses
from .dataset import SPLIT_SEED, build_index, find_root
from .features import extract_table
from .hypotheses import central_pallor, mean_brightness, rms_contrast
from .images import Cell, load_cell

RGB = ["mean_red", "mean_green", "mean_blue"]
BRIGHTNESS = [*HYPOTHESES, "center_periphery_valid"]
FEATURE_SETS = {"rgb": RGB, "brightness": BRIGHTNESS, "combined": RGB + BRIGHTNESS}


def extract(cell: Cell) -> dict[str, float]:
    """Один фиксированный набор для сравнения независимо от других модулей проекта."""
    channel_means = cell.rgb[cell.mask].mean(axis=0)
    rgb = dict(zip(RGB, map(float, channel_means), strict=True))
    return (
        rgb
        | mean_brightness.extract(cell)
        | central_pallor.extract(cell)
        | rms_contrast.extract(cell)
    )


def compare_feature_sets(
    train: pd.DataFrame, val: pd.DataFrame, *, n_estimators: int = 300
) -> pd.DataFrame:
    """Одинаковые леса; fit только на train, порог 0.5 фиксирован до оценки val."""
    for name, table in (("train", train), ("val", val)):
        if set(table["split"]) != {name} or set(table["target"]) != {0, 1}:
            raise ValueError(f"Для {name} нужны только строки этой выборки и оба класса")
    if set(train["group"]) & set(val["group"]):
        raise ValueError("Группы train и val пересекаются")
    rows = []
    for name, columns in FEATURE_SETS.items():
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1)
        model.fit(train[columns], train["target"])
        probability = model.predict_proba(val[columns])[:, 1]
        predicted = (probability > 0.5).astype(int)
        target = val["target"]
        tn, fp, fn, tp = confusion_matrix(target, predicted, labels=[0, 1]).ravel()
        rows.append(
            {
                "features": name,
                "n_features": len(columns),
                "roc_auc": roc_auc_score(target, probability),
                "balanced_accuracy": balanced_accuracy_score(target, predicted),
                "accuracy": accuracy_score(target, predicted),
                "precision": precision_score(target, predicted, zero_division=0),
                "recall": recall_score(target, predicted),
                "specificity": tn / (tn + fp),
                "f1": f1_score(target, predicted),
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
            }
        )
    return pd.DataFrame(rows).set_index("features")


def plot_regions(root: Path, table: pd.DataFrame, output: Path, *, seed: int = 4) -> None:
    """По 12 клеток каждого класса из разных групп, без отбора по значению признака."""
    examples = []
    for _, part in table.groupby("target"):
        one_per_group = part.groupby("group", sort=True).sample(n=1, random_state=seed)
        examples.extend(
            one_per_group.sample(n=min(12, len(one_per_group)), random_state=seed).itertuples()
        )
    fig, axes = plt.subplots(
        (len(examples) + 3) // 4, 8, figsize=(18, 3 * ((len(examples) + 3) // 4))
    )
    for axis in axes.flat:
        axis.axis("off")
    for i, sample in enumerate(examples):
        cell = load_cell(root / sample.path)
        core, periphery = central_pallor.regions(cell)
        image_axis, mask_axis = axes.reshape(-1, 2)[i]
        image_axis.imshow(cell.rgb)
        image_axis.set_title(f"{sample.group}, class {sample.target}", fontsize=8)
        overlay = np.zeros((*cell.mask.shape, 3))
        overlay[periphery] = [0.2, 0.5, 0.8]
        overlay[core] = [1, 0.5, 0]
        mask_axis.imshow(overlay)
        value = central_pallor.extract(cell)
        mask_axis.set_title(
            f"center - periphery: {value['center_periphery_difference']:.3f}", fontsize=8
        )
    fig.tight_layout()
    fig.savefig(output, dpi=100)
    plt.close(fig)


def run_validation(
    data: Path = Path("data/raw"), output: Path = Path("artifacts/brightness_validation")
) -> None:
    """Пересчитывает признаки и отчёты; изображения test не загружает."""
    root = find_root(data)
    index = build_index(root)
    output.mkdir(parents=True, exist_ok=True)
    tables, summaries, validity = {}, [], []
    for split in ("train", "val"):
        samples = index[index["split"] == split]
        table = samples.join(extract_table(root, samples, extract=extract))
        tables[split] = table
        table.to_csv(output / f"{split}_features.csv", index=False)
        summaries.append(summarize_hypotheses(table).assign(split=split).reset_index())
        for target, part in table.groupby("target"):
            valid = part[part["center_periphery_valid"] == 1]
            validity.append(
                {
                    "split": split,
                    "target": target,
                    "cells": len(part),
                    "groups": part["group"].nunique(),
                    "excluded": len(part) - len(valid),
                    "center_brighter_fraction": (valid["center_periphery_difference"] > 0).mean(),
                }
            )
        plot_regions(root, table, output / f"{split}_regions.png")
    pd.concat(summaries, ignore_index=True).to_csv(output / "summary.csv", index=False)
    pd.DataFrame(validity).to_csv(output / "regions.csv", index=False)
    compare_feature_sets(tables["train"], tables["val"]).to_csv(output / "models.csv")
    metadata = {
        "split_seed": SPLIT_SEED,
        "bootstrap_seed": 4,
        "n_resamples": 5000,
        "core_depth_fraction": central_pallor.CORE_DEPTH_FRACTION,
        "random_forest": {"n_estimators": 300, "random_state": 42, "threshold": 0.5},
        "feature_sets": FEATURE_SETS,
        "source": json.loads((data / "source.json").read_text())
        if (data / "source.json").exists()
        else None,
        "packages": {
            name: version(name)
            for name in ("numpy", "pandas", "scipy", "scikit-learn", "scikit-image")
        },
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/brightness_validation"))
    args = parser.parse_args()
    run_validation(args.data, args.out)
    print(f"Результаты сохранены в {args.out}")


if __name__ == "__main__":
    main()
