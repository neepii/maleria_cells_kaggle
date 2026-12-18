"""Проверки разделения данных и сравнения моделей без локального датасета."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from malaria_cells import validate_brightness as validation
from malaria_cells.images import Cell


def test_rgb_baseline_excludes_background():
    pixels = np.array([[(150, 90, 180), (100, 60, 120), (0, 0, 0)]], dtype=np.uint8)
    values = validation.extract(Cell(pixels, pixels.any(axis=2)))
    assert values["mean_red"] == 125
    assert values["mean_green"] == 75
    assert values["mean_blue"] == 150


def test_fixed_extractor_matches_combined_feature_set():
    rgb = np.full((5, 5, 3), 180, dtype=np.uint8)
    rgb[1:4, 1:4] = 220
    values = validation.extract(Cell(rgb, np.ones((5, 5), dtype=bool)))
    assert set(values) == set(validation.FEATURE_SETS["combined"])
    assert values["center_periphery_difference"] == pytest.approx(40 / 255)
    assert values["center_periphery_valid"] == 1


def frames():
    result = []
    for split in ("train", "val"):
        table = pd.DataFrame({"target": [0, 1] * 4})
        table["group"] = [f"{split}{i}" for i in range(len(table))]
        table["split"] = split
        table["path"] = "sensitive_metadata.png"
        for column in validation.FEATURE_SETS["combined"]:
            table[column] = table.target if column != "center_periphery_valid" else 1
        result.append(table)
    return result


def test_models_fit_only_training_features(monkeypatch):
    training, val = frames()
    observed = []
    real_forest = validation.RandomForestClassifier

    def forest(**kwargs):
        model = real_forest(**kwargs)
        fit = model.fit

        def checked_fit(x, y):
            assert list(x.columns) == list(validation.FEATURE_SETS.values())[len(observed)]
            pd.testing.assert_series_equal(y, training.target)
            observed.append(x.copy())
            return fit(x, y)

        model.fit = checked_fit
        return model

    monkeypatch.setattr(validation, "RandomForestClassifier", forest)
    result = validation.compare_feature_sets(training, val, n_estimators=10)
    assert len(observed) == 3
    assert result.roc_auc.eq(1).all()
    assert result[["fp", "fn"]].eq(0).all().all()


@pytest.mark.parametrize("bad_split", ["test", "train"])
def test_validation_rejects_wrong_split(bad_split):
    training, val = frames()
    val["split"] = bad_split
    with pytest.raises(ValueError):
        validation.compare_feature_sets(training, val)


def test_validation_rejects_shared_groups():
    training, val = frames()
    val.loc[0, "group"] = training.loc[0, "group"]
    with pytest.raises(ValueError, match="пересекаются"):
        validation.compare_feature_sets(training, val)


def test_region_atlas_handles_small_dataset(tmp_path):
    Image.new("RGB", (5, 5), (180, 160, 170)).save(tmp_path / "cell.png")
    table = pd.DataFrame({"target": [0, 1], "group": ["C1", "C2"], "path": ["cell.png"] * 2})
    output = tmp_path / "atlas.png"
    validation.plot_regions(tmp_path, table, output)
    with Image.open(output) as image:
        assert min(image.size) > 0


def test_full_validation_never_loads_test_images(tmp_path, monkeypatch):
    root = tmp_path / "data"
    for target, label in enumerate(("Uninfected", "Parasitized")):
        folder = root / label
        folder.mkdir(parents=True)
        for group in ("C1", "C4", "C2", "C5"):
            path = folder / f"{group}_cell.png"
            if group == "C5":
                path.write_bytes(b"Not an image: test must remain unread")
            else:
                Image.new("RGB", (5, 5), (100 + 50 * target, 80, 90)).save(path)
    compare = validation.compare_feature_sets
    monkeypatch.setattr(
        validation,
        "compare_feature_sets",
        lambda train, val: compare(train, val, n_estimators=10),
    )
    output = tmp_path / "report"
    validation.run_validation(root, output)
    summary = pd.read_csv(output / "summary.csv")
    assert set(summary["split"]) == {"train", "val"}
    assert len(summary) == 6
    assert len(pd.read_csv(output / "models.csv")) == 3
    assert set(pd.read_csv(output / "train_features.csv")["group"]) == {"C1", "C4"}
