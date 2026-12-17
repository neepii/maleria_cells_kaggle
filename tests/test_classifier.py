"""Обучение и прогноз без локального датасета."""

import joblib
import pytest
from PIL import Image

from malaria_cells.__main__ import main
from malaria_cells.classifier import predict, train
from malaria_cells.dataset import INDEX_COLUMNS, LABELS
from malaria_cells.features import extract_features
from malaria_cells.images import load_cell


@pytest.fixture
def data(tmp_path):
    colors = [(160, 40, 90), (40, 160, 100)]
    for label, target in LABELS.items():
        folder = tmp_path / label
        folder.mkdir()
        # На val цвета классов поменяны местами. Чтение test вызовет ошибку.
        Image.new("RGB", (32, 32), colors[target]).save(folder / "C101_train.png")
        Image.new("RGB", (32, 32), colors[1 - target]).save(folder / "C100_val.png")
        (folder / "C109_test.png").touch()
    return tmp_path


def test_training_and_prediction(data):
    path = data / "artifacts" / "model.joblib"
    metrics, matrix = train(data, path)
    assert metrics == {"Accuracy": 0, "Precision": 0, "Recall": 0, "F1": 0, "ROC-AUC": 0}
    assert matrix.tolist() == [[0, 1], [1, 0]]

    image = data / "Parasitized" / "C101_train.png"
    model = joblib.load(path)
    assert list(model.feature_names_in_) == list(extract_features(load_cell(image)))
    assert set(model.feature_names_in_).isdisjoint(INDEX_COLUMNS)
    probabilities = predict(path, image)
    assert sum(probabilities.values()) == pytest.approx(1)
    assert probabilities["Parasitized"] > 0.5

    train(data, path)
    assert predict(path, image) == probabilities

    model.feature_names_in_[0] = "removed_feature"
    joblib.dump(model, path)
    with pytest.raises(ValueError, match="Набор признаков"):
        predict(path, image)


def test_classifier_cli(data, monkeypatch, capsys):
    monkeypatch.chdir(data)
    main(["train", "--data", str(data)])
    assert "val ROC-AUC = 0.0000" in capsys.readouterr().out
    main(["predict", "Uninfected/C101_train.png"])
    output = capsys.readouterr().out
    assert "Uninfected =" in output and "Parasitized =" in output
    assert "Класс Uninfected" in output


@pytest.mark.parametrize(("group", "split"), [("C101", "train"), ("C100", "val")])
def test_missing_class(data, group, split):
    (data / "Parasitized" / f"{group}_{split}.png").unlink()
    with pytest.raises(ValueError, match=split):
        train(data, data / "model.joblib")


def test_failed_save_keeps_previous_model(data, monkeypatch):
    path = data / "model.joblib"
    path.write_bytes(b"original")

    def failed_dump(model, destination, compress):
        destination.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(joblib, "dump", failed_dump)
    with pytest.raises(OSError, match="disk full"):
        train(data, path)
    assert path.read_bytes() == b"original"
