"""Тесты окон на искусственных данных без дисплея и сети."""

import sys
from threading import Event

import joblib
import pytest
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QComboBox

from malaria_cells.classifier import predict, train
from malaria_cells.dataset import LABELS
from malaria_cells.gui import Window, model_path


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication(["tests", "-platform", "offscreen"])


@pytest.fixture
def window(app, tmp_path):
    widget = Window(tmp_path / "base.joblib")
    widget.show()
    yield widget
    widget.close()


def finish(app, task):
    assert task.wait(15000)
    app.processEvents()


def test_initial_screen(window):
    assert window.open.text() == "Выбрать файлы…"
    assert window.open.isVisible()
    center = window.open.mapTo(window, window.open.rect().center())
    assert abs(center.x() - window.rect().center().x()) <= 1
    assert center.y() > window.hint.mapTo(window, window.hint.rect().bottomLeft()).y()
    assert window.sidebar.isHidden()
    assert not window.findChildren(QComboBox)


def test_predict_and_navigate(app, tmp_path, window):
    for name, target in LABELS.items():
        folder = tmp_path / name
        folder.mkdir()
        for group in ("C101", "C100"):
            Image.new("RGB", (4, 6), (30, 60, 100 + target * 90)).save(folder / f"{group}.png")
    image = tmp_path / "Parasitized/C100.png"
    invalid = tmp_path / "broken.png"
    invalid.touch()
    train(tmp_path, window.model_path)
    window.open_files([image, invalid])
    finish(app, window.task)
    assert window.open.isVisible()
    assert window.sidebar.isVisible()
    assert window.task.probabilities == predict(window.model_path, image)
    assert window.result.text() == "С паразитом"
    assert window.scores.isVisible()
    window.zoom.click()
    assert window.preview.pixmap().size() == window.task.image.size()
    window.next.click()
    assert not window.scores.isVisible()
    finish(app, window.task)
    assert "повреждён" in window.message.text()
    assert window.copy.isHidden()
    window.prev.click()
    finish(app, window.task)
    assert window.scores.isVisible()


def test_missing_model(app, window, tmp_path):
    image = tmp_path / "cell.png"
    Image.new("RGB", (4, 6), "pink").save(image)
    window.open_files([image])
    finish(app, window.task)
    assert "Не найдена встроенная модель" in window.message.text()
    assert window.scores.isHidden()


def test_reentry_blocked_until_finished_is_processed(app, window, tmp_path, monkeypatch):
    started, resume = Event(), Event()

    def pause_loading(path):
        started.set()
        resume.wait(10)
        raise FileNotFoundError

    monkeypatch.setattr("malaria_cells.gui.load_cell", pause_loading)
    paths = [tmp_path / "first.png", tmp_path / "second.png"]
    window.open_files(paths)
    task = window.task
    try:
        assert started.wait(5)
        window.open_files([tmp_path / "other.png"])
        window.show_image(1)
        assert window.task is task
        assert window.files == paths
        assert window.index == 0
    finally:
        resume.set()
        assert task.wait(15000)

    # Поток завершён, но сигнал finished ещё в очереди Qt.
    window.show_image(1)
    assert window.task is task
    app.processEvents()
    window.show_image(1)
    finish(app, window.task)
    assert window.index == 1


def test_close_with_finished_signal_pending(app, window, tmp_path):
    window.open_files([tmp_path / "missing.png"])
    assert window.task.wait(15000)
    assert not window.close()
    assert not window.close()
    app.processEvents()
    assert not window.isVisible()


def test_invalid_model_and_black_background(app, window, tmp_path):
    joblib.dump({"invalid": True}, window.model_path)
    image = tmp_path / "клетка.png"
    Image.new("RGB", (5, 5), "red").save(image)
    window.open_files([image])
    finish(app, window.task)
    assert "случайный лес" in window.message.text()
    assert window.scores.isHidden()
    assert window.preview.isVisible()
    Image.new("RGB", (5, 5)).save(image)
    window.open_files([image])
    finish(app, window.task)
    assert "чёрный фон" in window.message.text()
    assert window.preview.isHidden()


def test_equal_probabilities(app, window, tmp_path, monkeypatch):
    monkeypatch.setattr("malaria_cells.gui.load_model", lambda path: object())
    monkeypatch.setattr(
        "malaria_cells.gui.predict_cell", lambda model, cell: dict.fromkeys(LABELS, 0.5)
    )
    image = tmp_path / "cell.jpg"
    Image.new("RGB", (10, 10), "pink").save(image)
    window.open_files([image])
    finish(app, window.task)
    assert window.result.text() == "Равные вероятности"
    assert all(value.text() == "50,0%" for value, _ in window.rows.values())
    assert window.result.textFormat() == Qt.TextFormat.PlainText


def test_bundled_model_path(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert model_path() == tmp_path / "artifacts/random_forest.joblib"
