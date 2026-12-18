"""Окно просмотра и классификации отдельных эритроцитов."""

import sys
from pathlib import Path

from PIL import UnidentifiedImageError
from PySide6.QtCore import QLibraryInfo, Qt, QThread, QTranslator
from PySide6.QtGui import QFont, QImage, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QMessageBox,
    QProgressBar,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from . import DEFAULT_MODEL
from .classifier import load_model, predict_cell
from .desktop.widgets import STYLE, FileLabel, Preview, button, icon, label
from .images import load_cell

CLASSES = {"Uninfected": "Без паразита", "Parasitized": "С паразитом"}
FORMATS = ("png", "jpg", "jpeg", "tif", "tiff", "bmp")
FILTER = "Снимки (" + " ".join(f"*.{ext}" for ext in FORMATS) + ")"


def model_path() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / DEFAULT_MODEL
    return Path(__file__).resolve().parents[2] / DEFAULT_MODEL


class Analysis(QThread):
    """Возвращает предпросмотр и прогноз для одних и тех же пикселей."""

    def __init__(self, path, model_path, model):
        super().__init__()
        self.path = path
        self.model_path = model_path
        self.model = model
        self.image = QImage()
        self.probabilities = {}
        self.error = ""

    def run(self):
        try:
            cell = load_cell(self.path)
            height, width = cell.rgb.shape[:2]
            self.image = QImage(
                cell.rgb.data, width, height, cell.rgb.strides[0], QImage.Format.Format_RGB888
            ).copy()
            if self.model is None:
                self.model = load_model(self.model_path)
            self.probabilities = predict_cell(self.model, cell)
        except FileNotFoundError:
            self.error = (
                "Снимок не найден."
                if self.image.isNull()
                else "Не найдена встроенная модель. Проверьте комплектность приложения."
            )
        except UnidentifiedImageError:
            self.error = "Файл повреждён или формат снимка не поддерживается."
        except Exception as exc:
            action = "открыть снимок" if self.image.isNull() else "получить прогноз"
            self.error = f"Не удалось {action}. {exc or type(exc).__name__}"


class Window(QWidget):
    def __init__(self, base: Path):
        super().__init__()
        self.model_path = base
        self.files = []
        self.index = 0
        self.model = None
        self.task = None
        self.close_requested = False
        self.setWindowTitle("Классификация эритроцитов")
        self.setWindowIcon(icon("cell", "#0f766e"))
        self.setObjectName("window")
        self.setAcceptDrops(True)
        self.resize(980, 620)
        self.setMinimumSize(780, 510)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.bar = self.toolbar()
        self.bar.hide()
        layout.addWidget(self.bar)
        body = QHBoxLayout()
        body.setSpacing(0)
        body.addLayout(self.viewer(), 1)
        self.sidebar = self.panel()
        self.sidebar.hide()
        body.addWidget(self.sidebar)
        layout.addLayout(body, 1)
        self.footer.hide()
        self.busy(False)
        for key, control in (("Ctrl+O", self.open), ("Left", self.prev), ("Right", self.next)):
            QShortcut(key, self, activated=control.click)

    def toolbar(self):
        bar = QWidget(objectName="toolbar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(16, 10, 16, 10)
        row.setSpacing(8)
        self.open = button("Выбрать файлы…", "open", primary=True)
        self.open.setToolTip("Выбрать один или несколько файлов (Ctrl+O)")
        self.open.clicked.connect(self.choose_images)
        self.prev = button("Предыдущий снимок (←)", "left")
        self.prev.clicked.connect(lambda: self.show_image(self.index - 1))
        self.next = button("Следующий снимок (→)", "right")
        self.next.clicked.connect(lambda: self.show_image(self.index + 1))
        self.counter = label("", "muted")
        row.addSpacing(8)
        row.addWidget(self.prev)
        row.addWidget(self.counter)
        row.addWidget(self.next)
        row.addStretch()
        return bar

    def viewer(self):
        column = QVBoxLayout()
        column.setSpacing(0)
        self.canvas = QWidget(objectName="canvas")
        self.stack = QStackedLayout(self.canvas)
        self.stack.setContentsMargins(0, 0, 0, 0)
        empty = QWidget()
        center = QVBoxLayout(empty)
        center.setSpacing(8)
        glyph = label("")
        glyph.setPixmap(icon("image", "#626862").pixmap(24, 24))
        self.hint = label("Перетащите снимки сюда", "title")
        self.hint.setWordWrap(True)
        center.addStretch()
        for item in (glyph, self.hint):
            item.setAlignment(Qt.AlignmentFlag.AlignCenter)
            center.addWidget(item)
        center.addSpacing(8)
        center.addWidget(self.open, 0, Qt.AlignmentFlag.AlignHCenter)
        center.addStretch()
        self.preview = Preview()
        self.stack.addWidget(empty)
        self.stack.addWidget(self.preview)
        column.addWidget(self.canvas, 1)
        self.footer = QWidget(objectName="footer")
        row = QHBoxLayout(self.footer)
        row.setContentsMargins(16, 6, 12, 6)
        self.filename = FileLabel()
        self.dimensions = label("", "muted")
        self.zoom = button("1:1")
        self.zoom.clicked.connect(self.toggle_zoom)
        row.addWidget(self.filename, 1)
        row.addWidget(self.dimensions)
        row.addSpacing(8)
        row.addWidget(self.zoom)
        column.addWidget(self.footer)
        return column

    def panel(self):
        panel = QWidget(objectName="panel")
        panel.setFixedWidth(318)
        col = QVBoxLayout(panel)
        col.setContentsMargins(24, 24, 24, 20)
        col.setSpacing(12)
        title = QHBoxLayout()
        title.addWidget(label("Прогноз", "title"))
        title.addStretch()
        self.copy = button("Скопировать результат", "copy")
        self.copy.clicked.connect(self.copy_result)
        title.addWidget(self.copy)
        col.addLayout(title)
        self.result = label("", "result")
        col.addWidget(self.result)
        self.message = label("", "muted")
        self.message.setWordWrap(True)
        col.addWidget(self.message)
        self.scores = QWidget()
        scores = QVBoxLayout(self.scores)
        scores.setContentsMargins(0, 0, 0, 0)
        scores.setSpacing(8)
        self.rows = {}
        for name in CLASSES:
            scores.addSpacing(8)
            line = QHBoxLayout()
            line.addWidget(label(name))
            line.addStretch()
            value = label("")
            line.addWidget(value)
            scores.addLayout(line)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setTextVisible(False)
            bar.setFixedHeight(6)
            scores.addWidget(bar)
            self.rows[name] = value, bar
        col.addWidget(self.scores)
        col.addStretch()
        col.addWidget(QFrame(objectName="rule"))
        note = label("Только для исследований. Прогноз модели не является диагнозом.", "muted")
        note.setWordWrap(True)
        col.addWidget(note)
        return panel

    def choose_images(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Снимки эритроцитов", "", FILTER)
        if paths:
            self.open_files([Path(p) for p in paths])

    def dragEnterEvent(self, event):
        if self.open.isEnabled() and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()]
        images = [p for p in paths if p.suffix.lower()[1:] in FORMATS]
        if not images:
            QMessageBox.information(self, "Выберите изображения", FILTER)
        elif self.open.isEnabled():
            self.open_files(images)
            event.acceptProposedAction()

    def open_files(self, paths):
        if self.loading or not paths:
            return
        if not self.files:
            self.bar.layout().insertWidget(0, self.open)
            self.open.show()
            self.bar.show()
            self.sidebar.show()
            self.footer.show()
        self.files = paths
        self.show_image(0)

    def busy(self, loading):
        # Задача занята до обработки finished в потоке интерфейса.
        self.loading = loading
        self.open.setEnabled(not loading)
        multiple = len(self.files) > 1
        self.prev.setVisible(multiple)
        self.next.setVisible(multiple)
        self.prev.setEnabled(not loading and self.index > 0)
        self.next.setEnabled(not loading and self.index + 1 < len(self.files))
        self.counter.setText(f"{self.index + 1} из {len(self.files)}" if multiple else "")

    def show_image(self, index):
        if self.loading or not 0 <= index < len(self.files):
            return
        self.index = index
        self.busy(True)
        self.scores.hide()
        self.copy.hide()
        self.result.hide()
        self.message.show()
        path = self.files[index]
        self.filename.set_path(path)
        self.dimensions.clear()
        self.zoom.hide()
        self.stack.setCurrentIndex(0)
        self.hint.setText("Обработка снимка…")
        self.update_canvas(False)
        self.message.setText("Обработка…")
        self.task = Analysis(path, self.model_path, self.model)
        self.task.finished.connect(self.complete)
        self.task.start()

    def update_canvas(self, loaded):
        self.canvas.setProperty("loaded", loaded)
        self.canvas.style().polish(self.canvas)

    def complete(self):
        task = self.task
        self.busy(False)
        if self.close_requested:
            self.close_requested = False
            self.close()
            return
        self.model = task.model
        if task.image.isNull():
            self.hint.setText("Снимок недоступен")
        else:
            self.update_canvas(True)
            self.stack.setCurrentIndex(1)
            self.preview.display(task.image)
            self.dimensions.setText(f"{task.image.width()} × {task.image.height()} px")
            self.zoom.show()
        if not task.probabilities:
            self.message.setText(task.error)
            return
        self.message.hide()
        winner = max(task.probabilities, key=task.probabilities.get)
        tied = len(set(task.probabilities.values())) == 1
        self.result.setText("Равные вероятности" if tied else CLASSES[winner])
        self.result.show()
        for name, probability in task.probabilities.items():
            value, bar = self.rows[name]
            value.setText(f"{probability:.1%}".replace(".", ","))
            bar.setObjectName("winner" if not tied and name == winner else "other")
            bar.style().polish(bar)
            bar.setValue(round(probability * 1000))
        self.scores.show()
        self.copy.show()

    def toggle_zoom(self):
        self.preview.fit = not self.preview.fit
        self.zoom.setText("1:1" if self.preview.fit else "Вписать")
        self.preview.refresh()

    def copy_result(self):
        lines = [self.files[self.index].name, self.result.text()]
        lines.extend(f"{name} {value.text()}" for name, (value, _) in self.rows.items())
        QApplication.clipboard().setText("\n".join(lines))

    def closeEvent(self, event):
        if self.loading:
            self.close_requested = True
            event.ignore()
        else:
            super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Malaria Cells")
    translator = QTranslator(app)
    if translator.load("qtbase_ru", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
        app.installTranslator(translator)
    app.setStyle("Fusion")
    font = QFont()
    font.setFamilies(["Calibri", "Noto Sans", "DejaVu Sans"])
    app.setFont(font)
    app.setStyleSheet(STYLE)
    window = Window(model_path())
    window.show()
    if len(sys.argv) > 1:
        window.open_files([Path(arg) for arg in sys.argv[1:]])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
