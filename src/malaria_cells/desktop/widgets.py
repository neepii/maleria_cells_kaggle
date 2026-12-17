"""Общие элементы окон приложения."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import QLabel, QPushButton, QSizePolicy

STYLE = """
QWidget { color: #232523; font-size: 16px; }
QWidget#window, QWidget#panel { background: #ffffff; }
QLabel#muted { color: #626862; font-size: 15px; }
QLabel#title { font-size: 19px; font-weight: bold; }
QLabel#result { font-size: 25px; font-weight: bold; }
QWidget#toolbar { background: white; border-bottom: 1px solid #dadeda; }
QWidget#panel { border-left: 1px solid #dadeda; }
QWidget#canvas { background: #f5f5f4; }
QWidget#canvas[loaded=true] { background: black; }
QWidget#footer { background: #fafaf9; border-top: 1px solid #dadeda; }
QFrame#rule { background: #e1e4e1; max-height: 1px; min-height: 1px; }
QPushButton {
    background: white; border: 1px solid #cbd0cb; border-radius: 5px;
    padding: 5px 12px; min-height: 22px;
}
QPushButton:hover { background: #f1f4f2; }
QPushButton:pressed { background: #e3ebe7; }
QPushButton:disabled { color: #8a918c; border-color: #e7e9e7; }
QPushButton#icon { padding: 4px; min-width: 24px; border-color: transparent; }
QPushButton#primary { background: #0f766e; color: white; border-color: #0f766e; }
QPushButton#primary:hover { background: #115e59; }
QPushButton#primary:disabled { background: #e7ebe9; color: #646f68; border-color: #e7ebe9; }
QPushButton:focus { border-color: #0f766e; }
QProgressBar { background: #e9ece9; border: none; border-radius: 3px; }
QProgressBar::chunk { background: #0f766e; border-radius: 3px; }
QProgressBar#other::chunk { background: #929b95; }
QToolTip { background: white; color: #232523; border: 1px solid #cbd0cb; }
"""

_PATHS = {
    "open": "M3 18V5h7l2 3h9v3M3 19l3-8h16l-3 8Z",
    "left": "m15 6-6 6 6 6",
    "right": "m9 6 6 6-6 6",
    "copy": "M9 9h11v12H9z M5 15H3V3h11v2",
    "image": "M3 4h18v16H3Z M3 17l6-6 5 5 3-3 4 4 M17 9a1 1 0 1 1-2 0 1 1 0 0 1 2 0",
    "cell": "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0 M16 12a4 4 0 1 1-8 0 4 4 0 0 1 8 0",
}


def icon(name: str, color: str = "#39433e") -> QIcon:
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="48" height="48">'
        f'<path fill="none" stroke="{color}" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round" d="{_PATHS[name]}"/></svg>'
    )
    return QIcon(QPixmap.fromImage(QImage.fromData(svg.encode(), "SVG")))


def label(text: str, style: str = "") -> QLabel:
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setObjectName(style)
    return widget


def button(text: str, glyph: str = "", *, primary: bool = False) -> QPushButton:
    widget = QPushButton(text if not glyph or primary else "")
    if primary:
        widget.setObjectName("primary")
    if glyph:
        widget.setIcon(icon(glyph, "#ffffff" if primary else "#39433e"))
        if not primary:
            widget.setObjectName("icon")
            widget.setToolTip(text)
            widget.setAccessibleName(text)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    return widget


class FileLabel(QLabel):
    def __init__(self):
        super().__init__()
        self.name = ""
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def set_path(self, path):
        self.name = path.name
        self.setToolTip(str(path.absolute()))
        self.refresh()

    def refresh(self):
        self.setText(
            self.fontMetrics().elidedText(self.name, Qt.TextElideMode.ElideMiddle, self.width())
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh()


class Preview(QLabel):
    """Вписывает оригинал в окно без изменения пропорций."""

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setContentsMargins(24, 24, 24, 24)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.original = QPixmap()
        self.fit = True

    def display(self, image: QImage):
        self.original = QPixmap.fromImage(image)
        self.refresh()

    def refresh(self):
        if self.original.isNull():
            self.clear()
        elif self.fit:
            self.setPixmap(
                self.original.scaled(
                    self.contentsRect().size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        else:
            self.setPixmap(self.original)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh()
