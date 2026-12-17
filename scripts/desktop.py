"""Точка входа PyInstaller и проверка готовой сборки."""

import sys
from multiprocessing import freeze_support


def self_test() -> int:
    from math import isclose
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from PIL import Image
    from PySide6.QtWidgets import QApplication

    from malaria_cells.gui import Window, model_path

    app = QApplication([sys.argv[0]])
    window = Window(model_path())
    window.show()
    with TemporaryDirectory() as folder:
        image = Path(folder) / "cell.png"
        Image.new("RGB", (64, 64), (172, 91, 123)).save(image)
        window.open_files([image])
        window.task.wait()
        app.processEvents()
        scores = window.task.probabilities
        if not window.scores.isVisible() or not isclose(sum(scores.values()), 1):
            raise RuntimeError(window.task.error or "Missing prediction")
        print(scores)
    window.close()
    return 0


if __name__ == "__main__":
    freeze_support()
    if sys.argv[1:] == ["--self-test"]:
        raise SystemExit(self_test())

    from malaria_cells.gui import main

    raise SystemExit(main())
