"""Загрузка изображений и выделение клеток на чёрном фоне."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from skimage.color import rgb2gray


@dataclass(frozen=True)
class Cell:
    """Исходные цвета RGB и маска всех пикселей, кроме чёрного фона."""

    rgb: NDArray[np.uint8]
    hsv: NDArray[np.uint8]
    mask: NDArray[np.bool_]

    @cached_property
    def hsv(self) -> NDArray[np.uint8]:
        """HSV в шкале Pillow 0…255, без изменения конструктора Cell(rgb, mask)."""
        return np.asarray(Image.fromarray(self.rgb).convert("HSV"))

    @cached_property
    def gray(self) -> NDArray[np.float64]:
        """Яркость от 0 до 1. Все гипотезы используют один расчёт на клетку."""
        return rgb2gray(self.rgb)


def load_cell(path: Path) -> Cell:
    """Сохраняем размер изображения, чтобы не исказить геометрию и текстуру."""
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
        hsv = np.asarray(image.convert("HSV"))
    mask = np.any(rgb != 0, axis=2)
    if not mask.any():
        raise ValueError(f"На изображении {path} только чёрный фон")
    return Cell(rgb, hsv, mask)
