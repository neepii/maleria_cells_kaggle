"""Проверяем, что признаки трёх гипотез попадают в общую таблицу."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from malaria_cells.features import extract_table


def test_texture_and_color_features_join_the_table(tmp_path):
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    rgb[2:6, 2:6] = (120, 40, 140)
    rgb[2:4, 2:6] = (200, 80, 90)
    Image.fromarray(rgb).save(tmp_path / "cell.png")

    table = extract_table(tmp_path, pd.DataFrame({"path": ["cell.png"]}))
    row = table.iloc[0]

    assert row["gray_entropy"] > 0
    assert row["gray_entropy_norm"] == pytest.approx(row["gray_entropy"] / 8)
    assert row["purple_hue_fraction"] > 0
    assert sum(row[f"lbp_{index}"] for index in range(10)) == pytest.approx(1.0)
    assert all(np.isfinite(row[column]) for column in table.columns)
