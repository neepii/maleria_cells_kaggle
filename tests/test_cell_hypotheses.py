"""Проверяем, что все три гипотезы попадают в общую таблицу."""

import pandas as pd
from PIL import Image

from malaria_cells.features import extract_table


def test_single_purple_pixel_in_feature_table(tmp_path):
    Image.new("RGB", (1, 1), (160, 30, 90)).save(tmp_path / "cell.png")
    table = extract_table(tmp_path, pd.DataFrame({"path": ["cell.png"]}))
    row = table.iloc[0]
    assert row["brightness_asymmetry"] == 0
    assert row["solidity"] == row["circularity"] == 1
    assert row["dark_purple_fraction"] == row["largest_spot_share"] == 1
    assert row["dark_purple_in_range"] == 0
