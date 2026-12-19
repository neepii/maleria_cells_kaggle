import pandas as pd
import pytest
from PIL import Image

from malaria_cells.check_duplicates import check_duplicates


@pytest.mark.parametrize(("group", "shared"), [("C1", False), ("C5", True)])
def test_duplicates(tmp_path, group, shared):
    healthy = tmp_path / "Uninfected"
    infected = tmp_path / "Parasitized"
    healthy.mkdir()
    infected.mkdir()
    image = Image.new("RGB", (4, 8), "red")
    image.save(healthy / "C1_a.png", compress_level=0)
    image.save(infected / f"{group}_b.png", compress_level=9)
    image.resize((8, 4)).save(healthy / "C1_c.png")
    report = tmp_path / "out" / "duplicates.csv"

    assert check_duplicates(tmp_path, report) == int(shared)
    rows = pd.read_csv(report)
    assert set(rows.path) == {"Uninfected/C1_a.png", f"Parasitized/{group}_b.png"}
    assert rows.cross_split.tolist() == [shared, shared]

    Image.new("RGB", image.size, "blue").save(infected / f"{group}_b.png")
    assert check_duplicates(tmp_path, report) == 0
    assert pd.read_csv(report).empty
