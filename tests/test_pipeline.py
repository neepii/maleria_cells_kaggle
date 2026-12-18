"""Проверки на маленьком искусственном наборе без доступа к Kaggle."""

from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from malaria_cells.__main__ import main
from malaria_cells.dataset import LABELS, build_index, group_id, group_split
from malaria_cells.features import extract_features, extract_table
from malaria_cells.images import load_cell


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "cell_images"
    for label in LABELS:
        folder = root / label
        folder.mkdir(parents=True)
        (folder / "Thumbs.db").touch()
        for group in ("C5", "C2", "C1", "C4"):
            image = Image.new("RGB", (3, 2))
            image.putpixel((1, 0), (160, 30, 90))
            image.save(folder / f"{group}_thinF_IMG_cell_{LABELS[label]}.png")
    return root


@pytest.mark.parametrize(
    ("args", "split", "count"), [([], "train", 2), (["--split", "val"], "val", 1)]
)
def test_statistics(root, tmp_path, monkeypatch, args, split, count):
    monkeypatch.chdir(tmp_path)
    main(["statistics", "--data", str(root), *args])
    output = tmp_path / "artifacts" / "statistics" / split
    report = pd.read_csv(output / "statistics.csv").set_index("feature")
    assert set(report.index) == set(
        extract_features(load_cell(root / build_index(root).iloc[0]["path"]))
    )
    assert report["Uninfected_count"].eq(count).all()
    assert report["Parasitized_count"].eq(count).all()
    assert (output / "distributions.pdf").read_bytes().startswith(b"%PDF")
    markdown = (output / "report.md").read_text(encoding="utf-8")
    assert f"Выборка `{split}`" in markdown
    assert f"Всего клеток **{2 * count}**" in markdown
    assert "](statistics.csv)" in markdown and "](distributions.pdf)" in markdown
    for page, name in enumerate(report.index, start=1):
        assert f"### {page}. `{name}`" in markdown
        assert f"](plots/{page}.png)" in markdown
        with Image.open(output / "plots" / f"{page}.png") as image:
            image.verify()
    if count == 1:
        assert "—" in markdown and "nan" not in markdown.lower()


def test_index_ignores_nested_copy_and_keeps_groups_together(root):
    for label in LABELS:
        copy = root / "cell_images" / label
        copy.mkdir(parents=True)
        (copy / "C6.png").touch()
    index = build_index(root.parent)
    assert index["target"].value_counts().to_dict() == {0: 4, 1: 4}
    assert index["path"].is_unique
    assert index.groupby("group")["split"].nunique().eq(1).all()
    assert index["split"].value_counts().to_dict() == {"train": 4, "val": 2, "test": 2}
    assert all((root / path).is_file() for path in index["path"])
    pd.testing.assert_frame_equal(index, build_index(root))


def test_split_is_stable_across_cameras_and_machines():
    assert group_id("C47P8thinOriginalOlympusCX21_IMG_cell_1.png") == "C47"
    assert group_id("C47P8thin_Original_Motic_IMG_cell_2.png") == "C47"
    assert [group_split(g) for g in ("C101", "C100", "C109")] == ["train", "val", "test"]


def test_invalid_input(tmp_path, root):
    with pytest.raises(FileNotFoundError, match="Parasitized"):
        build_index(tmp_path / "missing")
    (root / "Uninfected" / "unknown.png").touch()
    with pytest.raises(ValueError, match="unknown.png"):
        build_index(root)
    black = tmp_path / "black.png"
    Image.new("RGB", (2, 2)).save(black)
    with pytest.raises(ValueError, match="фон"):
        load_cell(black)


def test_rgb_and_mask(root):
    cell = load_cell(root / build_index(root).iloc[0]["path"])
    assert cell.rgb.shape == (2, 3, 3)
    assert cell.rgb.dtype == "uint8"
    assert cell.rgb[cell.mask].tolist() == [[160, 30, 90]]


def test_features_exclude_background(root):
    cell = load_cell(root / build_index(root).iloc[0]["path"])
    features = extract_features(cell)
    assert [features[f"mean_{c}"] for c in ("red", "green", "blue")] == [160, 30, 90]


def test_rejects_missing_or_inconsistent_features(root):
    index = build_index(root)
    with pytest.raises(ValueError, match="нет изображений"):
        extract_table(root, index.iloc[:0])
    with pytest.raises(ValueError, match="Пустой набор"):
        extract_table(root, index, lambda cell: {})
    with pytest.raises(ValueError, match="значение"):
        extract_table(root, index, lambda cell: {"x": float("nan")})
    records = iter([{"x": 1.0}, {"y": 2.0}])
    with pytest.raises(ValueError, match="набор признаков"):
        extract_table(root, index, lambda cell: next(records))


@pytest.mark.parametrize(("extra_args", "per_class"), [([], 2), (["--limit", "1"], 1)])
def test_export_training_features(root, tmp_path, extra_args, per_class):
    output = tmp_path / "artifacts" / "features.csv"
    main(["--data", str(root), "--features", str(output), *extra_args])
    train = pd.read_csv(output)
    assert train["target"].value_counts().to_dict() == {0: per_class, 1: per_class}
    assert train["split"].eq("train").all()
    assert train["mean_red"].eq(160.0).all()
    assert train["mean_green"].eq(30.0).all()
    assert train["mean_blue"].eq(90.0).all()
    assert train["mean_brightness"].tolist() == pytest.approx(
        [(0.2125 * 160 + 0.7154 * 30 + 0.0721 * 90) / 255] * len(train)
    )
    assert train["rms_contrast"].eq(0.0).all()
    assert train["center_periphery_difference"].eq(0.0).all()
    assert train["center_periphery_valid"].eq(0.0).all()


def test_relative_root_is_anchored_before_process_pool(root, tmp_path, monkeypatch):
    index = build_index(root)
    extract_table(root, index)  # пул процессов запускается в текущем каталоге
    monkeypatch.chdir(root.parent)
    table = extract_table(Path(root.name), index)
    assert table["mean_red"].eq(160.0).all()
