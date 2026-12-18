"""Новые модули подключаются без правок общего кода."""

import numpy as np
import pytest
from PIL import Image

from malaria_cells import features, hypotheses
from malaria_cells.hypotheses import rgb
from malaria_cells.images import Cell


@pytest.fixture
def cell():
    pixels = np.array([[(150, 90, 180), (0, 0, 0)]], dtype=np.uint8)
    hsv = np.asarray(Image.fromarray(pixels).convert("HSV"))
    return Cell(pixels, pixels.any(axis=2))


def test_rgb_can_run_independently(cell):
    assert rgb.extract(cell) == {"mean_red": 150, "mean_green": 90, "mean_blue": 180}


def test_all_features_preserve_read_only_cell(cell):
    before_rgb, before_mask = cell.rgb.copy(), cell.mask.copy()
    cell.rgb.setflags(write=False)
    cell.mask.setflags(write=False)
    cell.gray.setflags(write=False)
    values = features.extract_features(cell)
    assert values["mean_brightness"] > 0
    assert values["rms_contrast"] == 0
    assert values["center_periphery_valid"] == 0
    assert all(np.isfinite(value) for value in values.values())
    np.testing.assert_array_equal(cell.rgb, before_rgb)
    np.testing.assert_array_equal(cell.mask, before_mask)


@pytest.fixture
def modules(tmp_path, monkeypatch):
    monkeypatch.setattr(hypotheses, "__path__", [*hypotheses.__path__, str(tmp_path)])
    features._extractors.cache_clear()
    yield tmp_path
    features._extractors.cache_clear()


def test_new_module_joins_pipeline_without_registration(modules, cell):
    (modules / "sample_area.py").write_text(
        "def extract(cell): return {'area': cell.mask.sum()}"
    )
    (modules / "_notes.py").write_text("raise AssertionError")
    (modules / "helpers").mkdir()
    (modules / "helpers" / "__init__.py").write_text("raise AssertionError")
    values = features.extract_features(cell)
    assert values["mean_red"] == 150
    assert values["area"] == 1
    assert list(values).index("mean_red") < list(values).index("area")


def test_missing_extractor_names_module(modules, cell):
    (modules / "unfinished.py").touch()
    with pytest.raises(ValueError, match="unfinished.*extract"):
        features.extract_features(cell)


def test_empty_hypothesis_cannot_disappear_from_table(modules, cell):
    (modules / "empty.py").write_text("def extract(cell): return {}")
    with pytest.raises(ValueError, match="empty"):
        features.extract_features(cell)


@pytest.mark.parametrize("name", ["mean_red", "target", "path", "group", "split"])
def test_hypothesis_cannot_overwrite_columns(monkeypatch, cell, name):
    def other(cell):
        return {name: 0}

    monkeypatch.setattr(features, "_extractors", lambda: (rgb.extract, other))
    with pytest.raises(ValueError, match=name):
        features.extract_features(cell)
