"""Проверки пайплайна статистического анализа текстурных и цветовых гипотез."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from malaria_cells import analysis_texture_color as analysis

FEATURES = {
    "gray_entropy",
    "gray_entropy_norm",
    "red_entropy",
    "green_entropy",
    "blue_entropy",
    "purple_hue_fraction",
    "purple_hue_dark_fraction",
    "purple_hue_wide_fraction",
    "lbp_0",
    "lbp_1",
    "lbp_2",
    "lbp_3",
    "lbp_4",
    "lbp_5",
    "lbp_6",
    "lbp_7",
    "lbp_8",
    "lbp_9",
}


def analysis_table() -> pd.DataFrame:
    bins = np.array([0.70, 0.10, 0.10, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0])
    uninfected_bins = np.array([0.10, 0.40, 0.20, 0.10, 0.10, 0.10, 0.0, 0.0, 0.0, 0.0])
    rows = []
    for group_index in range(8):
        group = f"C{group_index + 1}"
        for target in (0, 1):
            shift = 0.0 if target == 0 else 1.0
            for cell_index in range(4):
                histogram = bins if target == 1 else uninfected_bins
                rows.append(
                    {
                        "group": group,
                        "target": target,
                        "gray_entropy": 0.1 + 0.01 * cell_index + 0.3 * shift,
                        "purple_hue_fraction": 0.1 + 0.01 * cell_index + 0.2 * shift,
                        "purple_hue_wide_fraction": 0.15 + 0.01 * cell_index + 0.25 * shift,
                        **{f"lbp_{index}": value for index, value in enumerate(histogram)},
                    }
                )
    return pd.DataFrame(rows)


def test_build_analysis_table_keeps_target_group_and_features(tmp_path):
    first = np.zeros((9, 9, 3), dtype=np.uint8)
    first[2:7, 2:7] = (120, 40, 140)
    second = np.zeros((9, 9, 3), dtype=np.uint8)
    second[2:7, 2:7] = (200, 80, 90)
    Image.fromarray(first).save(tmp_path / "first.png")
    Image.fromarray(second).save(tmp_path / "second.png")
    samples = pd.DataFrame(
        {
            "path": ["first.png", "second.png"],
            "target": [0, 1],
            "group": ["C1", "C1"],
            "split": ["train", "train"],
        },
        index=[10, 20],
    )

    table = analysis.build_analysis_table(tmp_path, samples)

    assert list(table.index) == [10, 20]
    assert list(table["target"]) == [0, 1]
    assert list(table["group"]) == ["C1", "C1"]
    assert FEATURES <= set(table.columns)
    assert "path" not in table.columns
    assert np.isfinite(table[list(FEATURES)].to_numpy(dtype=float)).all()


def test_load_analysis_table_rejects_test_split():
    with pytest.raises(ValueError, match="train и val"):
        analysis.load_analysis_table(Path("data/raw"), "test")


def test_analyze_table_returns_primary_sensitivity_and_summary():
    result = analysis.analyze_table(
        analysis_table(),
        split="train",
        n_permutations=99,
        n_bootstrap=200,
        seed=4,
    )

    assert set(result) == {"paired", "lbp", "summary"}
    paired = result["paired"]
    lbp = result["lbp"]
    summary = result["summary"]

    assert len(paired) == 4
    assert set(paired["hypothesis"]) == {"entropy", "purple"}
    assert len(lbp) == 2
    assert set(lbp["metric"]) == {"chi2", "js"}
    assert set(summary["hypothesis"]) == {"entropy", "lbp", "purple"}
    assert np.isfinite(paired.loc[paired["analysis"] == "primary", "p_holm"]).all()
    assert paired.loc[paired["analysis"] == "sensitivity", "p_holm"].isna().all()
    assert (paired.loc[paired["analysis"] == "sensitivity", "decision"] == "sensitivity").all()
    assert (lbp.loc[lbp["analysis"] == "sensitivity", "decision"] == "sensitivity").all()
    assert (summary["decision"] == "supported").all()


def test_run_analysis_writes_artifacts(tmp_path, monkeypatch):
    table = analysis_table()
    monkeypatch.setattr(analysis, "load_analysis_table", lambda data_dir, split: table)
    out_dir = tmp_path / "results"

    analysis.run_analysis(
        tmp_path,
        "train",
        out_dir,
        n_permutations=19,
        n_bootstrap=20,
        seed=4,
    )

    for name in ("features.csv", "paired.csv", "lbp.csv", "summary.csv", "metadata.json"):
        assert (out_dir / name).is_file()
    metadata = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["split"] == "train"
    assert metadata["n_cells"] == len(table)
    assert metadata["n_groups"] == 8
    assert metadata["n_permutations"] == 19
    assert metadata["seed"] == 4
