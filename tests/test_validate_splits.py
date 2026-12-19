import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from malaria_cells import validate_splits


def test_group_splits_and_shuffled_labels(tmp_path, monkeypatch):
    (tmp_path / "Uninfected").mkdir()
    (tmp_path / "Parasitized").mkdir()
    index = pd.DataFrame(
        {
            "group": [f"C{i // 2}" for i in range(14)],
            "target": [0, 1] * 7,
            "split": ["train"] * 8 + ["val"] * 4 + ["test"] * 2,
        }
    )
    fits = []

    def features(root, samples):
        assert set(samples["split"]) == {"train", "val"}
        return pd.DataFrame({"signal": samples["target"]})

    class RecordingTree(DecisionTreeClassifier):
        def fit(self, x, y):
            assert list(x.columns) == ["signal"]
            fits.append((x.index.tolist(), list(y)))
            return super().fit(x, y)

    monkeypatch.setattr(validate_splits, "build_index", lambda root: index)
    monkeypatch.setattr(validate_splits, "extract_table", features)
    monkeypatch.setattr(validate_splits, "RandomForestClassifier", lambda **kw: RecordingTree())
    results = validate_splits.compare_splits(tmp_path)

    assert len(results) == 16
    assert results["val"].eq(4).all()
    assert results["accuracy"].iloc[:6].eq(1).all()
    for rows, labels in fits[:6]:
        assert index.loc[rows, "group"].value_counts().eq(2).all()
        assert labels == index.loc[rows, "target"].tolist()
    for rows, labels in fits[6:]:
        assert rows == fits[0][0]
        assert sorted(labels) == sorted(fits[0][1])
    assert any(labels != fits[0][1] for _, labels in fits[6:])
