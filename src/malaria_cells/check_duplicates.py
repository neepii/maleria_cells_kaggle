"""Поиск одинаковых изображений внутри выборок и между ними."""

import argparse
from hashlib import sha256
from pathlib import Path
from struct import pack

from PIL import Image

from malaria_cells.dataset import SPLITS, build_index, find_root


def pixel_hash(path: Path) -> str:
    with Image.open(path) as image:
        digest = sha256(pack(">II", *image.size))
        digest.update(image.convert("RGB").tobytes())
    return digest.hexdigest()


def check_duplicates(data: Path, report: Path) -> int:
    root = find_root(data)
    index = build_index(data)
    index["sha256"] = [pixel_hash(root / path) for path in index["path"]]
    duplicates = index[index.duplicated("sha256", keep=False)].copy()
    duplicates["cross_split"] = duplicates.groupby("sha256")["split"].transform("nunique") > 1
    report.parent.mkdir(parents=True, exist_ok=True)
    duplicates.sort_values(["sha256", "split", "path"]).to_csv(report, index=False)

    print(f"Проверено файлов: {len(index)}, уникальных изображений: {index['sha256'].nunique()}")
    for split in SPLITS:
        hashes = index.loc[index["split"] == split, "sha256"]
        print(f"{split}: {len(hashes)} файлов, лишних копий: {hashes.duplicated().sum()}")
    shared = duplicates.loc[duplicates["cross_split"], "sha256"].nunique()
    print(f"Уникальных изображений в нескольких выборках: {shared}")
    print(f"Отчёт: {report}")
    return int(shared > 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw"))
    parser.add_argument("--report", type=Path, default=Path("artifacts/duplicates.csv"))
    args = parser.parse_args()
    return check_duplicates(args.data, args.report)


if __name__ == "__main__":
    raise SystemExit(main())
