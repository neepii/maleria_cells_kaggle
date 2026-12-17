#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash scripts/build-desktop.sh [--bundle-xcb]"
    echo "Requires Linux x86_64, uv, binutils and artifacts/release/random_forest.joblib."
    echo "--bundle-xcb downloads Ubuntu/Debian XCB libraries without installing them."
}

bundle=false
case "${1:-}" in
    --bundle-xcb) bundle=true ;;
    -h|--help) usage; exit 0 ;;
    "") ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi

cd "$(dirname "$0")/.."
if [[ $(uname -sm) != "Linux x86_64" ]]; then
    echo "Run on Linux x86_64 or WSL2." >&2
    exit 1
fi
model=artifacts/release/random_forest.joblib
if [[ ! -s $model ]]; then
    echo "Missing model. Run uv run --locked python -m malaria_cells train --model $model" >&2
    exit 1
fi

# Keep Linux dependencies separate from the Windows environment in shared WSL checkouts.
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$PWD/build/venv-linux}"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
uv run --locked --group build pyinstaller --onedir --name MalariaCells \
    --specpath "$work" --workpath "$work/build" --distpath "$work/dist" \
    --collect-submodules malaria_cells.hypotheses --add-data "$PWD/$model:artifacts" \
    --exclude-module matplotlib --exclude-module tkinter --exclude-module pytest \
    scripts/desktop.py

app="$work/dist/MalariaCells"
if $bundle; then
    (
        cd "$work"
        apt-get download libxcb-cursor0 libxcb-icccm4 libxcb-util1 libxcb-image0 \
            libxcb-keysyms1 libxcb-render-util0 libxcb-shape0
        for package in *.deb; do dpkg-deb -x "$package" libs; done
        cp -a libs/usr/lib/x86_64-linux-gnu/libxcb*.so.* "$app/_internal/"
        cp -a libs/usr/share/doc "$app/licenses"
    )
fi

plugin=$(find "$app" -name libqxcb.so -print -quit)
deps=$(LD_LIBRARY_PATH="$app/_internal" ldd "$plugin")
if grep -q 'not found' <<< "$deps"; then
    grep 'not found' <<< "$deps" >&2
    echo "Install the missing libraries or use --bundle-xcb on Ubuntu/Debian." >&2
    exit 1
fi
QT_QPA_PLATFORM=offscreen timeout 60 "$app/MalariaCells" --self-test
archive=MalariaCells-Linux-x64.tar.gz
tar -C "$work/dist" -czf "$work/$archive" MalariaCells
gzip -t "$work/$archive"
mkdir -p dist
mv "$work/$archive" "dist/$archive"
(cd dist && sha256sum "$archive" | tee "$archive.sha256")
echo "Built dist/$archive"
