# Выполнять из корня проекта после обучения модели для выпуска.
$ErrorActionPreference = 'Stop'
$model = 'artifacts/release/random_forest.joblib'
if (-not (Test-Path -LiteralPath $model -PathType Leaf)) {
    throw "Run uv run --locked python -m malaria_cells train --model $model first."
}

uv run --locked --group build pyinstaller --windowed --onedir --noconfirm --name MalariaCells `
    --specpath build --workpath build/windows --distpath dist `
    --collect-submodules malaria_cells.hypotheses `
    --add-data "$((Resolve-Path $model).Path):artifacts" `
    --exclude-module matplotlib --exclude-module tkinter --exclude-module pytest `
    scripts/desktop.py
exit $LASTEXITCODE
