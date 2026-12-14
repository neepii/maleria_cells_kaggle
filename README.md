# Классификация изображений эритроцитов

Python-пакет для работы с [Malaria Cell Images Dataset](https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria/data).
Набор содержит изображения отдельных эритроцитов двух классов —
`Uninfected` (0) и `Parasitized` (1).

Пакет индексирует изображения, разбивает данные на выборки и собирает признаки
из модулей гипотез. Обученной модели в репозитории пока нет.

## Установка

Для управления окружением используется [uv](https://docs.astral.sh/uv/).
Из корня репозитория выполните

```sh
uv sync --locked
```

Команда создаст окружение `.venv` с Python 3.12 и зависимостями из `uv.lock`.
Для работы с ноутбуками доступна дополнительная группа зависимостей.

```sh
uv run --group notebooks jupyter lab
```

Ноутбук [`notebooks/brightness_hypotheses.ipynb`](notebooks/brightness_hypotheses.ipynb)
проверяет три гипотезы о яркости на `train`: показывает области клетки,
распределения признаков и разности средних с интервалами по группам.
В нём сохранён запуск на исправленном наборе данных, описанном ниже.

## Данные

Распакуйте архив Kaggle в `data/raw/`, сохранив исходные имена файлов.

```text
data/raw/cell_images/
├── Parasitized/
└── Uninfected/
```

Для воспроизведения ноутбука используется
[исправленный набор](https://www.kaggle.com/datasets/hasanalmuazzaz/malaria-cell-images-corrected),
версия 1: 13 029 изображений `Uninfected` и 13 132 `Parasitized`.
Скачать его и скопировать в `data/raw/cell_images/` можно командой

```sh
uv run --locked --with kagglehub python - <<'PY'
import json
import shutil
from pathlib import Path

import kagglehub

dataset = "hasanalmuazzaz/malaria-cell-images-corrected"
source = Path(kagglehub.dataset_download(f"{dataset}/versions/1"))
shutil.copytree(source / "cell_images", "data/raw/cell_images")
Path("data/raw/source.json").write_text(
    json.dumps({"dataset": dataset, "version": 1}, indent=2) + "\n"
)
PY
```

`kagglehub` запускается как временная зависимость для скачивания.
Команда требует сети и не перезаписывает существующий каталог данных.
Если изображения уже распакованы, укажите их расположение в `DATA_DIR`
ноутбука. Значения `DATASET` должны соответствовать источнику и версии.
Таблица ниже относится к исходному набору Kaggle из 27 558 изображений;
для исправленного набора фактические количества показаны в ноутбуке.

Чтобы проверить структуру каталогов и посмотреть распределение классов, выполните

```sh
uv run python -m malaria_cells
```

Другой каталог с данными можно указать через `--data`. Загрузчик выбирает
первую пару папок классов и пропускает вложенную копию набора из архива.

Идентификатор группы состоит из буквы `C` и следующих за ней цифр в имени файла.
Например, снимки `C47P8` с разных камер входят в группу `C47`.
Группировка сверена с [таблицами NIH](https://data.lhncbc.nlm.nih.gov/public/Malaria/).
Хеш идентификатора определяет выборку для всей группы. Состав локального
каталога на результат не влияет.

| Выборка | Uninfected | Parasitized | Всего |
| --- | ---: | ---: | ---: |
| `train` | 9 742 | 9 849 | 19 591 |
| `val` | 1 983 | 1 860 | 3 843 |
| `test` | 2 054 | 2 070 | 4 124 |
| Всего | 13 779 | 13 779 | 27 558 |

## Извлечение признаков

Для расчёта всех признаков на обучающей выборке выполните

```sh
uv run python -m malaria_cells --features artifacts/train.csv
```

Параметр `--limit 10` ограничивает расчёт первыми десятью изображениями
каждого класса. Укажите отдельный путь для пробного запуска, поскольку
команда перезаписывает выходной файл.

В CSV попадают признаки всех подключённых гипотез. Базовый модуль
[`rgb.py`](src/malaria_cells/hypotheses/rgb.py) вычисляет `mean_red`,
`mean_green` и `mean_blue` по пикселям клетки. Также вычисляются средняя
яркость `mean_brightness`, RMS-контраст `rms_contrast`, центральное
просветление `central_pallor` и флаг возможности его измерения
`central_pallor_valid`. Определения, ограничения и порядок проверки описаны
в [методике исследования гипотез](docs/hypotheses.md).

Маска исключает чисто чёрный фон и сохраняет размер изображения.
Служебные столбцы `path`, `target`,
`group`, `split` исключайте из входных признаков модели.

### Пример на Python

```python
from pathlib import Path

from malaria_cells.dataset import build_index, find_root
from malaria_cells.features import extract_features
from malaria_cells.images import load_cell

root = find_root(Path("data/raw"))
index = build_index(root)
sample = index[index["split"] == "train"].iloc[0]
cell = load_cell(root / sample["path"])
print(extract_features(cell))
```

## Как добавить свою гипотезу

Создайте файл в [`src/malaria_cells/hypotheses/`](src/malaria_cells/hypotheses/).
Назовите его по смыслу гипотезы, например `area.py`. В одном модуле можно
вернуть несколько связанных признаков.

```python
from malaria_cells.images import Cell


def extract(cell: Cell) -> dict[str, float]:
    """Площадь клетки в пикселях."""
    return {"cell_area": float(cell.mask.sum())}
```

При первом вызове `extract_features` пакет находит модули по алфавиту.
Регистрация в `features.py` или `__init__.py` не требуется. После добавления
файла перезапустите процесс Python или ядро ноутбука. Файлы с префиксом
`_` и вложенные пакеты пропускаются.

- Используйте `cell.rgb`, `cell.gray` и `cell.mask` только для чтения. Все функции получают
  одну и ту же клетку. Оставьте загрузку данных и запись CSV за пределами модуля.
- Для каждой клетки возвращайте непустой словарь с одинаковыми ключами
  и конечными числами. Выбирайте уникальные имена признаков, чтобы избежать
  пересечений с другими модулями и служебными столбцами.
- Добавьте тесты в отдельный файл, например `tests/test_area.py`.
  Используйте синтетические клетки, включая случай с одним пикселем.

Для отдельной проверки модуля передайте его функцию в `extract_table`.
Пример с RGB использует данные из примера выше.

```python
from malaria_cells.features import extract_table
from malaria_cells.hypotheses import rgb

print(rgb.extract(cell))
train = index[index["split"] == "train"].head(10)
print(extract_table(root, train, extract=rgb.extract))
```

## Проверки

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
```

Тесты используют синтетические изображения и работают без скачивания датасета.
