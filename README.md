# Классификация изображений эритроцитов

Python-пакет для работы с [Malaria Cell Images Dataset](https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria/data).
Набор содержит изображения отдельных эритроцитов двух классов —
`Uninfected` (0) и `Parasitized` (1).

Пакет индексирует изображения, разбивает данные на выборки и вычисляет
цветовые признаки. Обученной модели в репозитории пока нет.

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

## Данные

Распакуйте архив Kaggle в `data/raw/`, сохранив исходные имена файлов.

```text
data/raw/cell_images/
├── Parasitized/
└── Uninfected/
```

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

Для расчёта средних значений каналов RGB на обучающей выборке выполните

```sh
uv run python -m malaria_cells --features artifacts/train.csv
```

Параметр `--limit 10` ограничивает расчёт первыми десятью изображениями
каждого класса. Укажите отдельный путь для пробного запуска, поскольку
команда перезаписывает выходной файл.

В CSV сохраняются признаки `mean_red`, `mean_green`, `mean_blue` и служебные
столбцы `path`, `target`, `group`, `split`. В расчёт входят все пиксели,
кроме чисто чёрного фона. Маска сохраняет исходный размер изображения.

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

## Проверки

```sh
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

Тесты используют синтетические изображения и работают без скачивания датасета.
