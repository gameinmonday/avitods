# Компактная модель действий покупателя

Модель с 77 835 обучаемыми параметрами обрабатывает запрос, заголовок объявления и 55 числовых признаков показа. Она предсказывает вероятность любого действия и вероятность контакта при условии действия. Из них получаются три взаимоисключающих исхода — пропуск, открытие без контакта и контакт. Порядок объявлений задаёт ожидаемый вес `P(открытие без контакта) + 3 × P(контакт)`.

Веса и текстовые представления обучаются с нуля на исходных показах. Категорию, цену, историю пользователя, pCTR и текстовые совпадения модель учитывает вместе с относительным положением объявления по этим признакам в выдаче. Для расчёта подавайте все объявления каждой выдачи вместе. Разные выдачи можно объединить в один пакет.

## Установка

Команды рассчитаны на Python 3.12 и CPU. Запускайте их из корня репозитория.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r v6/requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
```

Скачайте `train.csv.gz`, `test.csv.gz` и `sample_submission.csv` в папку `data/`. В репозитории есть и команда `python fetch.py`, которая скачивает файлы этой задачи и проверяет их контрольные суммы. [Данные организаторов](https://disk.yandex.ru/d/j5Z5loitHyjUjg)

## Готовая модель

Контрольная точка занимает 321 362 байта. Если хотите использовать обученную модель сразу, выполните команды ниже и перейдите к команде `predict`. В переносимом архиве этот файл уже лежит в `v6/checkpoints/tiny.pt`. [Скачать веса](https://raw.githubusercontent.com/gameinmonday/avitods/7834c9f327c85878f5704595ead17f61d02aa3a8/v6/checkpoints/tiny.pt)

```bash
mkdir -p tiny_output
curl -fL 'https://raw.githubusercontent.com/gameinmonday/avitods/7834c9f327c85878f5704595ead17f61d02aa3a8/v6/checkpoints/tiny.pt' -o tiny_output/model.pt
echo 'd512fa26a216515e534ec318c9e4ee83985fb469e035295bb399f47698cc64d0  tiny_output/model.pt' | sha256sum -c -
```

## Обучение и прогноз

```bash
mkdir -p tiny_output
python v6/tiny.py train --train data/train.csv.gz --model tiny_output/model.pt
python v6/tiny.py predict --data data/test.csv.gz --model tiny_output/model.pt \
  --template data/sample_submission.csv --output tiny_output/submission.csv \
  --probabilities-output tiny_output/outcomes.csv.gz
python data/pack_submission.py tiny_output/submission.csv --candidates data/test.csv.gz \
  --output tiny_output/submission-top10.txt
```

Модель записывает строки в порядке шаблона. Последняя команда проверяет пары и конечность оценок, затем применяет официальный формат упаковки. На площадку отправляется `tiny_output/submission-top10.txt`.

## Вызов из Python

```python
import pandas as pd
from v6.tiny import expected_gain, load_checkpoint, predict_proba, prepare_frame

model, config = load_checkpoint("tiny_output/model.pt")
frame = pd.read_csv("one_search.csv", dtype={"search_id": str, "item_id": str})
probabilities = predict_proba(model, config, prepare_frame(frame))
ranking = frame.assign(score=expected_gain(probabilities)).sort_values(
    ["search_id", "score", "item_id"], ascending=[True, False, True]
)
```

Порядок столбцов в `probabilities` соответствует весам `[0, 1, 3]`. Для повторных запросов загрузите веса один раз и передавайте полные выдачи в `prepare_frame`.

На дне 4 модель, обученная на днях 0–2, получила NDCG@10 **0,283802** против **0,263564** у pCTR и **0,306170** у конкурсного ансамбля v3. Финальная контрольная точка использует для обучения и калибровки все пять доступных дней. [Проверка качества и калибровки](https://github.com/gameinmonday/avitods/tree/experiments/tiny-decision/v6/reference)
