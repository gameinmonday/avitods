# Совместный прогноз v3 и компактной модели

Есть два способа использовать микромодель. Первый добавляет её прогнозы как 11 признаков при обучении ранжировщика для первых 16 объявлений. Для каждого обучающего запроса эти вероятности вычисляет сеть, которая не видела этот запрос ни при обучении, ни при калибровке. Второй способ усредняет оценки v3 и ожидаемый вес от микромодели после стандартизации внутри выдачи.

## Подготовить файл для сдачи

Запускайте команды из корня репозитория в Linux с Python 3.12 и g++ с C++17.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r v2/requirements-extra.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu
python fetch.py
python v7/submit.py
```

`fetch.py` скачивает в `data/` файлы организаторов, включая `train.csv.gz`, `test.csv.gz` и `sample_submission.csv`. Веса микромодели обучаются с нуля. Подготовка семантических признаков v3 также скачивает словарь Navec. [Данные организаторов](https://disk.yandex.ru/d/j5Z5loitHyjUjg) · [Источник словаря](../v2/PRETRAINED.md)

По умолчанию запускается вариант с признаками микромодели. Это победитель сравнения двух гибридов на дне 3. Для отправки возьмите `results_v7_hybrid/tiny_shortlist/submission-top10.txt`. Рядом появятся полный CSV, его сжатая копия и контрольные суммы. [Зафиксированный выбор](reference/choice.json)

## Использовать готовые прогнозы

```bash
python v7/submit.py --reuse
python v7/submit.py --reuse --method simple_blend
python v7/submit.py --reuse --tiny-weight 0.20
```

Первый запуск читает `v7/shortlist/pred_test.npy`. Если этот файл ещё не рассчитан, он достраивает ранжировщик из признаков v3, `v3/baseline_test.npy`, `v6/tiny/probs_test.npy` и раздельных прогнозов микромодели для обучения. Исходные компоненты создают `python v3/submit.py` и `python v6/tiny.py run --stage test --train data/train.csv.gz --test data/test.csv.gz --out v6/tiny`.

Для второго запуска достаточно `v3/final_test.npy` и `v6/tiny/pred_test.npy`. Он смешивает v3 и микромодель с долями 95% и 5%. Третий запуск меняет эти доли на 80% и 20%. Каждая команда пишет результат в отдельную папку. Вместо массивов можно передать CSV с колонками `search_id,item_id,score` и произвольным порядком строк.

```bash
python v7/submit.py --reuse --method simple_blend \
  --v3-scores results_v3/submission.csv.gz --tiny-scores tiny_output/submission.csv
```

## Результаты

| NDCG@10 | День 2 | День 3, пять удержанных групп | День 4 |
|---|---:|---:|---:|
| v3 | 0,310875 | 0,303816 | 0,306170 |
| v3 с признаками микромодели | 0,309952 | 0,303575 | 0,306496 |
| Простая смесь 95/5, вес фиксирован | 0,310575 | 0,303583 | 0,305351 |
| Простая смесь 80/20, вес фиксирован | 0,311587 | 0,304416 | 0,303253 |

При подборе положительного веса на четырёх группах и оценке на пятой простая смесь набрала 0,303370. На всех подходящих выдачах дня 3 выбран вес 5%. Сравнение двух обязательных гибридов выбрало вариант с дополнительными признаками. У него прирост относительно v3 на дне 4 и снижение на дне 2. Для обычного решения конкурса команда `python v3/submit.py` по-прежнему собирает исходный ансамбль. [День 2](https://github.com/gameinmonday/avitods/blob/6297d0311a6caf9aba893c83042ebabb1706b7b2/v7/reference/day2.json) · [День 3](https://github.com/gameinmonday/avitods/blob/6297d0311a6caf9aba893c83042ebabb1706b7b2/v7/reference/day3_blends.json) · [День 4](https://github.com/gameinmonday/avitods/blob/6297d0311a6caf9aba893c83042ebabb1706b7b2/v7/reference/validation.json)
