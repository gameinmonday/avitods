# V8. Источники прогнозов

Все команды выполняются из корня решения. V8 смешивает восемь прогнозов на объявление. Семь исходных моделей и расположение их массивов для каждого среза перечислены в `v2/frozen/choice.json` в разделе `manifest`. Восьмой прогноз даёт модель `hard16`, которая переставляет объявления внутри короткого списка V3.

## Подготовка файла для соревнования

Если прогнозы V3 уже рассчитаны и установлен код V8, достаточно двух команд.

```bash
python v8/submit.py --check-baseline
python v8/submit.py --recipe v8/reference/choice.json --out results_v8/submission
```

Первая команда проверяет точное восстановление тестовых скоров V2 и V3 из компонентов. Проверка на исходном исследовательском наборе прошла для всех 979 632 строк. Вторая команда применяет зафиксированные веса и создаёт `submission-top10.txt`. Если веса только что подобраны локально, передайте `--recipe results_v8/choice.json`. Для получения одного `scores.npy` добавьте `--scores-only`.

Нужны семь массивов из полей `test` манифеста, `cache/{g_test,item_test}.npy`, `v3/shortlist/family_test.npy`, `v3/{baseline_test,final_test}.npy`, сохранённые конфигурации V2/V3 и исходные файлы в `data/` для упаковки. В свежей копии с кодом V8 эти компоненты собирает производственный конвейер V3.

```bash
python fetch.py
python v3/submit.py
```

Среда исходного решения — Linux, Python 3.12, g++ с C++17, зависимости `requirements.txt`, `v2/requirements-extra.txt` и CPU-сборка PyTorch из README. В V3 используется внешний словарь Navec, его источник и контрольная сумма указаны в [описании модели](../v2/PRETRAINED.md). В исходном коммите `ca9a16b` у `v2/frozen/models/vechistory.json` пропущено поле `loss`, хотя код этой версии обращается к нему по ключу. Для сборки в такой копии требуется восстановить значение по умолчанию тренера `softmax`. В изолированных папках сравнения это делает `fold_runner.py init`.

## Повторный подбор весов на размеченных днях

| Срез | Обучение базовых моделей | Откуда загружаются прогнозы |
|---|---|---|
| День 0 | Другая половина выдач дня 0 | `results_all_days/work/day0_fold{0,1}/`, внутри пути `test` и `split/test_rows.npy` |
| День 1 | День 0 | `all_days/work/day1/`, внутри пути `test` и `provenance/test_rows.npy` |
| День 2 | Дни 0–1 | Поля `early` манифеста и `v3/{baseline_early,final_early,shortlist/family_early}.npy`. Порядок проверяется по `fold2/cache/{g_test,item_test}.npy` |
| День 3 | Дни 0–2 | Семь массивов `valid`, пять `v3/shortlist/family_fold*.npy`, `v3/selection/baseline_fold*.npy`, `v3/selection/shortlist/{inc_fold*.npy,day3_oof.csv.gz}` |
| День 4 | Дни 0–2 | Семь массивов `valid` и `v3/{baseline_valid,final_valid,shortlist/family_valid}.npy`. Индексы дня извлекаются из `cache/{valid_mask,day_train}.npy` |

Чтобы воспроизвести день 0 и день 1, к checkout нужны три исследовательских скрипта. В истории дня 0 номер половины равен младшему биту первого байта SHA‑256 строкового `search_id`. Обе половины сохраняют исходный порядок строк. В `--source` передайте путь к Git-копии, содержащей коммит `ca9a16b422c682f3afd48068e1b46a4cf7306a47`, в `--asset` — файл Navec. Перед запуском нужны исходные CSV, официальный упаковщик и этот архив словаря.

```bash
python features.py
python results_all_days/scripts/day0_folds.py prepare
python all_days/prepare_day.py --source data/train.csv.gz --day 1 --out all_days/work/day1
for fold_dir in results_all_days/work/day0_fold0 results_all_days/work/day0_fold1 all_days/work/day1; do
  python all_days/fold_runner.py init --fold-dir "$fold_dir" --source "$PWD" --asset "$PWD/v2/models/navec_hudlit.tar"
  python all_days/fold_runner.py v3 --fold-dir "$fold_dir"
done
```

День 2 исторически строился через `python reproduce.py earlier` после подготовки признаков и выбора исходных моделей V1. Внутренний `earlier_fold.py` создаёт размеченный train дней 0–1 и test дня 2, а прогнозы и дополнительные признаки создают последующие шаги V1/V2/V3. Дни 3 и 4 физически делят одни массивы `valid`; для проверочных выдач дня 3 V3 дополнительно сохранила пять вариантов смешивания. В ветке `experiments/round-3` историческая последовательность приведена в `v3/replay_round.py` и `v3/shortlist_select.py`. Полные исторические команды `reproduce.py validate`, `v2/reproduce_v2.py experiment` и `v3/replay_round.py all` проводят также оценку дня 4. Для подбора V8 с отложенным днём 4 используются уже сохранённые прогнозы.

После восстановления перечисленных массивов команды `python v8/tune.py early` и `python v8/tune.py day3` применяют новый подбор весов. В `main` исходного коммита `ca9a16b` опубликован сборщик тестового прогноза V3. Файлы `all_days/`, скрипт построения половин дня 0, массивы предыдущих экспериментов и код V8 в этот коммит не входили. Для точного повторения исторической проверки нужны соответствующие команды и артефакты исследования. Итоговый CSV и таблица NDCG содержат меньше информации, чем восемь исходных скоров каждой строки.
