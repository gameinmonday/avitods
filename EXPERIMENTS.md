# Каталог решений V1–V8 и смеси 99/1

Проверено 9 декабря 2026 года. На GitHub доступны семь веток с кодом и отчётами. Теги отсутствуют. На приватном сайте доступны готовые ответы для Stepik. Раунды V4 и V5 сохранили ответ V3 после проверки альтернатив. [Репозиторий](https://github.com/gameinmonday/avitods) · [Приватные файлы](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/)

| Версия | Назначение и код на GitHub | NDCG@10, дни 0–4 | Готовый ответ на приватном сайте |
|---|---|---:|---|
| V1 | Первое сравнение бустинга и нейросети, выбранная смесь. История `main`, [e8da34f](https://github.com/gameinmonday/avitods/tree/e8da34f506ef95c16e5044fa3f5fa0b9c36ca905) | В пятидневной таблице V1 отсутствует. День 4 — 0,30059847 | [TXT V1](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/current/submission-top10.txt) |
| V2 | Ансамбль семи моделей. История `main`, [3baa981](https://github.com/gameinmonday/avitods/tree/3baa9819fb1f9c047e692c587c96af6601279147) | 0,30958874 | [TXT V2](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/v2/submission-top10.txt) |
| V3 | Повторное ранжирование первых 16 кандидатов. Код выбранной модели [941adbb](https://github.com/gameinmonday/avitods/tree/941adbbe773c18cb0ee45eb430dc9c192d040d31), полный раунд `experiments/round-3` [b028470](https://github.com/gameinmonday/avitods/tree/b0284707a390b2b91016fcfe59c02de4afdda074) | 0,31047686 | [TXT V3](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/downloads/v3/submission-top10.txt) |
| V4 | Семь экспериментов, в том числе XGBoost, CatBoost PairLogit и сиамская сеть. Ветка `experiments/round-4`, [eb8dd08](https://github.com/gameinmonday/avitods/tree/eb8dd080f758d6c92692a7d8718a5d93ff2f5da1) | 0,31047686 у итогового V3 | [TXT V3, общий результат](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/downloads/v3/submission-top10.txt) |
| V5 | Пять экспериментов с калибровкой, ценой, атрибутами запроса, лесом и кандидатами за первой десяткой. Ветка `experiments/round-5`, [d35cd57](https://github.com/gameinmonday/avitods/tree/d35cd57b528ffbf389b233cb4f1599a7e57d82c6) | 0,31047686 у итогового V3 | [TXT V3, общий результат](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/downloads/v3/submission-top10.txt) |
| V6 | Компактная модель действий покупателя. Ветка `experiments/tiny-decision`, [7834c9f](https://github.com/gameinmonday/avitods/tree/7834c9f327c85878f5704595ead17f61d02aa3a8). Обученные веса сохранены в GitHub и на сайте | 0,29214366 у самостоятельной модели. Итоговый ансамбль раунда сохранил V3 | [TXT малой модели](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/tiny/submission-top10.txt) · [веса](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/tiny/tiny.pt) |
| V7 | Предсказания малой модели как признаки ранжировщика. Ветка `experiments/v3-with-tiny`, [6297d03](https://github.com/gameinmonday/avitods/tree/6297d0311a6caf9aba893c83042ebabb1706b7b2) | 0,31008434 | [TXT гибрида](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/v7/submission-top10.txt) |
| 99/1 | Фиксированная смесь 99% V3 и 1% малой модели. Скоры отдельно стандартизируются внутри выдачи. Параметр `--tiny-weight 0.01` в `v7/submit.py`, ветка `main`, [ca9a16b](https://github.com/gameinmonday/avitods/tree/ca9a16b422c682f3afd48068e1b46a4cf7306a47) | 0,31043990 | [TXT 99/1](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/downloads/blend99/submission-top10.txt) |
| V8 | Эксперимент с весами компонентов V3. Ветка `experiments/v8-weights`, [258b946](https://github.com/gameinmonday/avitods/tree/258b9461136b25e55a353e7800a81ff83ef59b15) | 0,31058172. На дне 4 — 0,30504281 против 0,30616959 у V3 | [TXT V8](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/downloads/v8/submission-top10.txt) |

**Оценка.** Средние за пять дней рассчитаны по 31 292 выдачам с действиями. День 0 проверен внутри дня по двум частям. Для V8 дни 0–2 использованы для настройки, день 3 — для выбора финалиста. Эти данные описывают историческую проверку. На сайте также доступны отдельные ответы смесей 95/5 и 80/20. Для долей малой модели 2,5% и 10% в проверенных релизах найдены метрики, отдельные TXT не найдены. [Пятидневная таблица](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/metrics/five-days.xlsx) · [Подробности V8](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/v8/five-days.csv) · [TXT 95/5](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/v7/blend05-top10.txt) · [TXT 80/20](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/v7/blend20-top10.txt)

**Код, скоры и веса.** В деревьях семи удалённых веток найдены код, рецепты и отчёты. Полные массивы `.npy` и упакованные `submission-top10.txt` в этих деревьях отсутствуют. Готовый файл весов `v6/checkpoints/tiny.pt` отслеживается в ветках малой модели и V7. Остальные обученные модели требуют проверки конкретного артефакта или повторного обучения. В текущей рабочей среде для V4 сохранены валидационные скоры всех семи кандидатов, причём тестовый вектор по пути из манифеста есть только у `buyer_repeat`. Для V5 есть валидационные скоры всех пяти кандидатов, индивидуальных тестовых векторов по путям манифеста нет. Итоговые `v3/final_test.npy`, `v4/final_test.npy` и `v5/final_test.npy` совпадают по SHA-256 `3c21abb4ad973c2e0236d8d0a2682f2e6f0699593b599037d728eb07fed970e2`. Локальные обучающие кэши зависят от срока жизни облачной среды. [Итог V4](https://github.com/gameinmonday/avitods/blob/eb8dd080f758d6c92692a7d8718a5d93ff2f5da1/v4/reference/release_identity.json) · [Итог V5](https://github.com/gameinmonday/avitods/blob/d35cd57b528ffbf389b233cb4f1599a7e57d82c6/v5/reference/export.json)

**Проверка файлов.** Из опубликованной приватной версии сайта № 9 взят коммит исходников `b2c1548e5c99966f885b46aa7b0ad6331f0bbcd4`. Проверенные пути TXT входят в дерево этого коммита, и их содержимое в локальном checkout совпадает с соответствующими файлами решений. SHA-256 TXT V3 — `50c269c46d8aaff8a4a293c1b4aa7cdae18d98ceb664757ed7953aa418e2f44f`, смеси 99/1 — `c03684a4ae90b6f76c7d7a56952111160c80d0d48d613e6b017711d115838ec0`. Удалённые SHA веток можно повторно проверить командой `git ls-remote --heads https://github.com/gameinmonday/avitods.git`.

## Новые проверки после смеси 99/1

В этой ветке сохранены код, рецепты и результаты новых экспериментов. Текстовая поправка V9 получила отдельный проверенный TXT. [Раунды V9–V10 и сравнение по дням](v9/README.md) · [Скачать TXT на приватном сайте](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/#text-v9)

V11 содержит тест простой линейной поправки внутри топ-12 и проверку различий между размеченными и тестовыми выдачами. V12 содержит нормировку по короткому списку и текстовую поправку с учётом разницы соседних скоров. [Таблица сдвига признаков V11](v11/reference/shift/shift_table.csv) · [Проверка V12 и TXT](v12/README.md)

V13 проверил штраф за явные аксессуары в заголовке при запросе конкретной модели устройства. V14 ограничил текстовую прибавку V12 при слабом согласии микромодели. Оба варианта близки к V12, разница на пяти днях меньше 0,000004 NDCG. [V13](v13/reference/accessory_gate/report.json) · [V14](v14/reference/text_tiny/report.json) · [Итоговая таблица](v9/reference/five_days_comparison.csv)

## Новые проверки после V12

Для V15 добавлена замена одного объявления на границе первой десятки. Итоговый TXT лежит на приватном сайте. Остальные эксперименты V15–V18 и диагностика охвата сохраняются в виде кода и отчётов. [V15 и инструкция воспроизведения](v15/README.md) · [Скачать TXT V15](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/#boundary-v15) · [Сравнение всех кандидатов по пяти дням](v9/reference/five_days_comparison.csv)

## Проверки после V15

[Повторы показов и упаковка V20–V21](v21/README.md) · [Сравнение 43 вариантов](v21/reference/comparison.csv) · [TXT V21](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/#v21)

## Новые модели поверх V21

[Рецепты V22–V26](v22/README.md) · [Сравнение по пяти дням](v22/reference/comparison.csv) · [Три файла для отправки](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/#v25)

## Выбор модели по признакам выдачи

[V27 и воспроизведение](v27/README.md) · [Полное сравнение](v27/reference/comparison.csv) · [Скачать TXT V27](https://poisk-stepik-d7r3h2.drycharm67.chatgpt.site/#v27)
