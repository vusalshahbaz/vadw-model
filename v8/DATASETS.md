# Датасеты в экспериментах VADW (v8)

Числа пересчитаны по файлам 2026-12-20. Исходники: `datasets/`, очищенные данные: `src/v7/data/`,
данные с оценками VADW: `src/v8/outputs4/`. Скрипты: `src/v7/prep_datasets.py` (очистка),
`src/v8/extractvadw.py` (оценки VADW), `src/v8/xgbclassify.py` (классификация).

## Таблица для статьи (исправленная)

| Threat type | Name | Reference | Classes |
|---|---|---|---|
| Spam | SMS Spam Collection | (Almeida et al., 2011) | ham / spam |
| Phishing | Balanced SMS dataset | (Munoz & Islam, 2025) | ham / spam / smishing |
| Offensive content | HateXplain | (Mathew et al., 2021) | normal / abusive |
| Hate speech | Davidson | (Davidson et al., 2017) | normal / abusive |
| Disinformation | LIAR | (Wang, 2017) | true / false |
| Disinformation | ISOT | (Ahmed et al., 2017) | real / fake |

Что изменено:

- **Davidson:** было «normal / hate speech». Класс 1 состоит из offensive (5 714) и hate (424),
  то есть hate в нём только 7%.
- **ISOT:** было «true / false». В данных классы называются real / fake.
- **DynaHate** тоже посчитан, но в таблице его нет: добавить его или не приводить его результаты.

## Объёмы

| Датасет | Исходно | После очистки | В экспериментах | Класс 0 | Класс 1 |
|---|---|---|---|---|---|
| SMS Spam Collection | 5 574 | 5 159 | 5 159 | ham 4 518 | spam 641 |
| Munoz & Islam | 10 191 | 7 928 | 7 928 | ham 3 393 | spam 1 927 + smishing 2 608 |
| HateXplain | 20 148 | 19 192 | 19 192 | normal 7 789 | abusive 11 403 |
| Davidson | 24 783 | 24 577 | 7 372 (30%) | normal 1 234 | abusive 6 138 |
| LIAR | 12 836 | 12 765 | 8 042 | true 4 502 | false 3 540 |
| ISOT | 44 898 | 39 096 | 39 096 | real 21 195 | fake 17 901 |
| DynaHate (нет в таблице) | – | 41 131 | 41 131 | nothate 18 966 | hate 22 165 |

## Сабсеты и классы

- **SMS Spam Collection:** все тексты после очистки.
- **Munoz & Islam:** исходно по 3 397 сообщений в каждом классе, после удаления дубликатов баланса нет.
  - `munoz`, классификация: ham против spam + smishing.
  - `munoz`, графики: ham против smishing, spam исключён.
  - `munoz-original`: 3 класса, ham / spam / smishing.
- **HateXplain:** метка по большинству аннотаторов, посты без большинства удалены.
  Abusive = hatespeech (5 930) + offensive (5 473).
- **Davidson:** случайные 30% каждого исходного класса, seed 42.
  Normal = neither (1 234), abusive = offensive (5 714) + hate (424).
- **LIAR:** только явные метки, только текст утверждения (без автора и контекста).
  - true = true (2 050) + mostly-true (2 452)
  - false = false (2 493) + pants-fire (1 047)
  - исключены half-true (2 621) и barely-true (2 102)
- **ISOT:** все тексты после очистки, заголовок + текст статьи.

## Очистка

Одинаковая для всех датасетов: HTML-символы раскодированы, @упоминания заменены на `@user`, ссылки на `http`,
лишние пробелы убраны, пустые тексты и дубликаты удалены. Если у одинаковых текстов разные метки,
остаётся первая строка (в Munoz таких текстов 47).

## Оценка

XGBoost, stratified 5-fold cross-validation, seed 42. Официальные разбиения train / val / test
у LIAR и HateXplain объединены, поэтому результаты нельзя напрямую сравнивать с работами,
где метрики посчитаны на официальном тесте.

## Выборка для обучения модели VADW

По `dataset-creation/sampling_notes.txt`: 7 000 текстов, по 1 000 из SMS Spam, Munoz, Davidson, HateXplain,
DynaHate, GoEmotions и EmoBank. При обучении SMS Spam и Davidson исключаются. LIAR и ISOT в выборке нет.

## Ограничения

- **ISOT, вероятная утечка источника:** «(Reuters)» встречается в 99,2% настоящих новостей и в 0,04% фейковых.
  TF-IDF может узнавать источник, а не фейк. Из текстов эта метка не удалена.
- **ISOT, длина:** медиана 378 слов, а модель VADW читает максимум 256 токенов,
  поэтому большинство статей оценено только по началу.
- **Пересечение с обучением VADW:** часть текстов Munoz, HateXplain и DynaHate модель могла видеть при обучении.
  Метки классов в обучении не использовались.
- **Munoz:** сообщения созданы с помощью LLM, поэтому высокие результаты могут отчасти отражать стиль генерации.

## Ссылка на Munoz

Muñoz, M., Islam, M. (2025). A balanced dataset for spam and smishing detection using large language models (LLMs).
Mendeley Data, V1. https://doi.org/10.17632/vmg875v4xs.1
