# MarketScreener ML (Case 2 — 2engine)

Решение задачи определения направления рынка (`direction-state` на таймфрейме `1m`) для платформы MarketScreener.

## 1. Установка окружения

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

## 2. Подготовка данных (локально)

Исходный архив с историческими данными **не хранится в Git** (добавлен в `.gitignore`).
Создайте папку `data/` в корне репозитория и распакуйте архив так, чтобы получилась следующая структура:

```text
marketscreener-ml/
└── data/
    ├── manifests/
    │   ├── 2026-10-download-manifest.json
    │   ├── 2026-10-sha256sums.txt
    │   └── 2026-10-verification.json
    ├── raw/
    │   └── marketscreener/
    │       └── YYYY-MM-DD/
    │           └── SYMBOL.csv
    └── README.md
```

Проверка целостности архива (из папки `data/`):

```bash
cd data && sha256sum -c manifests/2026-10-sha256sums.txt && cd ..
```

## 3. Основные команды

**Запуск тестов контракта и пайплайна:**

```bash
pytest
```

**Аудит исходного датасета и генерация `manifests/dataset-manifest.json`:**

```bash
python -m src.data.audit_dataset
```

**Запуск тестового инференса (на фикстуре):**

```bash
python -m src.infer
```

## 4. Полный цикл воспроизведения пайплайна (Часть 1 — 1m)

После распаковки архива с данными в папку `data/` весь пайплайн воспроизводится последовательным запуском модулей:

1. **Аудит исходного датасета и генерация `manifests/dataset-manifest.json`:**
   ```bash
   python -m src.data.audit_dataset
   ```
2. **Генерация таргетов `direction-state` (`-1`, `0`, `1`) без `signal_barrier`:**
   ```bash
   python -m src.labels.build_labels
   ```
3. **Обучение модели `LightGBM` на CPU, сравнение с бейзлайнами и расчёт метрик:**
   ```bash
   python -m src.train
   ```
4. **Нарезка реального тестового окна и запуск инференса:**
   ```bash
   python -m src.data.make_fixtures
   python -m src.infer
   ```
5. **Запуск автотестов контракта, идемпотентности и защиты от утечек:**
   ```bash
   python -m pytest
   ```

## 5. Улучшенная модель 1m и проверка `rd_value`

**Внимание:** историческая колонка `rd_value` содержит информацию о будущих ценах.
Метрики всех моделей с `rd_value` завышены, включая исходную модель `1m`.
Доказательства и результаты находятся в `reports/improved-1m.md`.

Запустите проверку и обучение (нужны папка `data/` и метки из раздела 4):

```bash
python -m src.data.check_rd_value
python -m src.train_improved
```

| Модель | Macro F1 на test | Комментарий                              |
| ------ | ---------------- | ---------------------------------------- |
| `full` | 0.5724           | использует `rd_value`, оценка завышена   |
| `safe` | 0.3735           | не использует `rd_value`, честная оценка |

## 6. Старшие таймфреймы (бонусная Часть 2)

Модуль `src/data/resample.py` собирает бары `5m`, `15m`, `1h`, `4h` и `1D` из минутных свечей.
Бар создается только из полного набора минут. Если в интервале есть разрыв, бар отбрасывается.

Запустите разметку, обучение и оценку для всех таймфреймов (нужна папка `data/`):

```bash
python -m src.train_multi_tf
```

Чтобы выбрать часть таймфреймов, передайте их списком: `--timeframes 5m 15m 1h`.

Скрипт создает файлы:

| Файл                               | Содержимое                                        |
| ---------------------------------- | ------------------------------------------------- |
| `reports/multi-timeframe.md`       | метод, данные и метрики по таймфреймам            |
| `manifests/multi-timeframe.json`   | те же цифры в машиночитаемом виде                 |
| `artifacts/model_lgbm_<tf>.joblib` | модель для каждого таймфрейма (не хранится в Git) |

Тесты ресемплинга и сплита находятся в `tests/test_resample.py` и `tests/test_multi_tf.py`.

## 7. Дашборд для презентации и HTTP API

Дашборд показывает данные, схему валидации, метрики, влияние порога уверенности, предсказания на тестовых днях, проверки контракта и результаты бонусных частей.
Запустите его из корня репозитория:
```bash
streamlit run app/dashboard.py
```

| Раздел | Что показывает | Что нужно |
|---|---|---|
| 1. Задача и данные | статистика датасета и распределение классов | `manifests/` (есть в Git) |
| 2. Пайплайн и валидация | этапы пайплайна и сплит по датам | `manifests/`, `configs/` |
| 3. Результаты 1m | Macro F1, F1 по классам, матрицы ошибок, важность признаков, честная оценка без `rd_value` | `manifests/` |
| 4. Порог уверенности | метрики без порога и с порогом для 1m, 5m, 15m; зависимость Macro F1 от порога | `manifests/`, `demo/predictions_test.csv.gz` |
| 5. Демо на тестовых днях | цена, разметка, прогнозы без порога и с порогом, вероятности по минутам | `demo/predictions_test.csv.gz` |
| 6. Контракт инференса | статусы `OK / DUPLICATE / WARMUP / STALE / INVALID / ERROR`, уверенность и срабатывание порога | `fixtures/sample_window_1m.json` |
| 7. Проверка rd_value | корреляция `rd_value` с будущей доходностью, модели с `rd_value` и без него | `manifests/` |
| 8. Старшие таймфреймы | Macro F1 по таймфреймам, надежность оценки, подбор модели и порога для 5m и 15m | `manifests/` |
| 9. Развороты | разметка разворотов, сравнение моделей с бейзлайнами, простые правила на 5m, контракт | `manifests/`, `reports/reversal-experiments/` |

Датасет и модель не хранятся в Git. Поэтому для разделов 4 и 5 создайте демо-набор на компьютере, где они есть:
```bash
python -m src.demo.export_demo --symbols 10
```
Скрипт сохраняет предсказания для 10 инструментов за тестовые дни (`> val_end_date`). Файл небольшой, его можно добавить в Git.
В демо-наборе хранится прогноз без порога и вероятности классов. Дашборд применяет порог сам, поэтому порог можно менять без новой выгрузки.
Без файла модели раздел 6 работает в режиме заглушки: проверки контракта те же, но прогноз всегда `NEUTRAL`.
Без модели `artifacts/reversal_lgbm_1m.joblib` раздел 9 не показывает таблицу контракта разворотов.

HTTP API для интеграции (подробно в `reports/integration.md`):
```bash
uvicorn src.service.app:app --port 8000
```

## 8. Структура артефактов и отчётов

Подбор гиперпараметров и порога уверенности для `5m` и `15m` (выбор по val, test один раз):

```bash
python -m src.tune_multi_tf
```

Результаты: `reports/multi-timeframe-tuning.md` и `manifests/multi-timeframe-tuning.json`.
Выбранные модели вместе с порогом: `artifacts/model_lgbm_5m_tuned.joblib` и `artifacts/model_lgbm_15m_tuned.joblib`.

Для онлайн-режима используйте `OnlineAggregator` из `src/data/resample.py`.
Он копит закрытые минуты, отдает окно из 64 баров и сохраняет состояние в JSON (`save_state`, `load_state`).

- `manifests/` — паспорта датасета (`dataset-manifest.json`), правил разметки (`label-definition.json`), схемы 29 признаков (`feature-schema.json`) и обученной модели (`model-manifest.json`, **Macro F1 = 0.4487** на отложенной тестовой выборке).
- `reports/` — отчёт по аудиту данных (`data-audit.md`), оценка моделей (`evaluation.md`), карточка модели (`model-card.md`) и описание контракта инференса (`integration.md`).
- `fixtures/sample_window_1m.json` — эталонный входной JSON-пакет `[64][6]` для проверки сервиса.

## 9. Эксперименты определения разворота

Протокол и результаты исследования на 5m сохранены в `reports/reversal-experiments/`, сводный вывод — в `reports/reversal-experiments/summary.md`. Отрицательные и смешанные результаты также включены в отчёты.

Запуск всех экспериментов:

```bash
python -m experiments.reversal.run all
```

Отдельные этапы: `baseline`, `structure`, `divergence`, `exhaustion`, `mean_reversion`, `cusum`, `meta`, `candlesticks`.

## 10. Детектор разворотов на 1m (Бонусная Часть 3)

```bash
python -m src.labels.build_reversal_labels
python -m src.train_reversal
python -m src.train_reversal --exclude-rd  # сопоставимый прогон без rd_*
python -m src.infer_reversal
python -m src.train_catboost_reversal  # историческое бинарное сравнение с CatBoost
python -m src.train_reversal_comparison  # XGBoost, ExtraTrees, SGD и candidate-CatBoost
```

Генератор создаёт метки смены устойчивых состояний `BUY_HOLD <-> SELL_HOLD` через deadband без `signal_barrier`. Отчёт с event-based Precision/Recall/F1, задержкой обнаружения и сравнением с базовыми детекторами сохраняется в `reports/reversal.md`.
