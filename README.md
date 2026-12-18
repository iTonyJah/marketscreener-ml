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
Финальные веса моделей (`artifacts/*.joblib`), манифесты, отчёты, фикстуры и демо-набор включены в репозиторий, поэтому тесты, инференс, mock-получатель, HTTP API и дашборд работают сразу после `pip install -r requirements.txt` без повторного обучения.

Для полного воспроизведения обучения создайте папку `data/` в корне репозитория и распакуйте архив так, чтобы получилась следующая структура:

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

**Запуск полного набора автотестов (контракт, mock-получатель, API, дашборд, пайплайн):**

```bash
pytest -v
```

**Запуск инференса на эталонной фикстуре (`model-window-64x6-v1`):**

```bash
python -m src.infer
```

**Сквозной прогон в версионированный mock-получатель (`mock-signal-receiver-v1`):**

```bash
python -m src.transport.mock_receiver --input fixtures/sample_window_1m.json
```

**Аудит исходного датасета и генерация `manifests/dataset-manifest.json`:**

```bash
python -m src.data.audit_dataset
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
3. **Обучение модели `LightGBM` на CPU (с `purge + embargo` на границах сплитов), сравнение с бейзлайнами и расчёт метрик:**
   ```bash
   python -m src.train
   ```
4. **Оценка каузального порога уверенности (`val -> test`):**
   ```bash
   python -m src.postprocess.apply_filters
   ```
5. **Нарезка эталонного окна, запуск инференса и сквозной доставки в mock-получатель:**
   ```bash
   python -m src.data.make_fixtures
   python -m src.infer
   python -m src.transport.mock_receiver --input fixtures/sample_window_1m.json
   ```
6. **Запуск всех автотестов:**
   ```bash
   pytest -v
   ```

## 5. Улучшенная модель 1m и проверка `rd_value`

**Внимание (актуализировано по ответам заказчика от 16.12.2026):** историческая колонка `rd_value` в октябрьских CSV содержит информацию из незавершённых старших интервалов. 16 декабря расчёт `rd_value` в API перевели на завершённые интервалы, но **исторические октябрьские CSV не пересчитывались**, а окончательность `rd_value` в `v1` не гарантируется. Поэтому метрики всех моделей с `rd_value` на архиве завышены и не доказывают онлайн-качество; честным онлайн-ориентиром служит модель `safe` (без `rd_value`). Доказательства, Confusion Matrix, Recall по активным классам и анализ границ `00:00 / 04:00 / 08:00 UTC` приведены в `reports/improved-1m.md`.

Запуск проверки и парного обучения (нужны папка `data/` и метки из раздела 4):

```bash
python -m src.data.check_rd_value
python -m src.train_improved
```

| Модель | Macro F1 на test | Комментарий                                                      |
| ------ | ---------------- | ---------------------------------------------------------------- |
| `full` | 0.5711           | использует `rd_value`, offline-оценка завышена                   |
| `safe` | 0.3735           | без `rd_value`, честный онлайн-ориентир (`Recall -1/1`: 0.219/0.181) |

## 6. Старшие таймфреймы (бонусная Часть 2)

Модуль `src/data/resample.py` собирает бары `5m`, `15m`, `1h`, `4h` и `1D` из минутных свечей.
Бар создается только из полного набора минут. Если в интервале есть разрыв, бар отбрасывается.

Запустите разметку, обучение и оценку для всех таймфреймов (нужна папка `data/`):

```bash
python -m src.train_multi_tf
```

Чтобы выбрать часть таймфреймов, передайте их списком: `--timeframes 5m 15m 1h`.

Скрипт создает файлы:

| Файл                               | Содержимое                                            |
| ---------------------------------- | ----------------------------------------------------- |
| `reports/multi-timeframe.md`       | метод, данные, метрики, Recall и Confusion Matrix     |
| `manifests/multi-timeframe.json`   | те же цифры в машиночитаемом виде                     |
| `artifacts/model_lgbm_<tf>.joblib` | сохранённая модель для каждого обученного таймфрейма  |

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
| 6. Контракт инференса | статусы `OK / DUPLICATE / WARMUP / STALE / INVALID / ERROR`, уверенность и срабатывание порога | `fixtures/sample_window_1m.json`, `artifacts/model_lgbm_1m.joblib` |
| 7. Проверка rd_value | корреляция `rd_value` с будущей доходностью, модели с `rd_value` и без него | `manifests/` |
| 8. Старшие таймфреймы | Macro F1 по таймфреймам, надежность оценки, подбор модели и порога для 5m и 15m | `manifests/` |
| 9. Развороты | разметка разворотов, сравнение моделей с бейзлайнами, простые правила на 5m, контракт | `manifests/`, `reports/reversal-experiments/` |

Демо-набор `demo/predictions_test.csv.gz` и финальные веса моделей `artifacts/*.joblib` включены в репозиторий. При необходимости демо-набор пересобирается командой:
```bash
python -m src.demo.export_demo --symbols 10
```
В демо-наборе хранится прогноз без порога и вероятности классов; дашборд применяет порог самостоятельно.
Если файл модели отсутствует на диске, сервис инференса не формирует фиктивный сигнал `NEUTRAL` — возвращается диагностический отказ `ERROR / MODEL_NOT_LOADED` с `signal: null`.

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

- `artifacts/*.joblib` — финальные веса обученных моделей (SHA256 зафиксированы в `manifests/`).
- `manifests/` — паспорта датасета (`dataset-manifest.json`), правил разметки (`label-definition.json`), схемы 29 признаков (`feature-schema.json`), базовой и улучшенной `1m` моделей (`model-manifest.json`, `improved-1m.json`), старших ТФ и разворотов.
- `reports/` — аудит данных (`data-audit.md`), оценка моделей (`evaluation.md`, `improved-1m.md`, `postfilter-evaluation.md`), карточка модели (`model-card.md`) и описание контракта инференса (`integration.md`).
- `src/transport/mock_receiver.py` и `tests/test_mock_receiver.py` — версионированный mock-получатель (`mock-signal-receiver-v1`) и сквозной интеграционный тест.
- `fixtures/sample_window_1m.json` — эталонный входной JSON-пакет `model-window-64x6-v1` (`[64][6]`) и негативные фикстуры (`warmup`, `stale`, `invalid_ohlcv`, `nan`).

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