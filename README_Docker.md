# MarketScreener ML (Case 2 — 2engine) в Docker на Linux

Сервис определяет направление рынка по 64 закрытым минутным свечам. В репозитории есть обученные модели, тестовые окна и набор прогнозов для Streamlit. **Для запуска API, дашборда, тестов и демонстрации доставки достаточно Docker и файлов репозитория.** Исторические CSV нужны для обучения и повторной генерации демо-данных.

Команды рассчитаны на Bash в Linux с установленным Docker Engine. Выполняйте их из корня проекта, где находятся `requirements.txt`, `src/` и `artifacts/`. Устанавливать Python на хосте не нужно.

## 1. Подготовка окружения

Если проект уже скачан, перейдите в его корневую папку. Для новой копии выполните:

```bash
git clone https://github.com/iTonyJah/marketscreener-ml.git
cd marketscreener-ml
```

Проверить доступ к Docker и наличие файлов для демонстрации:

```bash
docker version
ls -lh requirements.txt artifacts/model_lgbm_1m.joblib \
  demo/predictions_test.csv.gz fixtures/sample_window_1m.json
```

### Сборка образа

Если образ `marketscreener-ml:1.0.0` уже собран с актуальными зависимостями, возможен переход к быстрому запуску. При изменении `requirements.txt` пересоберите образ. В текущей версии проекта нужны, в частности, LightGBM 4.7.0 или новее и Streamlit 1.50.0 или новее.

Команда ниже передаёт Dockerfile через стандартный ввод. В образ попадают Python 3.12, библиотека OpenMP и зависимости проекта. Контекст сборки содержит только файл зависимостей.

```bash
(
  set -e
  context=$(mktemp -d)
  trap 'rm -rf "$context"' EXIT
  cp requirements.txt "$context/"
  docker build -t marketscreener-ml:1.0.0 -f - "$context" <<'DOCKERFILE'
FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt \
    && python -m pip check
RUN groupadd --gid 1000 app && useradd --uid 1000 --gid 1000 --create-home app
USER 1000:1000
CMD ["python", "-m", "streamlit", "run", "app/dashboard.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
DOCKERFILE
)
```

### Быстрый запуск

Запуск команды из корня проекта. Параметр `-v "$PWD:/app"` подключает текущую папку. Контейнер работает с UID и GID пользователя Linux, поэтому файлы результатов принадлежат ему.

```bash
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m pip check
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m src.infer
```

Успешный ответ содержит `status: OK`, версию модели, класс направления и вероятности. Если необходим только дашборд или API, переход к [разделу 7](#7-dashboard-api).

Контейнер видит локальную папку целиком, включая веса в `artifacts/`, даже если эта папка исключена из сборки через `.dockerignore`. Изменения файлов сохраняются на хосте. Образ, собранный по инструкции выше, требует подключения проекта при каждом запуске. Используйте доверенные веса и запуск команды от обычного пользователя.

## 2. Подготовка данных для обучения

Распаковать предоставленный архив в `data/`. В Git исторические данные не входят.

```text
data/
├── manifests/
│   ├── 2026-10-download-manifest.json
│   ├── 2026-10-sha256sums.txt
│   └── 2026-10-verification.json
├── raw/marketscreener/YYYY-MM-DD/SYMBOL.csv
└── README.md
```

Проверить контрольные суммы из каталога данных внутри контейнера:

```bash
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 sh -c 'cd /app/data && sha256sum -c manifests/2026-10-sha256sums.txt'
```

При несовпадении сумм проверить распаковку и исходный архив до запуска обучения.

## 3. Тесты, инференс и тестовый получатель

```bash
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m pytest -v
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m src.infer --input fixtures/sample_window_1m.json
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m src.transport.mock_receiver --input fixtures/sample_window_1m.json
```

Демо имеет три сценария и поля `stats` и `deliveries[].ack` для сравнения:

```bash
for scenario in sample stale warmup; do
  echo "=== $scenario ==="
  docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
    marketscreener-ml:1.0.0 python -m src.transport.mock_receiver \
    --input "fixtures/${scenario}_window_1m.json"
done
```

| Входное окно | Статус | Подтверждение получателя | Принято сигналов |
|---|---|---|---:|
| Валидное окно при загруженной модели | `OK` | `ACCEPTED` | 1 |
| Возраст 20 минут при лимите 15 минут | `STALE` | `NO_SIGNAL_SKIPPED` | 0 |
| Источник передал состояние прогрева | `WARMUP` | `NO_SIGNAL_SKIPPED` | 0 |

Каждый запуск CLI создаёт новый экземпляр получателя со своей статистикой. Для проверки повтора в одном процессе следует использовать API из раздела 7. Тестовый получатель проверяет формат `mock-signal-receiver-v1` и не подключается к промышленной системе.

## 4. Полный цикл воспроизведения пайплайна (Часть 1 — 1m)

**Обучение может перезаписать веса, отчёты, манифесты и тестовые окна на хосте.** Для сохранения исходных результатов следует использовать отдельную копию проекта и запуск команды из её корневой папки. После проверки данных выполняются шаги по порядку. Каждый контейнер читает результаты предыдущего шага из общей папки проекта.

1. **Аудит исходного датасета и генерация `manifests/dataset-manifest.json`:**
   ```bash
   docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
     marketscreener-ml:1.0.0 python -m src.data.audit_dataset
   ```
2. **Генерация таргетов `direction-state` (`-1`, `0`, `1`) без `signal_barrier`:**
   ```bash
   docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
     marketscreener-ml:1.0.0 python -m src.labels.build_labels
   ```
3. **Обучение модели `LightGBM` на CPU (с `purge + embargo` на границах сплитов), сравнение с бейзлайнами и расчёт метрик:**
   ```bash
   docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
     marketscreener-ml:1.0.0 python -m src.train
   ```
4. **Оценка каузального порога уверенности (`val -> test`):**
   ```bash
   docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
     marketscreener-ml:1.0.0 python -m src.postprocess.apply_filters
   ```
5. **Нарезка эталонного окна, запуск инференса и сквозной доставки в mock-получатель:**
   ```bash
   docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
     marketscreener-ml:1.0.0 python -m src.data.make_fixtures
   docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
     marketscreener-ml:1.0.0 python -m src.infer
   docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
     marketscreener-ml:1.0.0 python -m src.transport.mock_receiver --input fixtures/sample_window_1m.json
   ```
6. **Запуск всех автотестов:**
   ```bash
   docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
     marketscreener-ml:1.0.0 python -m pytest -v
   ```

## 5. Улучшенная модель 1m и проверка `rd_value`

**Внимание (актуализировано по ответам заказчика от 16.12.2026):** историческая колонка `rd_value` в октябрьских CSV содержит информацию из незавершённых старших интервалов. 16 декабря расчёт `rd_value` в API перевели на завершённые интервалы, но **исторические октябрьские CSV не пересчитывались**, а окончательность `rd_value` в `v1` не гарантируется. Поэтому метрики всех моделей с `rd_value` на архиве завышены и не доказывают онлайн-качество; честным онлайн-ориентиром служит модель `safe` (без `rd_value`). Доказательства, Confusion Matrix, Recall по активным классам и анализ границ `00:00 / 04:00 / 08:00 UTC` приведены в `reports/improved-1m.md`.

Запуск проверки и парного обучения (нужны папка `data/` и метки из раздела 4):

```bash
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m src.data.check_rd_value
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m src.train_improved
```

| Модель | Macro F1 на test | Комментарий                                                      |
| ------ | ---------------- | ---------------------------------------------------------------- |
| `full` | 0.5711           | использует `rd_value`, offline-оценка завышена                   |
| `safe` | 0.3735           | без `rd_value`, честный онлайн-ориентир (`Recall -1/1`: 0.219/0.181) |

По умолчанию CLI и API читают `artifacts/model_lgbm_1m.joblib`. Для явного выбора модели `safe` в сквозной проверке используйте:

```bash
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m src.transport.mock_receiver \
  --model artifacts/model_lgbm_1m_safe.joblib \
  --input fixtures/sample_window_1m.json
```

## 6. Старшие таймфреймы (бонусная Часть 2)

Модуль `src/data/resample.py` собирает бары `5m`, `15m`, `1h`, `4h` и `1D` из минутных свечей.
Бар создается только из полного набора минут. Если в интервале есть разрыв, бар отбрасывается.

Запуск разметки, обучения и оценки для всех таймфреймов (нужна папка `data/`):

```bash
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m src.train_multi_tf
```

Чтобы выбрать часть таймфреймов, передайте их списком: `--timeframes 5m 15m 1h`.

Скрипт создает файлы:

| Файл                               | Содержимое                                            |
| ---------------------------------- | ----------------------------------------------------- |
| `reports/multi-timeframe.md`       | метод, данные, метрики, Recall и Confusion Matrix     |
| `manifests/multi-timeframe.json`   | те же цифры в машиночитаемом виде                     |
| `artifacts/model_lgbm_<tf>.joblib` | сохранённая модель для каждого обученного таймфрейма  |

Тесты ресемплинга и сплита находятся в `tests/test_resample.py` и `tests/test_multi_tf.py`.

<a id="7-dashboard-api"></a>

## 7. Дашборд и HTTP API

Дашборд показывает данные, схему валидации, метрики, влияние порога уверенности, предсказания на тестовых днях, проверки контракта и результаты бонусных частей.
Запустите его из корня репозитория:
```bash
docker run -d --name marketscreener-dashboard --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  -p 127.0.0.1:8501:8501 marketscreener-ml:1.0.0 \
  python -m streamlit run app/dashboard.py \
  --server.address=0.0.0.0 --server.port=8501 --server.headless=true
```

Открыть [дашборд](http://localhost:8501). Для демонстрации подойдут разделы 5, 6 и 7.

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
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m src.demo.export_demo --symbols 10
```
В демо-наборе хранится прогноз без порога и вероятности классов; дашборд применяет порог самостоятельно.
Если файл модели отсутствует на диске, сервис инференса не формирует фиктивный сигнал `NEUTRAL` — возвращается диагностический отказ `ERROR / MODEL_NOT_LOADED` с `signal: null`.

HTTP API для интеграции (подробно в `reports/integration.md`):
```bash
docker run -d --name marketscreener-api --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  -p 127.0.0.1:8000:8000 marketscreener-ml:1.0.0 \
  python -m uvicorn src.service.app:app --host 0.0.0.0 --port 8000
```

Дождитесь загрузки модели. [Swagger UI](http://localhost:8000/docs) доступен локально. Для проверки через терминал нужен curl на хосте.

```bash
curl -fsS http://127.0.0.1:8000/health
```

Проверьте, что `model_loaded` равно `true`. Отправьте одно и то же окно дважды в свежий экземпляр API:

```bash
for attempt in 1 2; do
  curl -fsS -H 'Content-Type: application/json' \
    --data-binary @fixtures/sample_window_1m.json \
    http://127.0.0.1:8000/predict
  echo
done
```

Ожидаемые статусы в `results[0].status` — `OK`, затем `DUPLICATE`. История повторов хранится в памяти процесса. Запрос к `/predict` сам по себе не запускает mock-получатель. Сквозная проверка доставки приведена в разделе 3.

### Логи и остановка

```bash
docker logs --tail 50 marketscreener-dashboard
docker logs --tail 50 marketscreener-api
```

Чтобы остановить и удалить только созданные контейнеры, выполнить команды для запущенных сервисов. Файлы проекта сохранятся.

```bash
docker stop marketscreener-dashboard && docker rm marketscreener-dashboard
docker stop marketscreener-api && docker rm marketscreener-api
```

## 8. Структура артефактов и отчётов

Подбор гиперпараметров и порога уверенности для `5m` и `15m` (выбор по val, test один раз):

```bash
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m src.tune_multi_tf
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
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m experiments.reversal.run all
```

Отдельные этапы: `baseline`, `structure`, `divergence`, `exhaustion`, `mean_reversion`, `cusum`, `meta`, `candlesticks`.

## 10. Детектор разворотов на 1m (Бонусная Часть 3)

```bash
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m src.labels.build_reversal_labels
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m src.train_reversal
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m src.train_reversal --exclude-rd  # сопоставимый прогон без rd_*
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m src.infer_reversal
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m src.train_catboost_reversal  # историческое бинарное сравнение с CatBoost
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/app" -w /app \
  marketscreener-ml:1.0.0 python -m src.train_reversal_comparison  # XGBoost, ExtraTrees, SGD и candidate-CatBoost
```

Генератор создаёт метки смены устойчивых состояний `BUY_HOLD <-> SELL_HOLD` через deadband без `signal_barrier`. Отчёт с event-based Precision/Recall/F1, задержкой обнаружения и сравнением с базовыми детекторами сохраняется в `reports/reversal.md`.

## 11. Диагностика

| Проблема | Что проверить |
|---|---|
| `MODEL_NOT_LOADED` | В корне проекта выполните `ls -lh artifacts/model_lgbm_1m.joblib`. После восстановления весов перезапустите API. |
| Нет файла в `artifacts/labels/` | Сначала выполните шаг 2 из раздела 4. |
| `Permission denied` | Сравните вывод `id` и `ls -ld artifacts reports manifests fixtures demo`. Проверьте права на запись. |
| Имя контейнера занято | Проверьте `docker ps -a`. Для повторного запуска существующего контейнера используйте `docker start marketscreener-api` или `docker start marketscreener-dashboard`. После пересборки образа пересоздайте контейнеры по разделу 7. |
| Порт занят | Измените порт хоста, например на `-p 127.0.0.1:8502:8501`, и откройте http://localhost:8502. |
| Установка XGBoost не проходит на Python 3.11 | Пересоберите образ на Python 3.12 по разделу 1. |

Для наблюдения за нагрузкой во время обучения откройте второй терминал и запустите `docker stats`. Версии зависимостей в `requirements.txt` заданы нижними границами. Для сопоставления запусков сохраните фактический список пакетов на хосте.

```bash
docker run --rm marketscreener-ml:1.0.0 python -m pip freeze > docker-packages.txt
```

