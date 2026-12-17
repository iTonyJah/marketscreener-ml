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

## 5. Структура артефактов и отчётов

- `manifests/` — паспорта датасета (`dataset-manifest.json`), правил разметки (`label-definition.json`), схемы 29 признаков (`feature-schema.json`) и обученной модели (`model-manifest.json`, **Macro F1 = 0.4487** на отложенной тестовой выборке).
- `reports/` — отчёт по аудиту данных (`data-audit.md`), оценка моделей (`evaluation.md`), карточка модели (`model-card.md`) и описание контракта инференса (`integration.md`).
- `fixtures/sample_window_1m.json` — эталонный входной JSON-пакет `[64][6]` для проверки сервиса.

## 6. Эксперименты определения разворота

Протокол и результаты исследования на 5m сохранены в `reports/reversal-experiments/`, сводный вывод — в `reports/reversal-experiments/summary.md`. Отрицательные и смешанные результаты также включены в отчёты.

Запуск всех экспериментов:

```bash
python -m experiments.reversal.run all
```

Отдельные этапы: `baseline`, `structure`, `divergence`, `exhaustion`, `mean_reversion`, `cusum`, `meta`, `candlesticks`.

## 7. Детектор разворотов на 1m (Бонусная Часть 3)

```bash
python -m src.labels.build_reversal_labels
python -m src.train_reversal
python -m src.train_reversal --exclude-rd  # сопоставимый прогон без rd_*
python -m src.infer_reversal
python -m src.train_catboost_reversal  # историческое бинарное сравнение с CatBoost
python -m src.train_reversal_comparison  # XGBoost, ExtraTrees, SGD и candidate-CatBoost
```

Генератор создаёт метки смены устойчивых состояний `BUY_HOLD <-> SELL_HOLD` через deadband без `signal_barrier`. Отчёт с event-based Precision/Recall/F1, задержкой обнаружения и сравнением с базовыми детекторами сохраняется в `reports/reversal.md`.
