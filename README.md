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
