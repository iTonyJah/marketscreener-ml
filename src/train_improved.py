# Улучшенная модель 1m: новые признаки, более крупная модель, порог уверенности (Task 9)
#
# Запуск (нужны data/ и метки из src.labels.build_labels):
#   python -m src.data.check_rd_value
#   python -m src.train_improved
#
# Наборы признаков и порог сравниваем на val. На test один раз оцениваем две модели:
# полную (full) и без rd_value (safe).

import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

from src.evaluate import evaluate_predictions
from src.features.extended_features import (
    FULL_FEATURES,
    PRICE_FEATURES,
    SAFE_FEATURES,
    WINDOW_FEATURES,
    compute_extended_for_df,
)
from src.features.feature_builder import FEATURE_NAMES, INPUT_COLUMNS
from src.train import CONFIG_PATH, RAW_DIR, load_labels, sha256_file

MANIFEST_PATH = Path("manifests/improved-1m.json")
REPORT_PATH = Path("reports/improved-1m.md")
BASE_MANIFEST = Path("manifests/model-manifest.json")
RD_CHECK_MANIFEST = Path("manifests/rd-value-check.json")
MODEL_PATHS = {
    "full": Path("artifacts/model_lgbm_1m_full.joblib"),
    "safe": Path("artifacts/model_lgbm_1m_safe.joblib"),
}

COMMON = dict(
    objective="multiclass",
    num_class=3,
    colsample_bytree=0.8,
    class_weight="balanced",
    subsample_for_bin=100_000,
    n_jobs=-1,
    verbose=-1,
)
THRESHOLDS = [0.0] + [round(float(x), 2) for x in np.arange(0.34, 0.90, 0.01)]
PARAMS = dict(n_estimators=800, learning_rate=0.05, num_leaves=127, min_child_samples=500)
FEATURE_SETS: Dict[str, List[str]] = {
    "base29": FEATURE_NAMES,
    "base29_window": FEATURE_NAMES + WINDOW_FEATURES,
    "full": FULL_FEATURES,
    "price_only": PRICE_FEATURES,
    "safe": SAFE_FEATURES,
}
SET_TITLES = {
    "base29": "29 базовых признаков",
    "base29_window": "базовые + признаки окна",
    "full": "базовые + признаки окна + время (full)",
    "price_only": "базовые без `rd_value`",
    "safe": "без `rd_value` + признаки окна + время (safe)",
}
WORKERS = 4


def build_day(args: Tuple[str, pd.DataFrame]) -> pd.DataFrame:
    day, labels = args
    parts = []
    for sym, grp in labels.groupby("symbol", sort=True):
        path = RAW_DIR / day / f"{sym}.csv"
        if not path.exists():
            continue
        raw = pd.read_csv(path, usecols=["timestamp", "symbol"] + INPUT_COLUMNS, dtype={"symbol": str})
        feats = compute_extended_for_df(raw).dropna(subset=FEATURE_NAMES)
        feats[FULL_FEATURES] = feats[FULL_FEATURES].astype(np.float32)
        parts.append(feats.merge(grp[["timestamp", "target"]], on="timestamp", how="inner"))
    out = pd.concat(parts, ignore_index=True)
    out["date"] = day
    return out


def build_splits(train_end: str, val_end: str, sample_frac: float, seed: int) -> Dict[str, pd.DataFrame]:
    labels = load_labels()[["timestamp", "date", "symbol", "target"]]
    is_train = labels["date"] <= train_end
    # Та же подвыборка train, что и в src/train.py
    needed = pd.concat([labels[is_train].sample(frac=sample_frac, random_state=seed), labels[~is_train]])
    jobs = [(day, grp) for day, grp in needed.groupby("date", sort=True)]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = pd.concat(pool.map(build_day, jobs), ignore_index=True)
    return {
        "train": rows[rows["date"] <= train_end],
        "val": rows[(rows["date"] > train_end) & (rows["date"] <= val_end)],
        "test": rows[rows["date"] > val_end],
    }


def apply_threshold(probs: np.ndarray, thr: float) -> np.ndarray:
    # Столбцы вероятностей: [-1, 0, 1]
    pred = np.argmax(probs, axis=1) - 1
    pred[probs.max(axis=1) < thr] = 0
    return pred.astype(np.int8)


def best_threshold(probs: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    scores = [
        f1_score(y, apply_threshold(probs, thr), labels=[-1, 0, 1], average="macro", zero_division=0)
        for thr in THRESHOLDS
    ]
    best = int(np.argmax(scores))
    return THRESHOLDS[best], round(float(scores[best]), 4)


def fit(cols: List[str], train: pd.DataFrame, val: pd.DataFrame, seed: int) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(**COMMON, **PARAMS, random_state=seed)
    model.fit(
        train[cols].to_numpy(), train["target"].to_numpy() + 1,
        eval_X=val[cols].to_numpy(), eval_y=val["target"].to_numpy() + 1,
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    return model


def direction_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    """Доля верных направлений среди баров, где и метка, и прогноз не NEUTRAL."""
    both = (y != 0) & (pred != 0)
    return round(float(np.mean(y[both] == pred[both])), 4) if both.any() else 0.0


def run() -> dict:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))["train"]
    seed = int(cfg.get("random_seed", 42))
    print("1/4 Расчет признаков...")
    splits = build_splits(cfg["train_end_date"], cfg["val_end_date"], float(cfg["sample_frac_train"]), seed)
    train, val, test = splits["train"], splits["val"], splits["test"]
    print({k: len(v) for k, v in splits.items()})

    print("2/4 Сравнение наборов признаков на val...")
    y_val = val["target"].to_numpy()
    trials, models = {}, {}
    for name, cols in FEATURE_SETS.items():
        model = fit(cols, train, val, seed)
        probs = model.predict_proba(val[cols].to_numpy())
        thr, f1 = best_threshold(probs, y_val)
        trials[name] = {
            "num_features": len(cols),
            "best_iteration": int(model.best_iteration_ or PARAMS["n_estimators"]),
            "threshold": thr,
            "val_macro_f1": f1,
            "val_direction_accuracy": direction_accuracy(y_val, apply_threshold(probs, thr)),
        }
        if name in MODEL_PATHS:
            models[name] = model
        print(f"   {name}: {trials[name]}", flush=True)

    print("3/4 Оценка full и safe на test...")
    y_test = test["target"].to_numpy()
    test_metrics, artifacts = {}, {}
    for name, model in models.items():
        cols, thr = FEATURE_SETS[name], trials[name]["threshold"]
        pred = apply_threshold(model.predict_proba(test[cols].to_numpy()), thr)
        res = evaluate_predictions(y_test, pred, test["date"].to_numpy(), test["symbol"].to_numpy(), name)
        res.pop("text_report", None)
        res["direction_accuracy"] = direction_accuracy(y_test, pred)
        test_metrics[name] = res
        MODEL_PATHS[name].parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": model,
            "feature_names": cols,
            "feature_set": "extended",
            "threshold": thr,
            "classes": [-1, 0, 1],
            "model_version": f"0.2.0-lgbm-1m-{name}",
        }, MODEL_PATHS[name])
        artifacts[name] = {"path": MODEL_PATHS[name].as_posix(), "sha256": sha256_file(MODEL_PATHS[name])}
        print(f"   {name}: Macro F1 = {res['macro_f1']}")

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection": "threshold and trees chosen on val; only full and safe are evaluated on test",
        "params": PARAMS,
        "split_sizes": {k: int(len(v)) for k, v in splits.items()},
        "feature_sets": FEATURE_SETS,
        "val_trials": trials,
        "test_metrics": test_metrics,
        "artifacts": artifacts,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("4/4 Отчет...")
    write_report(manifest)
    return manifest


def write_report(m: dict) -> None:
    base = json.loads(BASE_MANIFEST.read_text(encoding="utf-8"))["test_metrics"]
    rd = json.loads(RD_CHECK_MANIFEST.read_text(encoding="utf-8"))
    full, safe = m["test_metrics"]["full"], m["test_metrics"]["safe"]

    val_rows = "\n".join(
        f"| {SET_TITLES[k]} | {t['num_features']} | {t['best_iteration']} | {t['threshold']} | "
        f"{t['val_macro_f1']} | {t['val_direction_accuracy']} |"
        for k, t in m["val_trials"].items()
    )

    def line(title: str, r: dict) -> str:
        f1 = r["per_class_f1"]
        return (f"| {title} | **{r['macro_f1']}** | {f1['-1']} / {f1['0']} / {f1['1']} | "
                f"{r['dynamics']['switch_rate']} | {r.get('direction_accuracy', '-')} |")

    test_rows = "\n".join([
        line("Всегда NEUTRAL", base["majority_baseline"]),
        line("Правило по `rd_value`", base["rule_baseline"]),
        line("Исходная модель 1m", base["lightgbm"]),
        line("**full**: с `rd_value`", full),
        line("**safe**: без `rd_value`", safe),
    ])
    pos = rd["corr_drd_future_return_by_position_in_5m_bar"]
    cols = list(pos["0"])
    pos_rows = "\n".join(f"| {p} | " + " | ".join(str(r[c]) for c in cols) + " |" for p, r in pos.items())
    ladder_rows = "\n".join(
        f"| `{tf}` | {r['rows']} | {r['corr_same_bar']} | {r['corr_next_bar']} |"
        for tf, r in rd["corr_drd_at_bar_start"].items()
    )

    report = f"""# Улучшение модели 1m и проверка rd_value

Дата расчета (UTC): `{m['generated_at_utc']}`

## 1. Цель
Улучшить Macro F1 модели `1m` (исходное значение {base['lightgbm']['macro_f1']}) и проверить,
можно ли доверять полученному приросту.

## 2. Главный вывод
**Колонка `rd_value` в исторических данных содержит информацию о будущих ценах.**
Поэтому Macro F1 всех моделей с `rd_value` завышен. Это относится и к исходной модели,
и к модели `full` из этого отчета.
Честной оценкой качества мы считаем результат модели `safe`: Macro F1 = {safe['macro_f1']} на test.

## 3. Проверка rd_value
Скрипт `src/data/check_rd_value.py` использует только даты `{rd['dates']}`.
Он считает корреляцию Спирмена между изменением `rd_value` на минуте t и доходностью следующих минут.

Корреляция с доходностью минут t+1..t+6. Строки - позиция минуты внутри бара `5m`:

| Позиция | {' | '.join(cols)} |
| :---: |{' :---: |' * len(cols)}
{pos_rows}

Заметная связь есть только в первой минуте бара `5m` (позиция 0) и только до конца этого бара (t+4).
Каузальный индикатор такой картины не дает: он не знает, где закончится бар.

Та же проверка для старших баров. Берем первую минуту бара. Участок, который покрыт меньшим баром, исключаем:

| Бар | Строк | Корреляция с остатком этого бара | Корреляция со следующим участком |
| :---: | :---: | :---: | :---: |
{ladder_rows}

Вероятное объяснение: `rd_value` собран из нескольких таймфреймов. Исторические значения
старших баров взяты вместе с их закрытием и записаны на все минуты бара.
Формула индикатора нам не известна, поэтому это объяснение остается предположением.

## 4. Метод
1. Добавлены {len(WINDOW_FEATURES)} признаков окна (RSI, диапазоны, VWAP, объем) и 2 признака времени.
   Все они считаются по прошлым и текущему закрытому бару.
2. Модель LightGBM увеличена: {', '.join(f'{k}={v}' for k, v in m['params'].items())}.
3. Порог уверенности выбран по Macro F1 на val. Слабые прогнозы BUY/SELL заменяются на NEUTRAL.
4. Сплит и подвыборка train те же, что у исходной модели.
5. На test оценены только две модели: `full` и `safe`.

## 5. Сравнение наборов признаков на val

| Набор | Признаков | Деревьев | Порог | Macro F1 | Точность направления |
| :--- | :---: | :---: | :---: | :---: | :---: |
{val_rows}

Точность направления - доля верных знаков среди баров, где и метка, и прогноз не NEUTRAL.
Случайный выбор дает около 0.5. Значение выше 0.9 на горизонте 10 минут неправдоподобно
для реального рынка. Именно оно стало причиной проверки `rd_value`.

## 6. Результаты на test

| Модель | Macro F1 | F1 -1 / 0 / 1 | Доля переключений | Точность направления |
| :--- | :---: | :---: | :---: | :---: |
{test_rows}

## 7. Как использовать
- Сервис по-прежнему загружает исходную модель. Новые модели сохраняются отдельно:
  `{MODEL_PATHS['full'].as_posix()}` и `{MODEL_PATHS['safe'].as_posix()}`.
- Чтобы запустить новую модель, передайте путь: `DirectionInferenceService(Path("{MODEL_PATHS['safe'].as_posix()}"))`.
  Сервис сам посчитает нужные признаки и применит порог из файла модели.

## 8. Ограничения
- Если в реальном времени `rd_value` считается по незакрытым барам, качество `full` и исходной модели
  будет ниже, чем на истории. Величину падения по этим данным оценить нельзя.
- Значимая часть эффекта времени в `full` может быть связана с утечкой: минута часа
  показывает модели, где начинается старший бар.
- Порог выбран на трех днях val, данные покрывают один месяц.
- Метрики не учитывают комиссии и размер движения цены.

## 9. Следующие шаги
1. Спросить у заказчика, как считается `rd_value` на истории и в реальном времени.
2. Запросить значения `rd_value`, записанные в момент закрытия минутного бара.
3. После этого повторить обучение с `rd_value`.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Манифест: {MANIFEST_PATH}, отчет: {REPORT_PATH}")


if __name__ == "__main__":
    run()
