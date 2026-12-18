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
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from src.evaluate import evaluate_predictions
from src.features.extended_features import (
    BAR_MS,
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
CLASSES = [-1, 0, 1]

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


def build_splits(
    train_end: str,
    val_end: str,
    sample_frac: float,
    seed: int,
    embargo_bars: int = 0,
) -> Dict[str, pd.DataFrame]:
    labels = load_labels()[["timestamp", "date", "symbol", "target", "label_available_timestamp"]]
    train_labels = labels[labels["date"] <= train_end]
    val_labels = labels[(labels["date"] > train_end) & (labels["date"] <= val_end)]
    test_labels = labels[labels["date"] > val_end]

    embargo_ms = embargo_bars * BAR_MS
    val_boundary_ts = int((pd.Timestamp(train_end, tz="UTC") + pd.Timedelta(days=1)).timestamp() * 1000)
    test_boundary_ts = int((pd.Timestamp(val_end, tz="UTC") + pd.Timedelta(days=1)).timestamp() * 1000)
    val_start_ts = min(val_boundary_ts, int(val_labels["timestamp"].min())) if not val_labels.empty else val_boundary_ts
    test_start_ts = min(test_boundary_ts, int(test_labels["timestamp"].min())) if not test_labels.empty else test_boundary_ts

    train_before, val_before = len(train_labels), len(val_labels)
    train_labels = train_labels[train_labels["label_available_timestamp"] <= val_start_ts - embargo_ms]
    val_labels = val_labels[val_labels["label_available_timestamp"] <= test_start_ts - embargo_ms]
    print(
        f"   Purge + embargo ({embargo_bars} баров): отсечено "
        f"train={train_before - len(train_labels):,}, val={val_before - len(val_labels):,}"
    )

    # Та же подвыборка train, что и в src/train.py
    if sample_frac < 1.0:
        train_labels = train_labels.sample(frac=sample_frac, random_state=seed)
    needed = pd.concat([train_labels, val_labels, test_labels], ignore_index=True)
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
        f1_score(y, apply_threshold(probs, thr), labels=CLASSES, average="macro", zero_division=0)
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


def class_recall_and_cm(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[Dict[str, float], List[List[int]]]:
    recalls = recall_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    per_class_recall = {str(cls): round(float(val), 4) for cls, val in zip(CLASSES, recalls)}
    return per_class_recall, cm.astype(int).tolist()


def evaluate_utc_boundaries(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    hour_utc: np.ndarray,
    minute_of_hour: np.ndarray,
) -> Dict[str, dict]:
    """Сравнивает качество на границах 00:00, 04:00, 08:00 UTC, всех 4h границах и внутри дня."""
    h = np.asarray(hour_utc, dtype=int)
    m = np.asarray(minute_of_hour, dtype=int)
    is_4h = (m == 0) & (h % 4 == 0)
    slices = {
        "00:00 UTC": (h == 0) & (m == 0),
        "04:00 UTC": (h == 4) & (m == 0),
        "08:00 UTC": (h == 8) & (m == 0),
        "Границы 00/04/08 UTC (итого)": (m == 0) & np.isin(h, [0, 4, 8]),
        "Все 4h границы (00..20 UTC)": is_4h,
        "Внутри дня (вне 4h границ)": ~is_4h,
    }
    out: Dict[str, dict] = {}
    for label, mask in slices.items():
        n = int(mask.sum())
        if n == 0:
            out[label] = {
                "rows": 0,
                "macro_f1": None,
                "recall_-1": None,
                "recall_1": None,
                "direction_accuracy": None,
            }
            continue
        yt, yp = y_true[mask], y_pred[mask]
        rec = recall_score(yt, yp, labels=CLASSES, average=None, zero_division=0)
        out[label] = {
            "rows": n,
            "macro_f1": round(float(f1_score(yt, yp, labels=CLASSES, average="macro", zero_division=0)), 4),
            "recall_-1": round(float(rec[0]), 4),
            "recall_1": round(float(rec[2]), 4),
            "direction_accuracy": direction_accuracy(yt, yp),
        }
    return out


def run() -> dict:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))["train"]
    seed = int(cfg.get("random_seed", 42))
    embargo_bars = int(cfg.get("embargo_bars", 0))
    print("1/4 Расчет признаков...")
    splits = build_splits(
        cfg["train_end_date"],
        cfg["val_end_date"],
        float(cfg["sample_frac_train"]),
        seed,
        embargo_bars=embargo_bars,
    )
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
    test_hours = test["hour_utc"].to_numpy()
    test_minutes = test["minute_of_hour"].to_numpy()
    test_metrics, artifacts = {}, {}
    for name, model in models.items():
        cols, thr = FEATURE_SETS[name], trials[name]["threshold"]
        pred = apply_threshold(model.predict_proba(test[cols].to_numpy()), thr)
        res = evaluate_predictions(y_test, pred, test["date"].to_numpy(), test["symbol"].to_numpy(), name)
        res.pop("text_report", None)
        res["direction_accuracy"] = direction_accuracy(y_test, pred)
        per_class_recall, cm = class_recall_and_cm(y_test, pred)
        res["per_class_recall"] = per_class_recall
        res["confusion_matrix"] = cm
        res["utc_boundary_metrics"] = evaluate_utc_boundaries(y_test, pred, test_hours, test_minutes)
        test_metrics[name] = res
        MODEL_PATHS[name].parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "model": model,
            "feature_names": cols,
            "feature_set": "extended",
            "threshold": thr,
            "classes": CLASSES,
            "model_version": f"0.2.0-lgbm-1m-{name}",
        }, MODEL_PATHS[name])
        artifacts[name] = {"path": MODEL_PATHS[name].as_posix(), "sha256": sha256_file(MODEL_PATHS[name])}
        print(
            f"   {name}: Macro F1 = {res['macro_f1']}, "
            f"Recall(-1/1) = {per_class_recall['-1']} / {per_class_recall['1']}"
        )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection": "threshold and trees chosen on val; only full and safe are evaluated on test",
        "embargo_bars": embargo_bars,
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


def _format_cm_md(title: str, res: dict) -> str:
    cm = res["confusion_matrix"]
    rec = res["per_class_recall"]
    return (
        f"### {title}\n"
        f"- Recall по классам: `-1` (SELL_HOLD) = **{rec['-1']:.4f}**, "
        f"`0` (NEUTRAL) = **{rec['0']:.4f}**, `1` (BUY_HOLD) = **{rec['1']:.4f}**\n\n"
        "| Истина \\ Прогноз | `-1` (SELL) | `0` (NEUTRAL) | `1` (BUY) |\n"
        "| :--- | :---: | :---: | :---: |\n"
        f"| **`-1` (SELL)** | {cm[0][0]:,} | {cm[0][1]:,} | {cm[0][2]:,} |\n"
        f"| **`0` (NEUTRAL)** | {cm[1][0]:,} | {cm[1][1]:,} | {cm[1][2]:,} |\n"
        f"| **`1` (BUY)** | {cm[2][0]:,} | {cm[2][1]:,} | {cm[2][2]:,} |"
    )


def _fmt_opt(val) -> str:
    return "—" if val is None else f"{val:.4f}"


def _fmt_boundary_recall(row: dict) -> str:
    if row["rows"] == 0:
        return "—"
    return f"{row['recall_-1']:.4f} / {row['recall_1']:.4f}"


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
        rec = r.get("per_class_recall")
        rec_str = f"{rec['-1']:.4f} / {rec['1']:.4f}" if rec else "-"
        return (
            f"| {title} | **{r['macro_f1']}** | {f1['-1']} / {f1['0']} / {f1['1']} | "
            f"{rec_str} | {r['dynamics']['switch_rate']} | {r.get('direction_accuracy', '-')} |"
        )

    test_rows = "\n".join([
        line("Всегда NEUTRAL", base["majority_baseline"]),
        line("Правило по `rd_value`", base["rule_baseline"]),
        line("Исходная модель 1m", base["lightgbm"]),
        line("**full**: с `rd_value`", full),
        line("**safe**: без `rd_value`", safe),
    ])

    boundary_rows = "\n".join(
        f"| {slice_name} | {full['utc_boundary_metrics'][slice_name]['rows']:,} | "
        f"{_fmt_opt(full['utc_boundary_metrics'][slice_name]['macro_f1'])} | "
        f"{_fmt_boundary_recall(full['utc_boundary_metrics'][slice_name])} | "
        f"{_fmt_opt(full['utc_boundary_metrics'][slice_name]['direction_accuracy'])} | "
        f"{_fmt_opt(safe['utc_boundary_metrics'][slice_name]['macro_f1'])} | "
        f"{_fmt_boundary_recall(safe['utc_boundary_metrics'][slice_name])} | "
        f"{_fmt_opt(safe['utc_boundary_metrics'][slice_name]['direction_accuracy'])} |"
        for slice_name in full["utc_boundary_metrics"]
    )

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
можно ли доверять полученному приросту в онлайн-режиме.

## 2. Главный вывод (актуализировано по ответам заказчика от 16.12.2026)
**Колонка `rd_value` в исторических октябрьских CSV содержит информацию из незавершённых старших интервалов.**
В финальных ответах от 16.12.2026 заказчик подтвердил, что в исторических CSV старший бар мог
учитываться с начала интервала; **16 декабря расчёт `rd_value` в API перевели на завершённые интервалы,
однако исторические октябрьские CSV не пересчитывались**, а окончательность `rd_value` в `v1` по-прежнему
не гарантируется.

Поэтому метрики всех моделей с `rd_value` (исходной `1m` и `full`) на архиве завышены и **не могут
считаться доказательством онлайн-качества**. Честным ориентиром для онлайна служит модель `safe`
(без `rd_value`): **Macro F1 = {safe['macro_f1']}** на test (Recall `-1` = {safe['per_class_recall']['-1']:.4f},
Recall `1` = {safe['per_class_recall']['1']:.4f}).

## 3. Проверка rd_value
Скрипт `src/data/check_rd_value.py` использует только даты `{rd['dates']}`.
Он считает корреляцию Спирмена между изменением `rd_value` на минуте t и доходностью следующих минут.

Корреляция с доходностью минут t+1..t+6. Строки — позиция минуты внутри бара `5m`:

| Позиция | {' | '.join(cols)} |
| :---: |{' :---: |' * len(cols)}
{pos_rows}

Заметная связь есть только в первой минуте бара `5m` (позиция 0) и только до конца этого бара (t+4).
Каузальный индикатор такой картины не дает: он не знает, где закончится бар.

Та же проверка для старших баров. Берем первую минуту бара. Участок, который покрыт меньшим баром, исключаем:

| Бар | Строк | Корреляция с остатком этого бара | Корреляция со следующим участком |
| :---: | :---: | :---: | :---: |
{ladder_rows}

**Подтверждённый механизм (ответы заказчика от 16.12.2026):** `rd_value` объединяет отклонения цен от
средних на нескольких таймфреймах. В исторических CSV старший бар мог учитываться с начала интервала,
а в полночь (`00:00 UTC`), `04:00` и `08:00 UTC` совпадают границы нескольких старших интервалов (4h/12h/24h),
вызывая скачки `|ΔRD|` даже при неизменной минутной цене.

## 4. Метод
1. Добавлены {len(WINDOW_FEATURES)} признаков окна (RSI, диапазоны, VWAP, объем) и 2 признака времени.
   Все они считаются по прошлым и текущему закрытому бару.
2. Модель LightGBM увеличена: {', '.join(f'{k}={v}' for k, v in m['params'].items())}.
3. Порог уверенности выбран по Macro F1 на val. Слабые прогнозы BUY/SELL заменяются на NEUTRAL.
4. Хронологический сплит совпадает с `src/train.py`, на границах `train/val` и `val/test` применён purge + embargo (`embargo_bars = {m.get('embargo_bars', 0)}`).
5. На test оценены только две сопоставимые модели на одном разбиении: `full` (с `rd_value`) и `safe` (без `rd_value`).

## 5. Сравнение наборов признаков на val

| Набор | Признаков | Деревьев | Порог | Macro F1 | Точность направления |
| :--- | :---: | :---: | :---: | :---: | :---: |
{val_rows}

Точность направления — доля верных знаков среди баров, где и метка, и прогноз не NEUTRAL.
Случайный выбор дает около 0.5. Значение выше 0.9 на горизонте 10 минут для `full` объясняется
подглядыванием `rd_value` в историческом архиве; у честной модели `safe` точность направления — {m['val_trials']['safe']['val_direction_accuracy']}.

## 6. Результаты на test

| Модель | Macro F1 | F1 -1 / 0 / 1 | Recall -1 / 1 | Доля переключений | Точность направления |
| :--- | :---: | :---: | :---: | :---: | :---: |
{test_rows}

## 6.1. Confusion Matrix и Recall по классам (test)

{_format_cm_md("Модель `full` (с `rd_value`, offline-ориентир с риском пересчёта)", full)}

{_format_cm_md("Модель `safe` (без `rd_value`, честный онлайн-ориентир)", safe)}

## 6.2. Качество на границах 00:00 / 04:00 / 08:00 UTC vs внутри дня (test)

| Срез UTC | Строк | `full` Macro F1 | `full` Recall `-1` / `1` | `full` DirAcc | `safe` Macro F1 | `safe` Recall `-1` / `1` | `safe` DirAcc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{boundary_rows}

> **Примечание по `00:00 UTC`:** суточные CSV не склеиваются через границу суток, а для расчёта признаков требуется 64 последовательные минуты (`00:00–01:02 UTC` уходят на прогрев), поэтому в несклеенной суточной выборке `test` ровно `0` строк на `00:00 UTC`. Сравнение скачков на границах `04:00` и `08:00 UTC` (и всех `4h`-границах) против внутридневных баров показывает вклад граничных эффектов `rd_value` в `full` и их отсутствие в `safe`.

## 7. Как использовать
- Новые модели сохраняются отдельно:
  `{MODEL_PATHS['full'].as_posix()}` и `{MODEL_PATHS['safe'].as_posix()}`.
- Чтобы запустить честную онлайн-модель без `rd_value`, передайте путь:
  `DirectionInferenceService(Path("{MODEL_PATHS['safe'].as_posix()}"))`.
  Сервис сам посчитает нужные признаки и применит порог из файла модели.

## 8. Ограничения и статус после ответов заказчика (16.12.2026)
- После обновления API 16 декабря расчёт `rd_value` использует завершённые интервалы, но архив октября не пересчитывался, а в `v1` окончательность `rd_value` всё ещё не гарантируется. Поэтому `full` и базовая `1m` модель не могут переноситься в онлайн без повторного обучения на чистых снимках `v2`.
- Значимая часть эффекта признаков времени в `full` связана с тем, что минута часа указывает на границы старших баров в архиве.
- Порог выбран на трёх днях `val`, данные покрывают один месяц (октябрь 2026).
- Метрики не учитывают комиссии, проскальзывание и размер движения цены.
- **План на переход к API v2:** до появления `v2` (сохраняющего `rd_value`, доступный строго в момент прогноза) сохранять сырой ответ API вместе с `received_at_utc`, а в качестве рабочей модели без риска пересчёта использовать `safe`.
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Манифест: {MANIFEST_PATH}, отчет: {REPORT_PATH}")


if __name__ == "__main__":
    run()