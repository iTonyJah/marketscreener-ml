# Перенос direction-state на старшие таймфреймы: разметка, обучение и оценка (Task 10)
#
# Запуск (нужна папка data/):
#   python -m src.train_multi_tf
#   python -m src.train_multi_tf --timeframes 5m 15m 1h
#
# Отличие от 1m: файлы одного инструмента за разные дни склеиваются в один ряд.
# Иначе на 1h, 4h и 1D окно из 64 баров не помещается в сутки.
# Склейка безопасна, потому что признаки и метки проверяют непрерывность по timestamp:
# пропущенный день или разрыв внутри дня делает окно невалидным.

import argparse
import json
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import confusion_matrix, recall_score

from src.data.resample import BAR_MS, INPUT_COLUMNS, TIMEFRAMES, resample_bars
from src.evaluate import evaluate_predictions, predict_majority_baseline, predict_rule_baseline
from src.features.feature_builder import FEATURE_NAMES, compute_features_for_df
from src.labels.build_labels import compute_labels_for_series

RAW_DIR = Path("data/raw/marketscreener")
CONFIG_PATH = Path("configs/config.yaml")
ARTIFACTS_DIR = Path("artifacts")
MANIFEST_PATH = Path("manifests/multi-timeframe.json")
REPORT_PATH = Path("reports/multi-timeframe.md")
MODEL_1M_MANIFEST = Path("manifests/model-manifest.json")

# Если в любой из выборок меньше строк, модель для таймфрейма не обучаем
MIN_ROWS_PER_SPLIT = 500
# При меньшем размере test оценку помечаем как ненадежную
RELIABLE_TEST_ROWS = 10_000
# Разрыв считаем общим сбоем платформы, если он есть у стольких инструментов одновременно
OUTAGE_MIN_SYMBOLS = 100
CLASSES = [-1, 0, 1]


def class_recall_and_cm(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[Dict[str, float], List[List[int]]]:
    recalls = recall_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    return {str(c): round(float(v), 4) for c, v in zip(CLASSES, recalls)}, cm.astype(int).tolist()


def format_cm_md(title: str, res: dict) -> str:
    cm = res["confusion_matrix"]
    rec = res["per_class_recall"]
    return (
        f"#### {title}\n"
        f"- Recall по классам: `-1` (SELL_HOLD) = **{rec['-1']:.4f}**, "
        f"`0` (NEUTRAL) = **{rec['0']:.4f}**, `1` (BUY_HOLD) = **{rec['1']:.4f}**\n\n"
        "| Истина \\ Прогноз | `-1` (SELL) | `0` (NEUTRAL) | `1` (BUY) |\n"
        "| :--- | :---: | :---: | :---: |\n"
        f"| **`-1` (SELL)** | {fmt_int(cm[0][0])} | {fmt_int(cm[0][1])} | {fmt_int(cm[0][2])} |\n"
        f"| **`0` (NEUTRAL)** | {fmt_int(cm[1][0])} | {fmt_int(cm[1][1])} | {fmt_int(cm[1][2])} |\n"
        f"| **`1` (BUY)** | {fmt_int(cm[2][0])} | {fmt_int(cm[2][1])} | {fmt_int(cm[2][2])} |"
    )


def day_start_ms(day: str) -> int:
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp() * 1000)


def next_day(day: str) -> str:
    return (date.fromisoformat(day) + timedelta(days=1)).isoformat()


def files_by_symbol(raw_dir: Path) -> Dict[str, List[Path]]:
    result = defaultdict(list)
    for csv_path in sorted(raw_dir.rglob("*.csv")):
        result[csv_path.stem].append(csv_path)
    return dict(result)


def load_symbol_minutes(paths: List[Path]) -> pd.DataFrame:
    # signal_barrier не читаем совсем
    parts = [
        pd.read_csv(p, usecols=["timestamp", "symbol"] + INPUT_COLUMNS, dtype={"symbol": str})
        for p in paths
    ]
    return pd.concat(parts, ignore_index=True).sort_values("timestamp").reset_index(drop=True)


def build_tf_rows(minute_df: pd.DataFrame, minutes: int, label_params: dict) -> pd.DataFrame:
    """Строки одного инструмента на таймфрейме: признаки, метка и время последнего бара метки."""
    tf_ms = minutes * BAR_MS
    bars = resample_bars(minute_df, minutes)
    if bars.empty:
        return pd.DataFrame()
    feats = compute_features_for_df(bars, bar_ms=tf_ms)
    labels = compute_labels_for_series(bars, bar_ms=tf_ms, **label_params)
    # Обе функции сортируют по timestamp и сбрасывают индекс, поэтому строки совпадают по позиции
    rows = pd.concat([feats, labels[["date", "target"]]], axis=1).dropna(subset=FEATURE_NAMES + ["target"])
    rows["target"] = rows["target"].astype(np.int8)
    # Метка использует close бара t + H. Этот бар закрывается в timestamp + (H + 1) * tf_ms.
    rows["label_end_ms"] = rows["timestamp"] + (label_params["horizon_bars"] + 1) * tf_ms
    rows[FEATURE_NAMES] = rows[FEATURE_NAMES].astype(np.float32)
    return rows[["timestamp", "date", "symbol", "label_end_ms", "target"] + FEATURE_NAMES]


def split_rows(rows: pd.DataFrame, train_end: str, val_end: str) -> Dict[str, pd.DataFrame]:
    """
    Сплит по датам с очисткой (purge) на границах: строка остается в своей выборке,
    только если последний бар ее метки закрыт до начала следующей выборки.
    """
    val_start = day_start_ms(next_day(train_end))
    test_start = day_start_ms(next_day(val_end))
    is_train = (rows["date"] <= train_end) & (rows["label_end_ms"] <= val_start)
    is_val = (rows["date"] > train_end) & (rows["date"] <= val_end) & (rows["label_end_ms"] <= test_start)
    is_test = rows["date"] > val_end
    return {"train": rows[is_train], "val": rows[is_val], "test": rows[is_test]}


def train_and_evaluate(tf: str, splits: Dict[str, pd.DataFrame], seed: int) -> dict:
    train, val, test = splits["train"], splits["val"], splits["test"]
    X_train = train[FEATURE_NAMES].to_numpy()
    X_val = val[FEATURE_NAMES].to_numpy()
    X_test = test[FEATURE_NAMES].to_numpy()

    # Те же гиперпараметры, что у модели 1m, чтобы сравнение таймфреймов было честным
    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=100_000,
        colsample_bytree=0.8,
        subsample=0.8,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_train,
        train["target"].to_numpy() + 1,
        eval_X=X_val,
        eval_y=val["target"].to_numpy() + 1,
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )

    y_test = test["target"].to_numpy()
    dates = test["date"].to_numpy()
    syms = test["symbol"].to_numpy()
    rd_last = X_test[:, FEATURE_NAMES.index("rd_last")]
    rd_z30 = X_test[:, FEATURE_NAMES.index("rd_zscore_30")]
    pred_lgbm = (model.predict(X_test) - 1).astype(np.int8)

    lgbm_metrics = evaluate_predictions(y_test, pred_lgbm, dates, syms, f"LightGBM ({tf})")
    per_class_recall, cm = class_recall_and_cm(y_test, pred_lgbm)
    lgbm_metrics["per_class_recall"] = per_class_recall
    lgbm_metrics["confusion_matrix"] = cm

    metrics = {
        "majority_baseline": evaluate_predictions(
            y_test, predict_majority_baseline(len(y_test)), dates, syms, "Majority (NEUTRAL)"),
        "rule_baseline": evaluate_predictions(
            y_test, predict_rule_baseline(rd_last, rd_z30), dates, syms, "Rule-based (rd_value)"),
        "lightgbm": lgbm_metrics,
    }

    model_path = ARTIFACTS_DIR / f"model_lgbm_{tf}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "feature_names": FEATURE_NAMES,
        "classes": CLASSES,
        "timeframe": tf,
        "bar_ms": TIMEFRAMES[tf] * BAR_MS,
        "model_version": f"0.1.0-lgbm-{tf}",
    }, model_path)

    importances = sorted(
        zip(FEATURE_NAMES, [int(x) for x in model.feature_importances_]), key=lambda kv: -kv[1]
    )
    return {
        "model_path": model_path.as_posix(),
        "best_iteration": int(model.best_iteration_ or model.n_estimators),
        "test_metrics": metrics,
        "top_5_features": dict(importances[:5]),
    }


def run(timeframes: List[str], raw_dir: Path = RAW_DIR) -> dict:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    label_params = cfg["labels"]
    train_end = cfg["train"]["train_end_date"]
    val_end = cfg["train"]["val_end_date"]
    seed = int(cfg["train"].get("random_seed", 42))

    symbol_files = files_by_symbol(raw_dir)
    if not symbol_files:
        raise FileNotFoundError(f"CSV-файлы не найдены в {raw_dir}")

    rows_by_tf = {tf: [] for tf in timeframes}
    gap_counter = Counter()
    gap_max_len = {}
    stats = {tf: {"intervals_with_data": 0, "complete_bars": 0} for tf in timeframes}

    print(f"1/3 Агрегация, признаки и метки для {len(symbol_files)} инструментов...")
    for i, (symbol, paths) in enumerate(sorted(symbol_files.items()), 1):
        minute_df = load_symbol_minutes(paths)
        # Короткие разрывы внутри суток (до часа): запоминаем начало и длину
        diff = minute_df["timestamp"].diff()
        short_gap = (diff > BAR_MS) & (diff < 60 * BAR_MS)
        for end_ts, d in zip(minute_df.loc[short_gap, "timestamp"], diff[short_gap]):
            start = int(end_ts - d + BAR_MS)
            gap_counter[start] += 1
            gap_max_len[start] = max(gap_max_len.get(start, 0), int(d // BAR_MS) - 1)
        for tf in timeframes:
            minutes = TIMEFRAMES[tf]
            stats[tf]["intervals_with_data"] += int((minute_df["timestamp"] // (minutes * BAR_MS)).nunique())
            stats[tf]["complete_bars"] += len(resample_bars(minute_df, minutes))
            rows = build_tf_rows(minute_df, minutes, label_params)
            if not rows.empty:
                rows_by_tf[tf].append(rows)
        if i % 50 == 0:
            print(f"   обработано инструментов: {i}")

    print("2/3 Обучение и оценка по таймфреймам...")
    results = {}
    for tf in timeframes:
        rows = pd.concat(rows_by_tf[tf], ignore_index=True) if rows_by_tf[tf] else pd.DataFrame(
            columns=["date", "target", "label_end_ms"])
        splits = split_rows(rows, train_end, val_end)
        sizes = {k: int(len(v)) for k, v in splits.items()}
        st = stats[tf]
        entry = {
            "bar_minutes": TIMEFRAMES[tf],
            "intervals_with_data": st["intervals_with_data"],
            "complete_bars": st["complete_bars"],
            "complete_share_pct": round(100 * st["complete_bars"] / max(1, st["intervals_with_data"]), 2),
            "labeled_rows": int(len(rows)),
            "split_sizes": sizes,
            "class_distribution_pct": {
                str(c): round(float((rows["target"] == c).mean() * 100), 2) if len(rows) else 0.0
                for c in CLASSES
            },
        }
        train_classes = set(splits["train"]["target"].unique()) if sizes["train"] else set()
        if min(sizes.values()) < MIN_ROWS_PER_SPLIT or train_classes != set(CLASSES):
            entry["status"] = "insufficient_data"
            print(f"   {tf}: мало данных для обучения {sizes}")
        else:
            entry["status"] = "trained"
            entry["reliable"] = sizes["test"] >= RELIABLE_TEST_ROWS
            entry["test_dates_covered"] = sorted(splits["test"]["date"].unique().tolist())
            entry.update(train_and_evaluate(tf, splits, seed))
            m = entry["test_metrics"]
            print(
                f"   {tf}: train={sizes['train']:,} val={sizes['val']:,} test={sizes['test']:,} "
                f"Macro F1: majority={m['majority_baseline']['macro_f1']} "
                f"rule={m['rule_baseline']['macro_f1']} lgbm={m['lightgbm']['macro_f1']}"
            )
        results[tf] = entry

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "label_parameters": label_params,
        "split": {
            "train_dates": f"<= {train_end}",
            "val_dates": f"> {train_end} and <= {val_end}",
            "test_dates": f"> {val_end}",
            "purge": "row kept only if its label ends before the next split starts",
        },
        "min_rows_per_split": MIN_ROWS_PER_SPLIT,
        "reliable_test_rows": RELIABLE_TEST_ROWS,
        "common_outages": [
            {"start_utc": datetime.fromtimestamp(start / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M"),
             "max_missing_minutes": gap_max_len[start], "symbols": n}
            for start, n in sorted(gap_counter.items())
            if n >= OUTAGE_MIN_SYMBOLS
        ],
        "timeframes": results,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("3/3 Отчет...")
    write_report(manifest)
    print(f"Манифест: {MANIFEST_PATH}, отчет: {REPORT_PATH}")
    return manifest


def fmt_int(x: int) -> str:
    return f"{x:,}".replace(",", " ")


def write_report(manifest: dict) -> None:
    tfs = manifest["timeframes"]
    lp = manifest["label_parameters"]
    ref = None
    if MODEL_1M_MANIFEST.exists():
        ref = json.loads(MODEL_1M_MANIFEST.read_text(encoding="utf-8"))

    data_rows = []
    for tf, e in tfs.items():
        s = e["split_sizes"]
        d = e["class_distribution_pct"]
        data_rows.append(
            f"| `{tf}` | {fmt_int(e['intervals_with_data'])} | {fmt_int(e['complete_bars'])} | "
            f"{e['complete_share_pct']}% | {fmt_int(e['labeled_rows'])} | "
            f"{fmt_int(s['train'])} / {fmt_int(s['val'])} / {fmt_int(s['test'])} | "
            f"{d['-1']} / {d['0']} / {d['1']} |"
        )

    def metric_row(name: str, m: dict, reliability: str) -> str:
        lg = m["lightgbm"]
        f1 = lg["per_class_f1"]
        rec = lg.get("per_class_recall")
        rec_str = f"{rec['-1']:.4f} / {rec['1']:.4f}" if rec else "-"
        return (
            f"| {name} | {m['majority_baseline']['macro_f1']} | {m['rule_baseline']['macro_f1']} | "
            f"**{lg['macro_f1']}** | {f1['-1']} / {f1['0']} / {f1['1']} | {rec_str} | "
            f"{lg['dynamics']['switch_rate']} | {lg['dynamics']['avg_state_duration_bars']} | {reliability} |"
        )

    metric_rows = []
    if ref is not None:
        metric_rows.append(metric_row("`1m` (основная модель)", ref["test_metrics"], "да"))
    trained, skipped, unreliable = [], [], []
    for tf, e in tfs.items():
        if e["status"] != "trained":
            skipped.append(tf)
            metric_rows.append(f"| `{tf}` | - | - | - | - | - | - | - | нет модели |")
            continue
        trained.append(tf)
        if not e["reliable"]:
            unreliable.append(tf)
        reliability = "да" if e["reliable"] else f"нет ({fmt_int(e['split_sizes']['test'])} строк test)"
        metric_rows.append(metric_row(f"`{tf}`", e["test_metrics"], reliability))

    cm_blocks = [
        format_cm_md(f"Таймфрейм `{tf}` (LightGBM)", tfs[tf]["test_metrics"]["lightgbm"])
        for tf in trained
        if "confusion_matrix" in tfs[tf]["test_metrics"]["lightgbm"]
    ]
    cm_section = "\n\n".join(cm_blocks) if cm_blocks else "_Нет данных для матрицы ошибок._"

    feat_lines = [
        f"- `{tf}`: " + ", ".join(f"`{k}`" for k in tfs[tf]["top_5_features"]) for tf in trained
    ] or ["- нет обученных моделей"]

    outages = manifest.get("common_outages", [])
    outage_rows = [
        f"| {o['start_utc']} | {o['max_missing_minutes']} | {o['symbols']} |" for o in outages
    ]

    notes = []
    if unreliable:
        for tf in unreliable:
            e = tfs[tf]
            notes.append(
                f"- `{tf}`: в test только {fmt_int(e['split_sizes']['test'])} строк "
                f"(даты: {', '.join(e['test_dates_covered'])}). Метрики приведены для полноты, "
                f"но выводы по ним делать нельзя."
            )
    if skipped:
        notes.append(
            f"- {', '.join(f'`{t}`' for t in skipped)}: модель не обучалась, в одной из выборок меньше "
            f"{manifest['min_rows_per_split']} строк. Окно из 64 баров на `4h` занимает почти 11 суток, "
            f"на `1D` - 64 дня, а в датасете 26 дней и нет 16 октября."
        )

    # Выводы считаем по данным, а не пишем заранее
    conclusions = []
    reliable_trained = [tf for tf in trained if tf not in unreliable]
    for tf in reliable_trained:
        m = tfs[tf]["test_metrics"]
        gain = m["lightgbm"]["macro_f1"] - m["rule_baseline"]["macro_f1"]
        conclusions.append(
            f"- На `{tf}` LightGBM лучше rule-бейзлайна на {gain:+.4f} Macro F1 "
            f"({m['lightgbm']['macro_f1']} против {m['rule_baseline']['macro_f1']})."
        )
    if ref is not None and reliable_trained:
        chain = [("1m", ref["test_metrics"]["lightgbm"]["macro_f1"])] + [
            (tf, tfs[tf]["test_metrics"]["lightgbm"]["macro_f1"]) for tf in reliable_trained
        ]
        values = [v for _, v in chain]
        trend = " -> ".join(f"`{tf}` {v}" for tf, v in chain)
        if all(a > b for a, b in zip(values, values[1:])):
            conclusions.append(
                f"- Macro F1 снижается с ростом таймфрейма: {trend}. "
                f"Возможная причина - меньше обучающих примеров: на старшем таймфрейме баров в разы меньше. Эту причину мы не проверяли отдельно."
            )
        else:
            conclusions.append(f"- Зависимость Macro F1 от таймфрейма немонотонная: {trend}.")
    if outages:
        conclusions.append(
            f"- Основное ограничение старших таймфреймов - общие сбои платформы ({len(outages)} шт.). "
            f"Каждый сбой делает старший бар неполным и закрывает окна из 64 баров на время окна."
        )
    conclusions.append(
        "- Подход переносится на старшие таймфреймы без изменения признаков и разметки. "
        "Для `1h` и выше нужен датасет длиннее 26 дней."
    )

    report = f"""# Direction-state на старших таймфреймах (бонусная Часть 2)

Дата расчета (UTC): `{manifest['generated_at_utc']}`

## 1. Цель
Проверить, переносится ли подход `direction-state` с таймфрейма `1m` на старшие таймфреймы
`5m`, `15m`, `1h`, `4h` и `1D`. Схема признаков, разметки и модели не меняется.

## 2. Метод
1. **Агрегация** (`src/data/resample.py`). Минутные свечи группируются в интервалы от полуночи UTC.
   `open` - первая минута, `high` - максимум, `low` - минимум, `close` - последняя минута,
   `volume` - сумма, `rd_value` - значение на последней минуте.
   Бар создается только из полного набора минут. Если внутри интервала есть разрыв, бар отбрасывается.
   Колонка `signal_barrier` не читается.
2. **Каузальность.** Бар доступен только после закрытия последней минуты (`close_time`).
   Тесты в `tests/test_resample.py` проверяют, что закрытые бары не меняются при добавлении
   или изменении будущих минут и что незакрытый интервал не попадает в выход.
3. **Склейка суток.** Файлы одного инструмента за разные дни объединяются в один ряд.
   Признаки и метки проверяют непрерывность по `timestamp` с шагом бара, поэтому окно
   не проходит через пропущенный день или разрыв.
4. **Признаки и метки.** Те же 29 признаков по окну из 64 баров и та же разметка:
   горизонт `H = {lp['horizon_bars']}` баров, `vol_window = {lp['vol_window']}`,
   `vol_multiplier = {lp['vol_multiplier']}`, `min_return_pct = {lp['min_return_pct']}`.
   Горизонт задан в барах, поэтому во времени он разный: 50 минут на `5m`, 10 часов на `1h`.
5. **Валидация.** Сплит по датам как у `1m`: train `{manifest['split']['train_dates']}`,
   val `{manifest['split']['val_dates']}`, test `{manifest['split']['test_dates']}`.
   После склейки суток метка последних баров train-дня смотрит в первый день val.
   Поэтому строка остается в выборке, только если последний бар ее метки закрыт до начала
   следующей выборки (purge).
6. **Модель.** LightGBM с теми же гиперпараметрами, что у `1m`, и те же бейзлайны.
   Модели сохраняются в `artifacts/model_lgbm_<tf>.joblib`.
   Для онлайн-инференса функция `build_online_window` собирает окно из 64 закрытых баров,
   дальше работает тот же `compute_features_from_window`.

## 3. Данные по таймфреймам

| Таймфрейм | Интервалов с данными | Полных баров | Доля полных | Строк с признаками и меткой | train / val / test | Классы -1 / 0 / 1, % |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
{chr(10).join(data_rows)}

Доля полных баров падает с ростом таймфрейма: чем длиннее интервал, тем чаще в него попадает
хотя бы одна пропущенная минута. Строк с признаками еще меньше, потому что окну нужны
64 полных бара подряд.

### Общие сбои платформы
Разрывы, которые есть одновременно у {OUTAGE_MIN_SYMBOLS} и более инструментов:

| Начало (UTC) | Пропущено минут (макс.) | Инструментов |
| :--- | :---: | :---: |
{chr(10).join(outage_rows) if outage_rows else "| - | - | - |"}

Сбой длится 1-3 минуты, но на `1h` он удаляет весь часовой бар. После этого окно из 64 часов
нельзя собрать примерно 2.7 суток. Два сбоя 24 октября закрывают почти весь test для `1h`.

## 4. Метрики на test

> **Оговорка о риске пересчёта `rd_value` (по ответам заказчика от 16.12.2026):** модели старших
> таймфреймов используют тот же базовый набор из 29 признаков с `rd_value`. 16 декабря расчёт
> `rd_value` перевели на завершённые интервалы, но **исторические октябрьские CSV не пересчитывались**,
> а окончательность `rd_value` в `v1` не гарантируется. Поэтому приведённые метрики являются
> offline-сравнением переносимости подхода и не доказывают онлайн-качество; подробный разбор риска
> и парный прогон `full` vs `safe` (без `rd_value`) приведены в [`reports/improved-1m.md`](improved-1m.md).

| Таймфрейм | Majority | Rule-based | LightGBM Macro F1 | LightGBM F1 -1 / 0 / 1 | LightGBM Recall -1 / 1 | Доля переключений | Ср. длительность, баров | Надежная оценка |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(metric_rows)}

Строка `1m` взята из `manifests/model-manifest.json`. Модель `1m` обучалась без склейки суток
и на подвыборке 35% train, поэтому сравнение с ней приблизительное.
Оценка считается надежной, если в test не меньше {fmt_int(manifest['reliable_test_rows'])} строк.

{chr(10).join(notes)}

### Confusion Matrix и Recall по классам (test)

{cm_section}

### Самые важные признаки (top-5, split importance)
{chr(10).join(feat_lines)}

## 5. Ограничения
- **Риск пересчёта `rd_value`:** признаки включают `rd_*` из непересчитанного октябрьского архива (подробнее — в [`reports/improved-1m.md`](improved-1m.md)); для онлайн-применения требуется переобучение на чистых снимках API v2 или переход на набор признаков без `rd_*`.
- Датасет покрывает 26 дней. Для старших таймфреймов это мало, особенно с учетом общих сбоев.
- Распределение классов зависит от таймфрейма, потому что порог `min_return_pct`
  одинаковый, а волатильность бара растет с его длиной.
- Гиперпараметры модели и разметки не подбирались отдельно для каждого таймфрейма.
- Правило полных баров строгое: даже одна пропущенная минута удаляет старший бар.
  Мягкое правило (допуск 1-2 минут) дало бы больше данных, но исказило бы OHLCV и объем.
- Сервис инференса (`src/infer.py`, валидатор) пока принимает только `1m`. Старшие модели
  проверены offline и через `build_online_window`, но не через HTTP-контракт.

## 6. Выводы
{chr(10).join(conclusions)}

Полные цифры по каждому таймфрейму сохранены в `manifests/multi-timeframe.json`.
Отчет создается командой `python -m src.train_multi_tf` и воспроизводится на тех же данных.
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Direction-state на старших таймфреймах")
    parser.add_argument("--timeframes", nargs="*", default=list(TIMEFRAMES), choices=list(TIMEFRAMES))
    args = parser.parse_args()
    run(args.timeframes)
