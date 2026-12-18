# Подбор гиперпараметров и порога уверенности для старших таймфреймов (Task 10, продолжение)
#
# Запуск (нужна папка data/):
#   python -m src.tune_multi_tf
#
# Что делает скрипт:
# 1. Для 5m и 15m перебирает несколько конфигураций LightGBM.
# 2. Для каждой модели подбирает порог уверенности: если max(p) ниже порога,
#    прогноз BUY/SELL заменяется на NEUTRAL (тот же фильтр, что в задаче 17).
# 3. Конфигурацию и порог выбирает по Macro F1 на val. Test используется один раз, в конце.
# 4. Для честного сравнения тот же подбор порога делает для 1m с базовой конфигурацией.
# 5. Выбранные модели 5m и 15m сохраняет вместе с порогом в artifacts/.
#
# 1h не настраиваем: в val только около 800 строк, порог на такой выборке переобучится.

import json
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
from src.data.resample import BAR_MS
from src.features.feature_builder import FEATURE_NAMES
from src.train import sha256_file
from src.train_multi_tf import (
    ARTIFACTS_DIR,
    CLASSES,
    CONFIG_PATH,
    MODEL_1M_MANIFEST,
    RAW_DIR,
    build_tf_rows,
    class_recall_and_cm,
    files_by_symbol,
    fmt_int,
    format_cm_md,
    load_symbol_minutes,
    split_rows,
)

MANIFEST_PATH = Path("manifests/multi-timeframe-tuning.json")
REPORT_PATH = Path("reports/multi-timeframe-tuning.md")
MULTI_TF_MANIFEST = Path("manifests/multi-timeframe.json")

TUNED_TIMEFRAMES = {"5m": 5, "15m": 15}
REFERENCE_1M = {"1m": 1}
# Модель 1m обучалась на подвыборке 35% train. Повторяем это, чтобы сравнение было с той же моделью.
SAMPLE_FRAC_1M = 0.35
THRESHOLDS = [0.0] + [round(x, 2) for x in np.arange(0.34, 0.90, 0.01)]

COMMON = dict(
    objective="multiclass",
    num_class=3,
    colsample_bytree=0.8,
    class_weight="balanced",
    subsample_for_bin=100_000,
    n_jobs=-1,
    verbose=-1,
)
# A повторяет исходную модель. В ней subsample задан без subsample_freq, поэтому бэггинг
# фактически выключен. В B-D бэггинг включен явно.
CONFIGS: Dict[str, dict] = {
    "A_base": dict(n_estimators=250, learning_rate=0.05, num_leaves=31, subsample=0.8),
    "B_leaves63": dict(n_estimators=1000, learning_rate=0.05, num_leaves=63, min_child_samples=100,
                       subsample=0.8, subsample_freq=1),
    "C_leaves127": dict(n_estimators=1500, learning_rate=0.03, num_leaves=127, min_child_samples=300,
                        subsample=0.8, subsample_freq=1),
    "D_reg": dict(n_estimators=1000, learning_rate=0.05, num_leaves=31, min_child_samples=200,
                  reg_lambda=5.0, subsample=0.8, subsample_freq=1),
}


def collect_rows(timeframes: Dict[str, int], label_params: dict) -> Dict[str, pd.DataFrame]:
    symbol_files = files_by_symbol(RAW_DIR)
    parts = {tf: [] for tf in timeframes}
    for i, (_, paths) in enumerate(sorted(symbol_files.items()), 1):
        minute_df = load_symbol_minutes(paths)
        for tf, minutes in timeframes.items():
            rows = build_tf_rows(minute_df, minutes, label_params)
            if not rows.empty:
                parts[tf].append(rows)
        if i % 50 == 0:
            print(f"   обработано инструментов: {i}")
    return {tf: pd.concat(p, ignore_index=True) for tf, p in parts.items()}


def apply_threshold(probs: np.ndarray, thr: float) -> np.ndarray:
    # Столбцы вероятностей: [-1, 0, 1]
    pred = np.argmax(probs, axis=1) - 1
    weak = probs.max(axis=1) < thr
    pred[weak] = 0
    return pred.astype(np.int8)


def best_threshold(probs: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    best = (0.0, -1.0)
    for thr in THRESHOLDS:
        f1 = f1_score(y, apply_threshold(probs, thr), labels=[-1, 0, 1], average="macro", zero_division=0)
        if f1 > best[1]:
            best = (thr, f1)
    return best[0], round(float(best[1]), 4)


def fit(params: dict, train: pd.DataFrame, val: pd.DataFrame, seed: int) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(**COMMON, **params, random_state=seed)
    model.fit(
        train[FEATURE_NAMES].to_numpy(),
        train["target"].to_numpy() + 1,
        eval_X=val[FEATURE_NAMES].to_numpy(),
        eval_y=val["target"].to_numpy() + 1,
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    return model


def save_tuned_model(
    model: lgb.LGBMClassifier, tf: str, config: str, thr: float, out_dir: Path = ARTIFACTS_DIR
) -> dict:
    """Сохраняет модель вместе с порогом. Исходный файл model_lgbm_<tf>.joblib не перезаписываем."""
    path = out_dir / f"model_lgbm_{tf}_tuned.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "feature_names": FEATURE_NAMES,
        "classes": CLASSES,
        "timeframe": tf,
        "bar_ms": TUNED_TIMEFRAMES[tf] * BAR_MS,
        "config": config,
        "threshold": float(thr),
        "model_version": f"0.2.0-lgbm-{tf}-tuned",
    }, path)
    return {"path": path.as_posix(), "sha256": sha256_file(path)}


def tune_timeframe(tf: str, splits: Dict[str, pd.DataFrame], configs: List[str], seed: int) -> dict:
    train, val, test = splits["train"], splits["val"], splits["test"]
    y_val = val["target"].to_numpy()
    trials = []
    models = {}
    for name in configs:
        model = fit(CONFIGS[name], train, val, seed)
        probs = model.predict_proba(val[FEATURE_NAMES].to_numpy())
        raw_f1 = f1_score(y_val, apply_threshold(probs, 0.0), labels=[-1, 0, 1], average="macro", zero_division=0)
        thr, thr_f1 = best_threshold(probs, y_val)
        trials.append({
            "config": name,
            "best_iteration": int(model.best_iteration_ or CONFIGS[name]["n_estimators"]),
            "val_macro_f1_raw": round(float(raw_f1), 4),
            "val_best_threshold": thr,
            "val_macro_f1_filtered": thr_f1,
        })
        models[name] = model
        print(f"   {tf} {name}: val raw={raw_f1:.4f}, порог {thr} -> {thr_f1}")

    best = max(trials, key=lambda t: t["val_macro_f1_filtered"])
    y_test = test["target"].to_numpy()
    dates = test["date"].to_numpy()
    syms = test["symbol"].to_numpy()

    def evaluate(name: str, thr: float, label: str) -> dict:
        probs = models[name].predict_proba(test[FEATURE_NAMES].to_numpy())
        pred = apply_threshold(probs, thr)
        res = evaluate_predictions(y_test, pred, dates, syms, label)
        res.pop("text_report", None)
        per_class_recall, cm = class_recall_and_cm(y_test, pred)
        res["per_class_recall"] = per_class_recall
        res["confusion_matrix"] = cm
        return res

    test_results = {"base_raw": evaluate(configs[0], 0.0, f"{tf} {configs[0]}, без порога")}
    test_results["best_raw"] = evaluate(best["config"], 0.0, f"{tf} {best['config']}, без порога")
    test_results["best_filtered"] = evaluate(
        best["config"], best["val_best_threshold"], f"{tf} {best['config']}, порог {best['val_best_threshold']}"
    )
    result = {
        "split_sizes": {k: int(len(v)) for k, v in splits.items()},
        "trials": trials,
        "selected": best,
        "test": test_results,
    }
    # 1m здесь только для сравнения, ее модель не сохраняем
    if tf in TUNED_TIMEFRAMES:
        result["artifact"] = save_tuned_model(
            models[best["config"]], tf, best["config"], best["val_best_threshold"]
        )
    return result


def run() -> dict:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    train_end = cfg["train"]["train_end_date"]
    val_end = cfg["train"]["val_end_date"]
    seed = int(cfg["train"].get("random_seed", 42))

    print("1/3 Сборка строк 1m, 5m, 15m...")
    rows = collect_rows({**REFERENCE_1M, **TUNED_TIMEFRAMES}, cfg["labels"])

    print("2/3 Подбор конфигурации и порога на val...")
    results = {}
    for tf in list(TUNED_TIMEFRAMES) + list(REFERENCE_1M):
        splits = split_rows(rows.pop(tf), train_end, val_end)
        if tf == "1m":
            splits["train"] = splits["train"].sample(frac=SAMPLE_FRAC_1M, random_state=seed)
            configs = ["A_base"]
        else:
            configs = list(CONFIGS)
        results[tf] = tune_timeframe(tf, splits, configs, seed)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection": "config and threshold chosen by val Macro F1, test evaluated once",
        "thresholds_grid": [THRESHOLDS[0], THRESHOLDS[1], THRESHOLDS[-1]],
        "configs": CONFIGS,
        "timeframes": results,
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("3/3 Отчет...")
    write_report(manifest)
    print(f"Манифест: {MANIFEST_PATH}, отчет: {REPORT_PATH}")
    return manifest


def write_report(manifest: dict) -> None:
    res = manifest["timeframes"]
    ref_1m_manifest = json.loads(MODEL_1M_MANIFEST.read_text(encoding="utf-8"))
    ref_1m = ref_1m_manifest["test_metrics"]["lightgbm"]
    ref_1m_test_rows = int(ref_1m_manifest.get("split", {}).get("test_samples", 1_257_205))
    stitched_1m_test_rows = int(res["1m"]["split_sizes"]["test"])
    base_tf = json.loads(MULTI_TF_MANIFEST.read_text(encoding="utf-8"))["timeframes"] if MULTI_TF_MANIFEST.exists() else {}

    trial_rows = []
    for tf in TUNED_TIMEFRAMES:
        for t in res[tf]["trials"]:
            mark = " (выбрана)" if t["config"] == res[tf]["selected"]["config"] else ""
            trial_rows.append(
                f"| `{tf}` | `{t['config']}`{mark} | {t['best_iteration']} | {t['val_macro_f1_raw']} | "
                f"{t['val_best_threshold']} | {t['val_macro_f1_filtered']} |"
            )
    t1m = res["1m"]["trials"][0]
    trial_rows.append(
        f"| `1m` | `A_base` | {t1m['best_iteration']} | {t1m['val_macro_f1_raw']} | "
        f"{t1m['val_best_threshold']} | {t1m['val_macro_f1_filtered']} |"
    )

    def line(name: str, r: dict) -> str:
        f1 = r["per_class_f1"]
        rec = r.get("per_class_recall")
        rec_str = f"{rec['-1']:.4f} / {rec['1']:.4f}" if rec else "-"
        return (
            f"| {name} | **{r['macro_f1']}** | {f1['-1']} / {f1['0']} / {f1['1']} | "
            f"{rec_str} | {r['dynamics']['switch_rate']} | {r['dynamics']['avg_state_duration_bars']} |"
        )

    test_rows = [line("`1m` исходная модель (`model-manifest.json`)", ref_1m)]
    for tf in ["1m"] + list(TUNED_TIMEFRAMES):
        r = res[tf]
        sel = r["selected"]
        if tf != "1m":
            test_rows.append(line(f"`{tf}` исходная (`A_base`, без порога)", r["test"]["base_raw"]))
            test_rows.append(line(f"`{tf}` лучшая конфигурация `{sel['config']}`, без порога", r["test"]["best_raw"]))
        test_rows.append(line(f"`{tf}` `{sel['config']}` + порог {sel['val_best_threshold']}", r["test"]["best_filtered"]))

    cm_blocks = [
        format_cm_md(
            f"`{tf}` — `{res[tf]['selected']['config']}` + порог {res[tf]['selected']['val_best_threshold']}",
            res[tf]["test"]["best_filtered"],
        )
        for tf in ["1m"] + list(TUNED_TIMEFRAMES)
        if "confusion_matrix" in res[tf]["test"]["best_filtered"]
    ]
    cm_section = "\n\n".join(cm_blocks) if cm_blocks else "_Нет данных для матрицы ошибок._"

    artifact_rows = [
        f"| `{tf}` | `{res[tf]['artifact']['path']}` | {res[tf]['selected']['val_best_threshold']} | "
        f"`{res[tf]['artifact']['sha256']}` |"
        for tf in TUNED_TIMEFRAMES
    ]

    reference = ref_1m["macro_f1"]
    filtered_1m = res["1m"]["test"]["best_filtered"]["macro_f1"]
    concl = []
    for tf in TUNED_TIMEFRAMES:
        r = res[tf]["test"]
        before = base_tf.get(tf, {}).get("test_metrics", {}).get("lightgbm", {}).get("macro_f1", r["base_raw"]["macro_f1"])
        after = r["best_filtered"]["macro_f1"]
        vs_ref = "выше" if after > reference else "ниже"
        vs_fair = "выше" if after > filtered_1m else "ниже"
        concl.append(
            f"- `{tf}`: Macro F1 на test {before} -> {after} ({after - before:+.4f}). "
            f"Это {vs_ref} исходного результата `1m` ({reference}) и {vs_fair} `1m` с тем же порогом ({filtered_1m})."
        )
    best_raw_gain = {tf: res[tf]["test"]["best_raw"]["macro_f1"] - res[tf]["test"]["base_raw"]["macro_f1"]
                     for tf in TUNED_TIMEFRAMES}
    thr_gain = {tf: res[tf]["test"]["best_filtered"]["macro_f1"] - res[tf]["test"]["best_raw"]["macro_f1"]
                for tf in TUNED_TIMEFRAMES}
    main_source = "порог уверенности" if sum(thr_gain.values()) > sum(best_raw_gain.values()) else "подбор гиперпараметров"
    concl.append(
        "- Вклад подбора гиперпараметров (без порога): "
        + ", ".join(f"`{tf}` {g:+.4f}" for tf, g in best_raw_gain.items())
        + ". Вклад порога: "
        + ", ".join(f"`{tf}` {g:+.4f}" for tf, g in thr_gain.items())
        + f". Основной прирост дает {main_source}."
    )
    for tf in TUNED_TIMEFRAMES:
        sw0 = res[tf]["test"]["base_raw"]["dynamics"]["switch_rate"]
        sw1 = res[tf]["test"]["best_filtered"]["dynamics"]["switch_rate"]
        concl.append(
            f"- Доля переключений на `{tf}`: {sw0} -> {sw1}. "
            + ("Сигнал стал стабильнее." if sw1 < sw0 else "Стабильность сигнала не улучшилась.")
        )

    report = f"""# Подбор модели для старших таймфреймов

Дата расчета (UTC): `{manifest['generated_at_utc']}`

## 1. Цель
Проверить, можно ли улучшить результат `5m` и `15m` из `reports/multi-timeframe.md`
и сравнить его с исходным результатом `1m` (Macro F1 = {reference}).
Других эталонных результатов в материалах кейса нет: датасет поставляется без разметки и без бейзлайна.

## 2. Метод
1. Признаки, метки и сплит те же, что в `src/train_multi_tf.py` (purge на границах выборок).
2. Для `5m` и `15m` проверены четыре конфигурации LightGBM:

| Конфигурация | Параметры |
| :--- | :--- |
{chr(10).join(f"| `{k}` | {', '.join(f'{p}={v}' for p, v in v_.items())} |" for k, v_ in manifest['configs'].items())}

3. Порог уверенности: если максимальная вероятность меньше порога, прогноз BUY/SELL
   заменяется на NEUTRAL. Порог перебирается от 0.34 до 0.89 с шагом 0.01 (0 - без порога).
4. Конфигурация и порог выбираются по Macro F1 на **val**. Test используется один раз
   для выбранной пары. Так результат на test не подогнан под test.
5. Для честного сравнения тот же подбор порога выполнен для `1m` с исходной конфигурацией
   и той же подвыборкой 35% train.

## 3. Результаты на val

| Таймфрейм | Конфигурация | Деревьев | Macro F1 без порога | Лучший порог | Macro F1 с порогом |
| :--- | :--- | :---: | :---: | :---: | :---: |
{chr(10).join(trial_rows)}

## 4. Результаты на test

> **Оговорка о риске пересчёта `rd_value` (по ответам заказчика от 16.12.2026):** все модели в этом
> отчёте обучаются на 29 базовых признаках с `rd_value` из непересчитанного октябрьского архива.
> Поскольку 16 декабря расчёт `rd_value` перевели на завершённые интервалы без пересчёта истории,
> метрики выше отражают offline-эффект тюнинга и порога и не доказывают онлайн-качество; разбор
> риска и сопоставимый прогон без `rd_value` (`safe`) приведены в [`reports/improved-1m.md`](improved-1m.md).

| Модель | Macro F1 | F1 -1 / 0 / 1 | Recall -1 / 1 | Доля переключений | Ср. длительность, баров |
| :--- | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(test_rows)}

> **Разница числа строк `1m` на test:** исходная модель (`model-manifest.json`, без склейки суток)
> оценена на **{fmt_int(ref_1m_test_rows)}** строках test, а эталонный прогон `1m` в этом скрипте
> (со склейкой последовательных суток, как у `5m`/`15m`) — на **{fmt_int(stitched_1m_test_rows)}** строках
> test (разница `+{fmt_int(stitched_1m_test_rows - ref_1m_test_rows)}` строк за счёт сохранения баров
> на непрерывных переходах между соседними сутками без повторного прогрева).

### Confusion Matrix и Recall по классам (test, выбранные конфигурации с порогом)

{cm_section}

## 5. Выводы
{chr(10).join(concl)}
- Таймфреймы решают разные задачи: горизонт 10 баров на `15m` - это 2.5 часа, на `1m` - 10 минут.
  Поэтому сравнение Macro F1 между таймфреймами показывает только порядок величин.

## 6. Ограничения
- **Риск пересчёта `rd_value`:** модели используют `rd_*` из непересчитанных октябрьских CSV (см. [`reports/improved-1m.md`](improved-1m.md)); для боевого онлайна нужно переобучение на снимках API v2 или отказ от `rd_*`.
- Перебор конфигураций небольшой (4 варианта). Более широкий поиск может дать еще прирост.
- Порог выбран на 3 днях val. На других периодах оптимальный порог может отличаться.
- `1h` не настраивался: в val около 800 строк, этого мало для выбора порога.

## 7. Сохраненные модели
Файл содержит модель, порядок признаков и порог уверенности. Модели воспроизводятся командой
`python -m src.tune_multi_tf`.

| Таймфрейм | Файл | Порог | SHA256 |
| :--- | :--- | :---: | :--- |
{chr(10).join(artifact_rows)}
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    run()
