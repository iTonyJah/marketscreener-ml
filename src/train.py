# Training & validation pipeline (Tasks 4-5)

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from src.evaluate import (
    evaluate_predictions,
    predict_majority_baseline,
    predict_rule_baseline,
)
from src.features.feature_builder import (
    FEATURE_NAMES,
    INPUT_COLUMNS,
    compute_features_for_df,
)

RAW_DIR = Path("data/raw/marketscreener")
LABELS_PARQUET = Path("artifacts/labels/labels_1m.parquet")
LABELS_CSV = Path("artifacts/labels/labels_1m.csv.gz")
CONFIG_PATH = Path("configs/config.yaml")

MODEL_PATH = Path("artifacts/model_lgbm_1m.joblib")
MODEL_MANIFEST_PATH = Path("manifests/model-manifest.json")
EVAL_REPORT_PATH = Path("reports/evaluation.md")
BAR_MS = 60_000


def load_labels() -> pd.DataFrame:
    if LABELS_PARQUET.exists():
        return pd.read_parquet(LABELS_PARQUET)
    if LABELS_CSV.exists():
        return pd.read_csv(LABELS_CSV, dtype={"symbol": str})
    raise FileNotFoundError("Не найден файл с метками в artifacts/labels/. Сначала запустите build_labels.py")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_training() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    tcfg = cfg["train"]
    train_end = tcfg["train_end_date"]
    val_end = tcfg["val_end_date"]
    embargo_bars = int(tcfg.get("embargo_bars", 0))
    embargo_ms = embargo_bars * BAR_MS
    sample_frac = float(tcfg.get("sample_frac_train", 0.35))
    seed = int(tcfg.get("random_seed", 42))

    print("1/4 Загрузка таргетов...")
    labels_df = load_labels()[["timestamp", "date", "symbol", "target", "label_available_timestamp"]]

    # Хронологическое разбиение + purge/embargo по label_available_timestamp на границах сплитов
    train_labels = labels_df[labels_df["date"] <= train_end]
    val_labels = labels_df[(labels_df["date"] > train_end) & (labels_df["date"] <= val_end)]
    test_labels = labels_df[labels_df["date"] > val_end]

    val_boundary_ts = int((pd.Timestamp(train_end, tz="UTC") + pd.Timedelta(days=1)).timestamp() * 1000)
    test_boundary_ts = int((pd.Timestamp(val_end, tz="UTC") + pd.Timedelta(days=1)).timestamp() * 1000)

    val_start_ts = min(val_boundary_ts, int(val_labels["timestamp"].min())) if not val_labels.empty else val_boundary_ts
    test_start_ts = min(test_boundary_ts, int(test_labels["timestamp"].min())) if not test_labels.empty else test_boundary_ts

    train_before = len(train_labels)
    val_before = len(val_labels)
    train_labels = train_labels[train_labels["label_available_timestamp"] <= val_start_ts - embargo_ms]
    val_labels = val_labels[val_labels["label_available_timestamp"] <= test_start_ts - embargo_ms]
    purged_train_rows = train_before - len(train_labels)
    purged_val_rows = val_before - len(val_labels)
    print(f"Purge + embargo ({embargo_bars} баров): отсечено train={purged_train_rows:,}, val={purged_val_rows:,}")

    if sample_frac < 1.0:
        train_labels = train_labels.sample(frac=sample_frac, random_state=seed)

    # Индексируем нужные (date, symbol) для быстрой сборки
    needed_labels = pd.concat([train_labels, val_labels, test_labels], ignore_index=True)
    labels_by_day_sym = {
        (d, s): grp for (d, s), grp in needed_labels.groupby(["date", "symbol"], sort=False)
    }

    print(f"2/4 Расчёт 29 каузальных признаков по {len(labels_by_day_sym)} файлам...")
    X_train_list, y_train_list = [], []
    X_val_list, y_val_list, val_dates, val_syms = [], [], [], []
    X_test_list, y_test_list, test_dates, test_syms = [], [], [], []

    read_cols = ["timestamp", "symbol"] + INPUT_COLUMNS
    for (day_str, sym), lbl_grp in sorted(labels_by_day_sym.items()):
        csv_path = RAW_DIR / day_str / f"{sym}.csv"
        if not csv_path.exists():
            continue

        raw_df = pd.read_csv(csv_path, usecols=read_cols, dtype={"symbol": str})
        feat_df = compute_features_for_df(raw_df).dropna(subset=FEATURE_NAMES)
        merged = feat_df.merge(lbl_grp[["timestamp", "target"]], on="timestamp", how="inner")
        if merged.empty:
            continue

        X_part = merged[FEATURE_NAMES].to_numpy(dtype=np.float32)
        y_part = merged["target"].to_numpy(dtype=np.int8)

        if day_str <= train_end:
            X_train_list.append(X_part)
            y_train_list.append(y_part)
        elif day_str <= val_end:
            X_val_list.append(X_part)
            y_val_list.append(y_part)
            val_dates.append(np.full(len(y_part), day_str))
            val_syms.append(np.full(len(y_part), sym))
        else:
            X_test_list.append(X_part)
            y_test_list.append(y_part)
            test_dates.append(np.full(len(y_part), day_str))
            test_syms.append(np.full(len(y_part), sym))

    X_train = np.vstack(X_train_list)
    y_train = np.concatenate(y_train_list)
    X_val = np.vstack(X_val_list)
    y_val = np.concatenate(y_val_list)
    val_dates_arr = np.concatenate(val_dates)
    val_syms_arr = np.concatenate(val_syms)

    X_test = np.vstack(X_test_list)
    y_test = np.concatenate(y_test_list)
    test_dates_arr = np.concatenate(test_dates)
    test_syms_arr = np.concatenate(test_syms)

    print(f"Размеры выборок: train={len(y_train):,}, val={len(y_val):,}, test={len(y_test):,}")

    # Сдвиг классов {-1, 0, 1} -> {0, 1, 2} для LightGBM multiclass
    y_train_cls = y_train + 1
    y_val_cls = y_val + 1

    print("3/4 Обучение LightGBM на CPU...")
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
        y_train_cls,
        eval_X=X_val,
        eval_y=y_val_cls,
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )

    print("4/4 Оценка на validation и test + сравнение с бейзлайнами...")
    rd_last_idx = FEATURE_NAMES.index("rd_last")
    rd_z30_idx = FEATURE_NAMES.index("rd_zscore_30")

    # Оценка на Test (отложенная выборка последних дней октября)
    pred_maj = predict_majority_baseline(len(y_test), majority_class=0)
    pred_rule = predict_rule_baseline(X_test[:, rd_last_idx], X_test[:, rd_z30_idx])
    pred_lgbm = (model.predict(X_test) - 1).astype(np.int8)

    res_maj = evaluate_predictions(y_test, pred_maj, test_dates_arr, test_syms_arr, "Baseline 1: Majority (NEUTRAL)")
    res_rule = evaluate_predictions(y_test, pred_rule, test_dates_arr, test_syms_arr, "Baseline 2: Rule-based (rd_value)")
    res_lgbm = evaluate_predictions(y_test, pred_lgbm, test_dates_arr, test_syms_arr, "Model: LightGBM (1m)")

    # Сохранение модели и манифеста
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    artifact_bundle = {
        "model": model,
        "feature_names": FEATURE_NAMES,
        "classes": [-1, 0, 1],
        "model_version": "0.1.0-lgbm-1m",
    }
    joblib.dump(artifact_bundle, MODEL_PATH)

    importances = dict(
        sorted(
            zip(FEATURE_NAMES, [int(x) for x in model.feature_importances_]),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )

    model_manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": "0.1.0-lgbm-1m",
        "algorithm": "LightGBMClassifier (multiclass, CPU)",
        "timeframe": "1m",
        "lookback_steps": 64,
        "num_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "split": {
            "train_dates": f"<= {train_end}",
            "val_dates": f"> {train_end} and <= {val_end}",
            "test_dates": f"> {val_end}",
            "embargo_bars": embargo_bars,
            "purged_train_rows": int(purged_train_rows),
            "purged_val_rows": int(purged_val_rows),
            "train_samples": int(len(y_train)),
            "val_samples": int(len(y_val)),
            "test_samples": int(len(y_test)),
        },
        "artifact": {
            "path": str(MODEL_PATH.as_posix()),
            "sha256": sha256_file(MODEL_PATH),
        },
        "test_metrics": {
            "majority_baseline": res_maj,
            "rule_baseline": res_rule,
            "lightgbm": res_lgbm,
        },
        "top_10_features_by_split_importance": dict(list(importances.items())[:10]),
    }

    MODEL_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_MANIFEST_PATH.write_text(json.dumps(model_manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # Генерация отчёта reports/evaluation.md
    top_feats_md = "\n".join(f"- `{k}`: {v}" for k, v in list(importances.items())[:10])
    eval_md = f"""# Оценка моделей и сравнение с бейзлайнами (Часть 1 — 1m)

Дата обучения (UTC): `{model_manifest['generated_at_utc']}`

## 1. Схема временного разбиения (без утечки будущего)
- **Train:** даты `<= {train_end}` ({len(y_train):,} примеров, подвыборка {int(sample_frac*100)}%)
- **Validation:** даты `{train_end}` — `{val_end}` ({len(y_val):,} примеров, early stopping)
- **Test (отложенная выборка):** даты `> {val_end}` ({len(y_test):,} примеров)
- **Защита от утечек:** разбиение строго по времени с purge + embargo (`embargo_bars = {embargo_bars}`, отсечено строк: `train={purged_train_rows:,}`, `val={purged_val_rows:,}` по `label_available_timestamp`), разрывы и границы суток не склеиваются, `signal_barrier` исключён.

## 2. Сводная таблица метрик на Test

| Модель | Macro F1 | F1 (`-1`) | F1 (`0`) | F1 (`1`) | Переключения (`switch_rate`) | Ср. длительность (баров) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| {res_maj['model_name']} | **{res_maj['macro_f1']}** | {res_maj['per_class_f1']['-1']} | {res_maj['per_class_f1']['0']} | {res_maj['per_class_f1']['1']} | {res_maj['dynamics']['switch_rate']} | {res_maj['dynamics']['avg_state_duration_bars']} |
| {res_rule['model_name']} | **{res_rule['macro_f1']}** | {res_rule['per_class_f1']['-1']} | {res_rule['per_class_f1']['0']} | {res_rule['per_class_f1']['1']} | {res_rule['dynamics']['switch_rate']} | {res_rule['dynamics']['avg_state_duration_bars']} |
| **{res_lgbm['model_name']}** | **{res_lgbm['macro_f1']}** | **{res_lgbm['per_class_f1']['-1']}** | **{res_lgbm['per_class_f1']['0']}** | **{res_lgbm['per_class_f1']['1']}** | {res_lgbm['dynamics']['switch_rate']} | {res_lgbm['dynamics']['avg_state_duration_bars']} |

## 3. Детальный отчёт LightGBM на Test
```text
{res_lgbm['text_report']}
```

## 4. Топ-10 наиболее важных признаков (LightGBM split importance)
{top_feats_md}
"""
    EVAL_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVAL_REPORT_PATH.write_text(eval_md, encoding="utf-8")
    print(f"\nГотово! Модель сохранена в {MODEL_PATH}")
    print(f"Macro F1 на Test: Majority={res_maj['macro_f1']}, Rule={res_rule['macro_f1']}, LightGBM={res_lgbm['macro_f1']}")
    print(f"Отчёт сохранён в {EVAL_REPORT_PATH}")


if __name__ == "__main__":
    run_training()
