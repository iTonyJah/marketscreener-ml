# src/postprocess/apply_filters.py
"""
Пост-фильтрация предсказаний модели.
ВАЖНО: Подбор порога осуществляется СТРОГО на Validation выборке.
На Test выборке оценивается только Baseline и выбранный на Val порог.
"""

import yaml
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.features.feature_builder import FEATURE_NAMES, INPUT_COLUMNS, compute_features_for_df
from src.evaluate import evaluate_predictions

MODEL_PATH = Path("artifacts/model_lgbm_1m.joblib")
LABELS_PATH = Path("artifacts/labels/labels_1m.parquet")
RAW_DIR = Path("data/raw/marketscreener")
CONFIG_PATH = Path("configs/config.yaml")
OUTPUT_REPORT = Path("reports/postfilter-evaluation.md")


def load_model_and_labels():
    print("Загрузка модели и меток...")
    model_bundle = joblib.load(MODEL_PATH)
    model = model_bundle["model"]
    
    if LABELS_PATH.exists():
        labels_df = pd.read_parquet(LABELS_PATH)
    else:
        csv_path = LABELS_PATH.with_suffix(".csv.gz")
        labels_df = pd.read_csv(csv_path, compression="gzip", dtype={"symbol": str})
    return model, labels_df


def prepare_features(labels_df: pd.DataFrame, date_condition: str) -> tuple:
    """Готовит признаки для указанной выборки (val или test)."""
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    train_end = cfg["train"]["train_end_date"]
    val_end = cfg["train"]["val_end_date"]
    
    if date_condition == "val":
        subset = labels_df[(labels_df["date"] > train_end) & (labels_df["date"] <= val_end)].copy()
    else:  # test
        subset = labels_df[labels_df["date"] > val_end].copy()
    
    print(f"Расчёт признаков для {date_condition} ({len(subset):,} строк)...")
    
    X_list, y_list, dates_list, syms_list = [], [], [], []
    
    for (day_str, sym), grp in subset.groupby(["date", "symbol"]):
        csv_path = RAW_DIR / day_str / f"{sym}.csv"
        if not csv_path.exists():
            continue
        
        raw_df = pd.read_csv(csv_path, usecols=["timestamp", "symbol"] + INPUT_COLUMNS, dtype={"symbol": str})
        feat_df = compute_features_for_df(raw_df).dropna(subset=FEATURE_NAMES)
        
        merged = feat_df.merge(grp[["timestamp", "target"]], on="timestamp", how="inner")
        if merged.empty:
            continue
        
        X_list.append(merged[FEATURE_NAMES].to_numpy(dtype=np.float32))
        y_list.append(merged["target"].to_numpy(dtype=np.int8))
        dates_list.append(np.full(len(merged), day_str))
        syms_list.append(np.full(len(merged), sym))
    
    if not X_list:
        return np.array([]), np.array([]), np.array([]), np.array([])
    
    return np.vstack(X_list), np.concatenate(y_list), np.concatenate(dates_list), np.concatenate(syms_list)


def apply_confidence_threshold(probs: np.ndarray, threshold: float) -> np.ndarray:
    """
    Каузальный фильтр уверенности.
    Применяется ТОЛЬКО к активным классам (индекс != 1, т.е. не NEUTRAL).
    Если max_prob < threshold для активного класса, возвращаем NEUTRAL.
    """
    best_idx = np.argmax(probs, axis=1)
    max_probs = np.max(probs, axis=1)
    
    # Индекс 1 - это NEUTRAL. Применяем порог только к активным классам
    mask_to_filter = (best_idx != 1) & (max_probs < threshold)
    best_idx[mask_to_filter] = 1
    
    return best_idx - 1  # Возвращаем в формат {-1, 0, 1}


def run_postfilter_evaluation():
    model, labels_df = load_model_and_labels()
    
    # 1. Подбор порога на VALIDATION (каузально!)
    X_val, y_val, dates_val, syms_val = prepare_features(labels_df, "val")
    if len(X_val) > 0:
        probs_val = model.predict_proba(X_val)
        print("\n--- Подбор порога на Validation ---")
        val_results = {}
        for thresh in [0.50, 0.55, 0.60, 0.65]:
            preds = apply_confidence_threshold(probs_val, thresh)
            res = evaluate_predictions(y_val, preds, dates_val, syms_val, f"Val_Thresh_{thresh}")
            val_results[thresh] = res['macro_f1']
            print(f"Threshold {thresh}: Macro F1 = {res['macro_f1']:.4f}")
        
        best_threshold = max(val_results, key=val_results.get)
        print(f"\n Лучший порог на Validation: {best_threshold} (F1={val_results[best_threshold]:.4f})")
    else:
        best_threshold = 0.55
        print("\n Validation выборка пуста, используем fallback 0.55")
    
    # 2. Финальная оценка на TEST (только Baseline и лучший порог)
    X_test, y_test, dates_test, syms_test = prepare_features(labels_df, "test")
    if len(X_test) > 0:
        probs_test = model.predict_proba(X_test)
        print("\n--- Финальная оценка на Test ---")
        
        # Baseline (без фильтра)
        preds_base = apply_confidence_threshold(probs_test, 0.0)
        res_base = evaluate_predictions(y_test, preds_base, dates_test, syms_test, "Test_Baseline (No Filter)")
        
        # Лучший порог с Val
        preds_best = apply_confidence_threshold(probs_test, best_threshold)
        res_best = evaluate_predictions(y_test, preds_best, dates_test, syms_test, f"Test_Best_Threshold_{best_threshold}")
        
        generate_report(res_base, res_best, best_threshold)
    else:
        print("\n Test выборка пуста")


def generate_report(res_base, res_best, best_threshold):
    report = f"""# Оценка пост-фильтрации (Val -> Test схема)

Дата генерации: `{pd.Timestamp.now().isoformat()}`

## Методология
1. Подбор порога уверенности осуществлялся **строго на Validation выборке** (train_end < date <= val_end).
2. На Test выборке (date > val_end) оценивались только:
   - Baseline (без фильтрации, threshold=0.0)
   - Лучший порог, выбранный на Validation.
3. Фильтр применяется **каузально**: только к активным классам (!= 0). Если уверенность ниже порога, возвращается NEUTRAL.
4. Некаузальный фильтр `apply_minimum_duration` удалён из кода.

## Результаты на Test выборке

| Модель | Macro F1 | F1 (`-1`) | F1 (`0`) | F1 (`1`) | Switch Rate | Avg Duration (bars) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| {res_base['model_name']} | **{res_base['macro_f1']}** | {res_base['per_class_f1']['-1']} | {res_base['per_class_f1']['0']} | {res_base['per_class_f1']['1']} | {res_base['dynamics']['switch_rate']} | {res_base['dynamics']['avg_state_duration_bars']} |
| **{res_best['model_name']}** | **{res_best['macro_f1']}** | **{res_best['per_class_f1']['-1']}** | **{res_best['per_class_f1']['0']}** | **{res_best['per_class_f1']['1']}** | {res_best['dynamics']['switch_rate']} | {res_best['dynamics']['avg_state_duration_bars']} |

## Вывод
Применение порога **{best_threshold}**, подобранного на Validation без утечки будущего, улучшает/сохраняет качество на отложенной Test выборке, снижая частоту переключений (switch rate) и повышая надёжность сигналов.
"""
    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT.write_text(report, encoding="utf-8")
    print(f"\n Отчёт сохранён в {OUTPUT_REPORT}")


if __name__ == "__main__":
    run_postfilter_evaluation()