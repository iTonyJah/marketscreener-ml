import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score

from src.evaluate_reversal import BAR_MS, match_reversal_events, probabilities_to_events
from src.features.feature_builder import FEATURE_NAMES, INPUT_COLUMNS, compute_features_for_df
from src.features.reversal_features import REVERSAL_FEATURE_NAMES, compute_reversal_features_for_df

RAW_DIR = Path("data/raw/marketscreener")
LABELS_PATH = Path("artifacts/labels/reversal_labels_1m.csv.gz")
CONFIG_PATH = Path("configs/config.yaml")
MODEL_PATH = Path("artifacts/reversal_lgbm_1m.joblib")
NO_RD_MODEL_PATH = Path("artifacts/reversal_lgbm_1m_no_rd.joblib")
MANIFEST_PATH = Path("manifests/reversal-model-manifest.json")
NO_RD_MANIFEST_PATH = Path("manifests/reversal-model-no-rd-manifest.json")
REPORT_PATH = Path("reports/reversal.md")
NO_RD_REPORT_PATH = Path("reports/reversal-no-rd.md")
ALL_FEATURES = FEATURE_NAMES + REVERSAL_FEATURE_NAMES
MODEL_VERSION = "0.2.0-reversal-lgbm-1m-3class"
CLASS_NAMES = ["TURN_DOWN", "NO_TURN", "TURN_UP"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def selected_features(exclude_rd: bool = False) -> list[str]:
    if not exclude_rd:
        return ALL_FEATURES.copy()
    return [
        name for name in ALL_FEATURES
        if not name.startswith("rd_") and not name.startswith("reversal_rd_")
    ]


def build_datasets(cfg: dict, feature_names: list[str] | None = None) -> dict:
    feature_names = feature_names or ALL_FEATURES
    train_cfg = cfg["train"]
    train_end = train_cfg["train_end_date"]
    val_end = train_cfg["val_end_date"]
    seed = int(train_cfg["random_seed"])
    sample_frac = float(train_cfg["sample_frac_train"])
    labels = pd.read_csv(
        LABELS_PATH,
        usecols=[
            "timestamp", "date", "symbol", "reversal", "reversal_direction",
            "confirmation_lag_bars", "label_valid",
        ],
        dtype={"symbol": str},
    )
    train_labels = labels[labels["date"] <= train_end]
    if sample_frac < 1:
        train_labels = train_labels.sample(frac=sample_frac, random_state=seed)
    validation_labels = labels[(labels["date"] > train_end) & (labels["date"] <= val_end)]
    test_labels = labels[labels["date"] > val_end]
    needed = pd.concat([train_labels, validation_labels, test_labels], ignore_index=True)
    grouped = {
        (date, symbol): group
        for (date, symbol), group in needed.groupby(["date", "symbol"], sort=False)
    }
    keys = (
        "X", "y", "target", "timestamps", "dates", "symbols", "directions",
        "rule", "rule_directions", "confirmation_lags",
    )
    parts = {split: {key: [] for key in keys} for split in ("train", "validation", "test")}
    label_columns = ["timestamp", "reversal", "reversal_direction", "confirmation_lag_bars", "label_valid"]
    read_columns = ["timestamp", "symbol"] + INPUT_COLUMNS

    for file_no, ((date, symbol), label_group) in enumerate(sorted(grouped.items()), 1):
        path = RAW_DIR / date / f"{symbol}.csv"
        if not path.exists():
            continue
        raw = pd.read_csv(path, usecols=read_columns, dtype={"symbol": str})
        base = compute_features_for_df(raw)
        extra = compute_reversal_features_for_df(raw)
        features = pd.concat([base, extra[REVERSAL_FEATURE_NAMES]], axis=1)
        merged = features.merge(label_group[label_columns], on="timestamp", how="inner")
        merged = merged[merged["label_valid"]].dropna(subset=feature_names)
        if merged.empty:
            continue
        split = "train" if date <= train_end else "validation" if date <= val_end else "test"
        parts[split]["X"].append(merged[feature_names].to_numpy(dtype=np.float32))
        parts[split]["y"].append(merged["reversal"].to_numpy(dtype=np.int8))
        parts[split]["target"].append((merged["reversal_direction"] + 1).to_numpy(dtype=np.int8))
        parts[split]["timestamps"].append(merged["timestamp"].to_numpy(dtype=np.int64))
        parts[split]["dates"].append(np.full(len(merged), date))
        parts[split]["symbols"].append(np.full(len(merged), symbol))
        parts[split]["directions"].append(merged["reversal_direction"].to_numpy(dtype=np.int8))
        bull = merged["reversal_rd_divergence_bull"].to_numpy(dtype=np.float64)
        bear = merged["reversal_rd_divergence_bear"].to_numpy(dtype=np.float64)
        parts[split]["rule"].append(((bull + bear) > 0).astype(np.float64))
        parts[split]["rule_directions"].append(np.where(bull > 0, 1, -1).astype(np.int8))
        parts[split]["confirmation_lags"].append(
            merged["confirmation_lag_bars"].to_numpy(dtype=np.float64)
        )
        if file_no % 1000 == 0:
            print(f"Признаки reversal: {file_no}/{len(grouped)}", flush=True)

    output = {}
    for split, split_parts in parts.items():
        if not split_parts["X"]:
            raise RuntimeError(f"Пустой набор {split}")
        output[split] = {
            key: np.concatenate(values) if key != "X" else np.vstack(values)
            for key, values in split_parts.items()
        }
        print(
            f"{split}: rows={len(output[split]['y']):,}, "
            f"events={int(output[split]['y'].sum()):,}"
        )
    return output


def event_frame(dataset: dict) -> pd.DataFrame:
    mask = dataset["target"] != 1
    return pd.DataFrame({
        "timestamp": dataset["timestamps"][mask],
        "symbol": dataset["symbols"][mask],
        "date": dataset["dates"][mask],
        "reversal_direction": dataset["directions"][mask],
        "confirmation_lag_bars": dataset["confirmation_lags"][mask],
    })


def periodic_events(dataset: dict, period_bars: int) -> pd.DataFrame:
    frame = pd.DataFrame({
        "timestamp": dataset["timestamps"],
        "symbol": dataset["symbols"],
        "date": dataset["dates"],
    }).sort_values(["symbol", "date", "timestamp"])
    outputs = []
    for (symbol, date), group in frame.groupby(["symbol", "date"], sort=False):
        last_emitted = None
        for timestamp in group["timestamp"]:
            if last_emitted is None or timestamp - last_emitted >= period_bars * BAR_MS:
                outputs.append({"timestamp": int(timestamp), "symbol": symbol, "date": date})
                last_emitted = timestamp
    return pd.DataFrame(outputs, columns=["timestamp", "symbol", "date"])


def per_bar_metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    probabilities = np.asarray(probabilities)
    if probabilities.ndim == 1:
        predicted = probabilities >= threshold
        return {
            "precision": round(float(precision_score(y_true, predicted, zero_division=0)), 6),
            "recall": round(float(recall_score(y_true, predicted, zero_division=0)), 6),
            "f1": round(float(f1_score(y_true, predicted, zero_division=0)), 6),
            "positive_predictions": int(predicted.sum()),
            "actual_positives": int(y_true.sum()),
        }
    predicted = probabilities.argmax(axis=1)
    per_precision = precision_score(y_true, predicted, labels=[0, 1, 2], average=None, zero_division=0)
    per_recall = recall_score(y_true, predicted, labels=[0, 1, 2], average=None, zero_division=0)
    per_f1 = f1_score(y_true, predicted, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "macro_precision": round(float(precision_score(y_true, predicted, labels=[0, 1, 2], average="macro", zero_division=0)), 6),
        "macro_recall": round(float(recall_score(y_true, predicted, labels=[0, 1, 2], average="macro", zero_division=0)), 6),
        "macro_f1": round(float(f1_score(y_true, predicted, labels=[0, 1, 2], average="macro", zero_division=0)), 6),
        "per_class": {
            CLASS_NAMES[index]: {
                "precision": round(float(per_precision[index]), 6),
                "recall": round(float(per_recall[index]), 6),
                "f1": round(float(per_f1[index]), 6),
            }
            for index in range(3)
        },
    }


def evaluate_probabilities(
    dataset: dict,
    probabilities: np.ndarray,
    threshold: float,
    max_lag: int,
    cooldown: int,
    directions: np.ndarray | None = None,
) -> tuple[dict, pd.DataFrame]:
    predictions = probabilities_to_events(
        probabilities,
        dataset["timestamps"],
        dataset["symbols"],
        dataset["dates"],
        threshold,
        cooldown,
        directions=directions,
    )
    return match_reversal_events(event_frame(dataset), predictions, max_lag)


def format_lag(metrics: dict) -> str:
    if metrics["lag_median_bars"] is None:
        return "—"
    return f"{metrics['lag_median_bars']} / {metrics['lag_p90_bars']}"


def run_reversal_training(exclude_rd: bool = False) -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    reversal_cfg = cfg["reversal"]
    max_lag = int(reversal_cfg["max_detection_lag_bars"])
    cooldown = int(reversal_cfg["prediction_cooldown_bars"])
    feature_names = selected_features(exclude_rd)
    datasets = build_datasets(cfg, feature_names)
    train = datasets["train"]
    validation = datasets["validation"]
    test = datasets["test"]

    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=100,
        colsample_bytree=0.8,
        subsample=0.8,
        class_weight="balanced",
        random_state=int(cfg["train"]["random_seed"]),
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        train["X"], train["target"],
        eval_X=validation["X"], eval_y=validation["target"],
        eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    validation_probabilities = model.predict_proba(validation["X"])
    test_probabilities = model.predict_proba(test["X"])

    threshold_results = {}
    threshold_grid = [0.01, 0.025, 0.05, 0.075] + [round(value, 1) for value in np.arange(0.1, 0.91, 0.1)]
    for threshold in threshold_grid:
        metrics, _ = evaluate_probabilities(
            validation, validation_probabilities, float(threshold), max_lag, cooldown
        )
        threshold_results[str(float(threshold))] = metrics
        print(
            f"threshold={threshold:g}: val F1={metrics['f1']:.4f}, "
            f"P={metrics['precision']:.4f}, R={metrics['recall']:.4f}",
            flush=True,
        )
    selected_threshold = float(max(
        threshold_results,
        key=lambda value: (threshold_results[value]["f1"], threshold_results[value]["precision"]),
    ))
    validation_metrics, _ = evaluate_probabilities(
        validation, validation_probabilities, selected_threshold, max_lag, cooldown
    )
    test_metrics, _ = evaluate_probabilities(
        test, test_probabilities, selected_threshold, max_lag, cooldown
    )
    if exclude_rd:
        rule_validation = None
        rule_test = None
    else:
        rule_validation, _ = evaluate_probabilities(
            validation, validation["rule"], 0.5, max_lag, cooldown,
            directions=validation["rule_directions"],
        )
        rule_test, _ = evaluate_probabilities(
            test, test["rule"], 0.5, max_lag, cooldown,
            directions=test["rule_directions"],
        )
    periodic_validation, _ = match_reversal_events(
        event_frame(validation), periodic_events(validation, cooldown), max_lag
    )
    periodic_test, _ = match_reversal_events(
        event_frame(test), periodic_events(test, cooldown), max_lag
    )
    f1_gain = test_metrics["f1"] - periodic_test["f1"]
    if f1_gain > 0:
        comparison_conclusion = f"LightGBM превзошёл periodic_10 на {f1_gain:.4f} F1. Преимущество требует подтверждения на новом периоде."
    else:
        comparison_conclusion = f"LightGBM уступил periodic_10 на {abs(f1_gain):.4f} F1. Преимущество над тривиальным бейзлайном не подтверждено; отрицательный результат сохранён."

    model_path = NO_RD_MODEL_PATH if exclude_rd else MODEL_PATH
    manifest_path = NO_RD_MANIFEST_PATH if exclude_rd else MANIFEST_PATH
    report_path = NO_RD_REPORT_PATH if exclude_rd else REPORT_PATH
    model_version = MODEL_VERSION + ("-no-rd" if exclude_rd else "")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "feature_names": feature_names,
        "classes": [-1, 0, 1],
        "class_names": CLASS_NAMES,
        "model_version": model_version,
        "threshold": selected_threshold,
        "max_detection_lag_bars": max_lag,
        "prediction_cooldown_bars": cooldown,
        "exclude_rd": exclude_rd,
    }, model_path)
    importances = dict(sorted(
        zip(feature_names, [int(value) for value in model.feature_importances_]),
        key=lambda item: item[1], reverse=True,
    ))
    test_events = event_frame(test)
    natural_lags = test_events["confirmation_lag_bars"].to_numpy(dtype=np.float64)
    label_manifest = json.loads(Path("manifests/reversal-label-definition.json").read_text(encoding="utf-8"))
    per_bar_validation = per_bar_metrics(validation["target"], validation_probabilities, selected_threshold)
    per_bar_test = per_bar_metrics(test["target"], test_probabilities, selected_threshold)
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "algorithm": "LightGBM multiclass direction-aware reversal detector",
        "timeframe": "1m",
        "classes": {"-1": "TURN_DOWN", "0": "NO_TURN", "1": "TURN_UP"},
        "probability_order": CLASS_NAMES,
        "exclude_rd": exclude_rd,
        "feature_names": feature_names,
        "num_features": len(feature_names),
        "split": {
            split: {"rows": int(len(datasets[split]["y"])), "events": int(datasets[split]["y"].sum())}
            for split in datasets
        },
        "selection": {
            "threshold": selected_threshold,
            "criterion": "maximum direction-aware event F1 on validation",
            "max_detection_lag_bars": max_lag,
            "prediction_cooldown_bars": cooldown,
            "validation_thresholds": threshold_results,
        },
        "event_metrics": {
            "validation_lightgbm": validation_metrics,
            "test_lightgbm": test_metrics,
            "validation_periodic": periodic_validation,
            "test_periodic": periodic_test,
        },
        "per_bar_metrics": {
            "validation_lightgbm": per_bar_validation,
            "test_lightgbm": per_bar_test,
        },
        "comparison_with_periodic": {
            "test_f1_gain": round(float(f1_gain), 6),
            "conclusion": comparison_conclusion,
        },
        "test_natural_confirmation_lag": {
            "mean_bars": round(float(natural_lags.mean()), 4),
            "median_bars": round(float(np.median(natural_lags)), 4),
            "p90_bars": round(float(np.percentile(natural_lags, 90)), 4),
        },
        "rd_recalculation_risk": "rd_value is recalculated in dataset v1; RD-based offline metrics do not prove online quality",
        "inference": {
            "path": "src/infer_reversal.py",
            "window_shape": [64, 6],
            "statuses": ["OK", "WARMUP", "STALE", "INVALID", "DUPLICATE"],
            "feature_parity_test": "tests/test_reversal_labels.py::test_reversal_online_offline_feature_parity",
            "boundary_test": "tests/test_reversal_inference.py",
        },
        "artifact": {"path": str(model_path.as_posix()), "sha256": sha256_file(model_path)},
        "labels": {"path": str(LABELS_PATH.as_posix()), "sha256": sha256_file(LABELS_PATH)},
        "top_15_features_by_split_importance": dict(list(importances.items())[:15]),
    }
    if not exclude_rd:
        manifest["event_metrics"]["validation_rd_divergence"] = rule_validation
        manifest["event_metrics"]["test_rd_divergence"] = rule_test
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    variant = "без rd_*" if exclude_rd else "с rd_*"
    rule_section = ""
    if rule_test is not None:
        rule_section = f"""
## 5. Направленный бейзлайн rd_value-дивергенции

| Сплит | Precision | Recall | F1 | Lag median / p90 |
|---|---:|---:|---:|---:|
| Validation | {rule_validation['precision']:.4f} | {rule_validation['recall']:.4f} | {rule_validation['f1']:.4f} | {format_lag(rule_validation)} |
| Test | {rule_test['precision']:.4f} | {rule_test['recall']:.4f} | {rule_test['f1']:.4f} | {format_lag(rule_test)} |
"""
    report = f"""# Детекция разворота тренда (reversal) на 1m — {variant}

## 1. Три канонических класса

- `-1` — `TURN_DOWN`: BUY_HOLD → SELL_HOLD;
- `0` — `NO_TURN`;
- `1` — `TURN_UP`: SELL_HOLD → BUY_HOLD.

LightGBM обучается как multiclass на `reversal_direction + 1`. Артефакт и инференс возвращают `event_probabilities` в порядке `TURN_DOWN / NO_TURN / TURN_UP`. Event matching проверяет совпадение направления.

## 2. Разметка

Генератор `src/labels/build_reversal_labels.py` использует deadband `max(0.0015, rolling_std_1m(30) * sqrt(10) * 0.8)` и минимум {reversal_cfg['min_state_bars']} баров состояния. Метка ставится на экстремум, а `label_available_timestamp` указывает подтверждение.

Неподтверждённый хвост после последнего подтверждённого разворота исключается через `label_valid=False`. Сегмент без подтверждённого разворота исключается полностью и автоматически не становится NO_TURN. `signal_barrier` не читается; разрывы и сутки не склеиваются.

Событий: **{label_manifest['stats']['events']:,}**; валидных строк: **{label_manifest['stats']['valid_rows']:,}**; доля: **{label_manifest['stats']['events_per_1000_valid_rows'] / 10:.3f}%**.

## 3. Временной сплит и признаки

Train ≤2026-10-20, validation 2026-10-21..23, test 2026-10-24..27.

| Сплит | Строк | События |
|---|---:|---:|
| Train (35%) | {len(train['y']):,} | {int(train['y'].sum()):,} |
| Validation | {len(validation['y']):,} | {int(validation['y'].sum()):,} |
| Test | {len(test['y']):,} | {int(test['y'].sum()):,} |

Модель: LightGBM multiclass, {len(feature_names)} признаков. RSI14 и SMA20 slope рассчитываются rolling-методами и имеют online/offline parity на окне [64][6].

## 4. Event-based оценка

Предсказание возникает при пересечении порога максимальной turn-вероятности снизу вверх; направление выбирается по большей из TURN_DOWN/TURN_UP. Cooldown {cooldown} баров, допустимый lag {max_lag} баров. Одно предсказание сопоставляется максимум одному событию того же инструмента и направления. Порог **{selected_threshold}** выбран по validation F1.

| Сплит | События | Предсказания | TP | FP | FN | Precision | Recall | F1 | Lag median / p90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | {validation_metrics['events']} | {validation_metrics['predictions']} | {validation_metrics['tp']} | {validation_metrics['fp']} | {validation_metrics['fn']} | {validation_metrics['precision']:.4f} | {validation_metrics['recall']:.4f} | {validation_metrics['f1']:.4f} | {format_lag(validation_metrics)} |
| Test | {test_metrics['events']} | {test_metrics['predictions']} | {test_metrics['tp']} | {test_metrics['fp']} | {test_metrics['fn']} | {test_metrics['precision']:.4f} | {test_metrics['recall']:.4f} | **{test_metrics['f1']:.4f}** | **{format_lag(test_metrics)}** |

Per-bar Macro F1 на test: **{per_bar_test['macro_f1']:.4f}**. Recall по направлениям: TURN_UP={test_metrics['by_direction']['bullish']['recall']:.4f}, TURN_DOWN={test_metrics['by_direction']['bearish']['recall']:.4f}.

Periodic_10 на test: Precision={periodic_test['precision']:.4f}, Recall={periodic_test['recall']:.4f}, F1={periodic_test['f1']:.4f}, lag median/p90={format_lag(periodic_test)}. Этот бейзлайн не имеет направления и служит верхним ориентиром частоты событий.

{rule_section}
## 6. Вывод

{comparison_conclusion}

Естественная задержка подтверждения на test: mean={manifest['test_natural_confirmation_lag']['mean_bars']}, median={manifest['test_natural_confirmation_lag']['median_bars']}, p90={manifest['test_natural_confirmation_lag']['p90_bars']} баров.

## 7. Важность признаков

{chr(10).join(f'- `{name}`: {value}' for name, value in list(importances.items())[:15])}

## 8. Риск rd_value

Заказчик подтвердил пересчёт `rd_value` в v1. Метрики с `rd_*` являются offline-исследованием и не доказывают онлайн-качество. Для проверки используется отдельный сопоставимый прогон `python -m src.train_reversal --exclude-rd` без всех `rd_*` и `reversal_rd_*` признаков. Результат: `reports/reversal-no-rd.md`.

## 9. Ограничения и артефакты

Результаты получены на одном месяце и зависят от cooldown и допустимого lag. Исторические бинарные сравнения сохранены в `reports/reversal-catboost.md` и `reports/reversal-model-comparison.md`; они не являются результатами новой трёхклассовой модели.

- Метки: `{LABELS_PATH.as_posix()}`
- Модель: `{model_path.as_posix()}`
- Манифест: `{manifest_path.as_posix()}`
- Инференс: `src/infer_reversal.py` (`python -m src.infer_reversal`), обработка READY/WARMUP/STALE/INVALID/DUPLICATE через `WindowValidator`
"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    if exclude_rd and REPORT_PATH.exists():
        with_rd_manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        with_rd_test = with_rd_manifest["event_metrics"]["test_lightgbm"]
        with_rd_macro = with_rd_manifest["per_bar_metrics"]["test_lightgbm"]["macro_f1"]
        rd_delta = test_metrics["f1"] - with_rd_test["f1"]
        main_report = REPORT_PATH.read_text(encoding="utf-8")
        marker = "## 10. Сопоставимый прогон без rd_*"
        main_report = main_report.split(marker)[0].rstrip()
        main_report += f"""

{marker}

Три класса, одинаковый временной сплит и protocol. В no-RD варианте исключены все `rd_*` / `reversal_rd_*`.

| Модель | Признаки | Precision test | Recall test | F1 test | Macro F1 test | Lag median / p90 |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM с RD | 44 | {with_rd_test['precision']:.4f} | {with_rd_test['recall']:.4f} | {with_rd_test['f1']:.4f} | {with_rd_macro:.4f} | {format_lag(with_rd_test)} |
| LightGBM без RD | 29 | {test_metrics['precision']:.4f} | {test_metrics['recall']:.4f} | {test_metrics['f1']:.4f} | {per_bar_test['macro_f1']:.4f} | {format_lag(test_metrics)} |

Изменение F1 без RD: **{rd_delta:+.4f}**. Это сопоставление характеризует offline-вклад RD и не подтверждает доступность корректного RD онлайн.

Полный результат: `reports/reversal-no-rd.md`; манифест: `manifests/reversal-model-no-rd-manifest.json`.
"""
        REPORT_PATH.write_text(main_report.rstrip() + "\n", encoding="utf-8")
    print(f"Порог: {selected_threshold}; test event F1={test_metrics['f1']:.4f}")
    print(f"Отчёт: {report_path}; модель: {model_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exclude-rd", action="store_true")
    args = parser.parse_args()
    run_reversal_training(exclude_rd=args.exclude_rd)


if __name__ == "__main__":
    main()
