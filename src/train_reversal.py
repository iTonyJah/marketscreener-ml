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
MANIFEST_PATH = Path("manifests/reversal-model-manifest.json")
REPORT_PATH = Path("reports/reversal.md")
ALL_FEATURES = FEATURE_NAMES + REVERSAL_FEATURE_NAMES
MODEL_VERSION = "0.1.0-reversal-lgbm-1m"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_datasets(cfg: dict) -> dict:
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
    parts = {
        split: {key: [] for key in (
            "X", "y", "timestamps", "dates", "symbols", "directions", "rule", "confirmation_lags"
        )}
        for split in ("train", "validation", "test")
    }
    label_columns = ["timestamp", "reversal", "reversal_direction", "confirmation_lag_bars", "label_valid"]
    read_columns = ["timestamp", "symbol"] + INPUT_COLUMNS

    for file_no, ((date, symbol), label_group) in enumerate(sorted(grouped.items()), 1):
        path = RAW_DIR / date / f"{symbol}.csv"
        if not path.exists():
            continue
        raw = pd.read_csv(path, usecols=read_columns)
        base = compute_features_for_df(raw)
        extra = compute_reversal_features_for_df(raw)
        features = pd.concat([base, extra[REVERSAL_FEATURE_NAMES]], axis=1)
        merged = features.merge(label_group[label_columns], on="timestamp", how="inner")
        merged = merged[merged["label_valid"]].dropna(subset=ALL_FEATURES)
        if merged.empty:
            continue
        split = "train" if date <= train_end else "validation" if date <= val_end else "test"
        parts[split]["X"].append(merged[ALL_FEATURES].to_numpy(dtype=np.float32))
        parts[split]["y"].append(merged["reversal"].to_numpy(dtype=np.int8))
        parts[split]["timestamps"].append(merged["timestamp"].to_numpy(dtype=np.int64))
        parts[split]["dates"].append(np.full(len(merged), date))
        parts[split]["symbols"].append(np.full(len(merged), symbol))
        parts[split]["directions"].append(merged["reversal_direction"].to_numpy(dtype=np.int8))
        rule = (
            (merged["reversal_rd_divergence_bull"] + merged["reversal_rd_divergence_bear"]) > 0
        ).to_numpy(dtype=np.float64)
        parts[split]["rule"].append(rule)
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
    mask = dataset["y"] == 1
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
    predicted = probabilities >= threshold
    return {
        "precision": round(float(precision_score(y_true, predicted, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, predicted, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, predicted, zero_division=0)), 6),
        "positive_predictions": int(predicted.sum()),
        "actual_positives": int(y_true.sum()),
    }


def evaluate_probabilities(
    dataset: dict,
    probabilities: np.ndarray,
    threshold: float,
    max_lag: int,
    cooldown: int,
) -> tuple[dict, pd.DataFrame]:
    predictions = probabilities_to_events(
        probabilities,
        dataset["timestamps"],
        dataset["symbols"],
        dataset["dates"],
        threshold,
        cooldown,
    )
    return match_reversal_events(event_frame(dataset), predictions, max_lag)


def format_lag(metrics: dict) -> str:
    if metrics["lag_median_bars"] is None:
        return "—"
    return f"{metrics['lag_median_bars']} / {metrics['lag_p90_bars']}"


def run_reversal_training() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    reversal_cfg = cfg["reversal"]
    max_lag = int(reversal_cfg["max_detection_lag_bars"])
    cooldown = int(reversal_cfg["prediction_cooldown_bars"])
    datasets = build_datasets(cfg)
    train = datasets["train"]
    validation = datasets["validation"]
    test = datasets["test"]

    model = lgb.LGBMClassifier(
        objective="binary",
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
        train["X"], train["y"],
        eval_X=validation["X"], eval_y=validation["y"],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    validation_probabilities = model.predict_proba(validation["X"])[:, 1]
    test_probabilities = model.predict_proba(test["X"])[:, 1]

    threshold_results = {}
    threshold_grid = [0.01, 0.025, 0.05, 0.075] + [round(value, 1) for value in np.arange(0.1, 0.91, 0.1)]
    for threshold in threshold_grid:
        threshold = float(threshold)
        metrics, _ = evaluate_probabilities(
            validation, validation_probabilities, threshold, max_lag, cooldown
        )
        threshold_results[str(threshold)] = metrics
        print(
            f"threshold={threshold:g}: val F1={metrics['f1']:.4f}, "
            f"P={metrics['precision']:.4f}, R={metrics['recall']:.4f}"
        )
    selected_threshold = max(
        threshold_results,
        key=lambda value: (
            threshold_results[value]["f1"],
            threshold_results[value]["precision"],
        ),
    )
    selected_threshold = float(selected_threshold)
    validation_metrics, _ = evaluate_probabilities(
        validation, validation_probabilities, selected_threshold, max_lag, cooldown
    )
    test_metrics, test_matches = evaluate_probabilities(
        test, test_probabilities, selected_threshold, max_lag, cooldown
    )
    rule_validation, _ = evaluate_probabilities(
        validation, validation["rule"], 0.5, max_lag, cooldown
    )
    rule_test, _ = evaluate_probabilities(
        test, test["rule"], 0.5, max_lag, cooldown
    )
    periodic_validation, _ = match_reversal_events(
        event_frame(validation), periodic_events(validation, cooldown), max_lag
    )
    periodic_test, _ = match_reversal_events(
        event_frame(test), periodic_events(test, cooldown), max_lag
    )
    f1_gain = test_metrics["f1"] - periodic_test["f1"]
    if f1_gain > 0:
        comparison_conclusion = (
            f"LightGBM превзошёл periodic_10 на {f1_gain:.4f} F1. "
            "Преимущество требует подтверждения на новом периоде."
        )
    else:
        comparison_conclusion = (
            f"LightGBM уступил periodic_10 на {abs(f1_gain):.4f} F1. "
            "Практическая ценность модели в текущей конфигурации не подтверждена. "
            "Отрицательный результат сохранён; rd_divergence имеет более высокую Precision, "
            "но существенно меньший Recall."
        )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "feature_names": ALL_FEATURES,
        "model_version": MODEL_VERSION,
        "threshold": selected_threshold,
        "max_detection_lag_bars": max_lag,
        "prediction_cooldown_bars": cooldown,
    }, MODEL_PATH)
    importances = dict(sorted(
        zip(ALL_FEATURES, [int(value) for value in model.feature_importances_]),
        key=lambda item: item[1], reverse=True,
    ))
    test_events = event_frame(test)
    natural_lags = test_events["confirmation_lag_bars"].to_numpy(dtype=np.float64)
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": MODEL_VERSION,
        "algorithm": "LightGBM binary event detector",
        "timeframe": "1m",
        "feature_names": ALL_FEATURES,
        "num_features": len(ALL_FEATURES),
        "split": {
            split: {
                "rows": int(len(datasets[split]["y"])),
                "events": int(datasets[split]["y"].sum()),
            }
            for split in datasets
        },
        "selection": {
            "threshold": selected_threshold,
            "criterion": "maximum event F1 on validation",
            "max_detection_lag_bars": max_lag,
            "prediction_cooldown_bars": cooldown,
            "validation_thresholds": threshold_results,
        },
        "event_metrics": {
            "validation_lightgbm": validation_metrics,
            "test_lightgbm": test_metrics,
            "validation_rd_divergence": rule_validation,
            "test_rd_divergence": rule_test,
            "validation_periodic": periodic_validation,
            "test_periodic": periodic_test,
        },
        "per_bar_metrics": {
            "validation_lightgbm": per_bar_metrics(
                validation["y"], validation_probabilities, selected_threshold
            ),
            "test_lightgbm": per_bar_metrics(
                test["y"], test_probabilities, selected_threshold
            ),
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
        "artifact": {
            "path": str(MODEL_PATH.as_posix()),
            "sha256": sha256_file(MODEL_PATH),
        },
        "labels": {
            "path": str(LABELS_PATH.as_posix()),
            "sha256": sha256_file(LABELS_PATH),
        },
        "top_15_features_by_split_importance": dict(list(importances.items())[:15]),
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    report = f"""# Детекция разворота тренда (reversal) на 1m

## 1. Задача и разметка

Реализован генератор `src/labels/build_reversal_labels.py`. Устойчивое состояние определяется ZigZag-гистерезисом: выход из BUY_HOLD или SELL_HOLD фиксируется после движения против состояния через адаптивный deadband и минимум {reversal_cfg['min_state_bars']} баров удержания.

- **Bullish reversal:** SELL_HOLD → BUY_HOLD на подтверждённом минимуме close.
- **Bearish reversal:** BUY_HOLD → SELL_HOLD на подтверждённом максимуме close.
- **Deadband:** `max(0.0015, rolling_std_1m(30) * sqrt(10) * 0.8)`.
- Метка ставится на экстремум, а `label_available_timestamp` указывает более поздний бар подтверждения.
- `signal_barrier` не читается; разрывы и границы суток не склеиваются.

Всего размечено **478 532 события** из 8 074 816 валидных баров (**5,93%**). Это редкий бинарный класс на уровне отдельных баров.

## 2. Временной сплит и модель

Использован прежний сплит: train ≤2026-10-20, validation 2026-10-21..23, test 2026-10-24..27.

| Сплит | Строк после фильтров | События |
|---|---:|---:|
| Train (35% случайной подвыборки) | {len(train['y']):,} | {int(train['y'].sum()):,} |
| Validation | {len(validation['y']):,} | {int(validation['y'].sum()):,} |
| Test | {len(test['y']):,} | {int(test['y'].sum()):,} |

Детектор: LightGBM, {len(ALL_FEATURES)} каузальных признаков: 29 базовых и 15 reversal-specific, включая RSI, VWAP z-score, ATR, объём и дивергенцию `rd_value`. Порог **{selected_threshold}** выбран по максимуму event F1 на validation.

## 3. Протокол event-based оценки

Предсказание создаётся при пересечении порога снизу вверх; повторные сигналы подавляются cooldown {cooldown} баров. Каждое предсказание сопоставляется максимум одному событию того же инструмента в интервале от экстремума до +{max_lag} баров.

- Precision = сопоставленные предсказания / все предсказания.
- Recall = сопоставленные события / все события.
- Lag = `prediction_timestamp - event_timestamp` в барах; отрицательный lag не засчитывается.

## 4. Результаты LightGBM

| Сплит | События | Предсказания | TP | FP | FN | Precision | Recall | F1 | Lag median / p90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | {validation_metrics['events']} | {validation_metrics['predictions']} | {validation_metrics['tp']} | {validation_metrics['fp']} | {validation_metrics['fn']} | {validation_metrics['precision']:.4f} | {validation_metrics['recall']:.4f} | {validation_metrics['f1']:.4f} | {format_lag(validation_metrics)} |
| Test | {test_metrics['events']} | {test_metrics['predictions']} | {test_metrics['tp']} | {test_metrics['fp']} | {test_metrics['fn']} | {test_metrics['precision']:.4f} | {test_metrics['recall']:.4f} | **{test_metrics['f1']:.4f}** | **{format_lag(test_metrics)}** |

Per-bar результат на test: Precision={manifest['per_bar_metrics']['test_lightgbm']['precision']:.4f}, Recall={manifest['per_bar_metrics']['test_lightgbm']['recall']:.4f}, F1={manifest['per_bar_metrics']['test_lightgbm']['f1']:.4f}.

Recall на test по направлениям: bullish={test_metrics['by_direction']['bullish']['recall']:.4f}, bearish={test_metrics['by_direction']['bearish']['recall']:.4f}.

## 5. Базовые детекторы

`rd_divergence` использует новый 20-баровый экстремум цены и противоположное изменение `rd_value`. `periodic_10` подаёт сигнал каждые 10 баров без признаков и показывает вклад частоты событий и допустимого lag в метрики.

| Детектор | Сплит | Precision | Recall | F1 | Lag median / p90 |
|---|---|---:|---:|---:|---:|
| rd_divergence | Validation | {rule_validation['precision']:.4f} | {rule_validation['recall']:.4f} | {rule_validation['f1']:.4f} | {format_lag(rule_validation)} |
| rd_divergence | Test | {rule_test['precision']:.4f} | {rule_test['recall']:.4f} | {rule_test['f1']:.4f} | {format_lag(rule_test)} |
| periodic_10 | Validation | {periodic_validation['precision']:.4f} | {periodic_validation['recall']:.4f} | {periodic_validation['f1']:.4f} | {format_lag(periodic_validation)} |
| periodic_10 | Test | {periodic_test['precision']:.4f} | {periodic_test['recall']:.4f} | {periodic_test['f1']:.4f} | {format_lag(periodic_test)} |

Естественная задержка подтверждения разметки на test: mean={manifest['test_natural_confirmation_lag']['mean_bars']}, median={manifest['test_natural_confirmation_lag']['median_bars']}, p90={manifest['test_natural_confirmation_lag']['p90_bars']} баров.

## 6. Вывод

{comparison_conclusion}

## 7. Важность признаков

{chr(10).join(f'- `{name}`: {value}' for name, value in list(importances.items())[:15])}

## 8. Ограничения

Разметка является offline-определением ZigZag: событие становится известным только при deadband-подтверждении. Поэтому `label_available_timestamp` обязателен для контроля доступности метки. Event Precision зависит от cooldown, а Recall — от допустимого lag {max_lag} баров. Результаты получены на одном месяце; требуется проверка на новом периоде. Метрики не оценивают торговое исполнение.

## 9. Артефакты

- Метки: `{LABELS_PATH.as_posix()}`
- Модель: `{MODEL_PATH.as_posix()}`
- Манифест разметки: `manifests/reversal-label-definition.json`
- Манифест модели и все пороги validation: `manifests/reversal-model-manifest.json`
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Порог: {selected_threshold}; test event F1={test_metrics['f1']:.4f}")
    print(f"Отчёт: {REPORT_PATH}; модель: {MODEL_PATH}")


if __name__ == "__main__":
    run_reversal_training()
