import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import yaml
from catboost import CatBoostClassifier

from src.train_reversal import (
    ALL_FEATURES,
    CONFIG_PATH,
    build_datasets,
    evaluate_probabilities,
    format_lag,
    match_reversal_events,
    MODEL_PATH as LIGHTGBM_MODEL_PATH,
    per_bar_metrics,
    periodic_events,
    event_frame,
    sha256_file,
)

MODEL_PATH = Path("artifacts/reversal_catboost_1m.joblib")
MANIFEST_PATH = Path("manifests/reversal-catboost-model-manifest.json")
REPORT_PATH = Path("reports/reversal-catboost.md")
MODEL_VERSION = "0.1.0-reversal-catboost-1m"


def run_catboost_training() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    reversal_cfg = cfg["reversal"]
    max_lag = int(reversal_cfg["max_detection_lag_bars"])
    cooldown = int(reversal_cfg["prediction_cooldown_bars"])
    datasets = build_datasets(cfg)
    train = datasets["train"]
    validation = datasets["validation"]
    test = datasets["test"]

    model = CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.03,
        loss_function="Logloss",
        auto_class_weights="Balanced",
        random_seed=int(cfg["train"]["random_seed"]),
        thread_count=-1,
        od_type="Iter",
        od_wait=30,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(
        train["X"], train["y"],
        eval_set=(validation["X"], validation["y"]),
        use_best_model=True,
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
            f"CatBoost threshold={threshold:g}: val F1={metrics['f1']:.4f}, "
            f"P={metrics['precision']:.4f}, R={metrics['recall']:.4f}",
            flush=True,
        )
    selected_threshold = float(max(
        threshold_results,
        key=lambda value: (
            threshold_results[value]["f1"],
            threshold_results[value]["precision"],
        ),
    ))
    validation_metrics, _ = evaluate_probabilities(
        validation, validation_probabilities, selected_threshold, max_lag, cooldown
    )
    test_metrics, _ = evaluate_probabilities(
        test, test_probabilities, selected_threshold, max_lag, cooldown
    )

    lightgbm_bundle = joblib.load(LIGHTGBM_MODEL_PATH)
    lightgbm = lightgbm_bundle["model"]
    lightgbm_threshold = float(lightgbm_bundle["threshold"])
    lightgbm_validation, _ = evaluate_probabilities(
        validation,
        lightgbm.predict_proba(validation["X"])[:, 1],
        lightgbm_threshold,
        max_lag,
        cooldown,
    )
    lightgbm_test, _ = evaluate_probabilities(
        test,
        lightgbm.predict_proba(test["X"])[:, 1],
        lightgbm_threshold,
        max_lag,
        cooldown,
    )
    periodic_test, _ = match_reversal_events(
        event_frame(test), periodic_events(test, cooldown), max_lag
    )
    f1_gain = test_metrics["f1"] - periodic_test["f1"]
    lightgbm_gain = test_metrics["f1"] - lightgbm_test["f1"]
    if f1_gain > 0:
        conclusion = f"CatBoost превзошёл periodic_10 на {f1_gain:.4f} F1 и LightGBM на {lightgbm_gain:.4f} F1."
    else:
        conclusion = (
            f"CatBoost уступил periodic_10 на {abs(f1_gain):.4f} F1; "
            f"разница с LightGBM: {lightgbm_gain:+.4f} F1. "
            "Преимущество над тривиальным бейзлайном не подтверждено."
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
        zip(ALL_FEATURES, [float(value) for value in model.get_feature_importance()]),
        key=lambda item: item[1], reverse=True,
    ))
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": MODEL_VERSION,
        "algorithm": "CatBoost binary event detector",
        "catboost_version": __import__("catboost").__version__,
        "timeframe": "1m",
        "feature_names": ALL_FEATURES,
        "split": {
            split: {"rows": int(len(datasets[split]["y"])), "events": int(datasets[split]["y"].sum())}
            for split in datasets
        },
        "selection": {
            "threshold": selected_threshold,
            "criterion": "maximum event F1 on validation",
            "best_iteration": int(model.best_iteration_ if model.best_iteration_ is not None else model.tree_count_ - 1),
            "validation_thresholds": threshold_results,
        },
        "event_metrics": {
            "validation_catboost": validation_metrics,
            "test_catboost": test_metrics,
            "validation_lightgbm": lightgbm_validation,
            "test_lightgbm": lightgbm_test,
            "test_periodic": periodic_test,
        },
        "per_bar_metrics": {
            "validation_catboost": per_bar_metrics(validation["y"], validation_probabilities, selected_threshold),
            "test_catboost": per_bar_metrics(test["y"], test_probabilities, selected_threshold),
        },
        "comparison": {
            "test_f1_gain_over_periodic": round(float(f1_gain), 6),
            "test_f1_gain_over_lightgbm": round(float(lightgbm_gain), 6),
            "conclusion": conclusion,
        },
        "artifact": {"path": str(MODEL_PATH.as_posix()), "sha256": sha256_file(MODEL_PATH)},
        "top_15_features": dict(list(importances.items())[:15]),
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    report = f"""# Сравнение CatBoost с LightGBM для reversal 1m

## Протокол

Использованы те же разметка, 44 признака, train/validation/test, 35% train-подвыборка, cooldown {cooldown} и допустимый lag {max_lag}. Порог **{selected_threshold}** выбран по event F1 на validation. CatBoost: 300 итераций, depth=6, learning_rate=0,03, `auto_class_weights=Balanced`, ранняя остановка 30 итераций.

## Event-based результаты

| Модель | Сплит | События | Предсказания | TP | FP | FN | Precision | Recall | F1 | Lag median / p90 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CatBoost | Validation | {validation_metrics['events']} | {validation_metrics['predictions']} | {validation_metrics['tp']} | {validation_metrics['fp']} | {validation_metrics['fn']} | {validation_metrics['precision']:.4f} | {validation_metrics['recall']:.4f} | {validation_metrics['f1']:.4f} | {format_lag(validation_metrics)} |
| CatBoost | Test | {test_metrics['events']} | {test_metrics['predictions']} | {test_metrics['tp']} | {test_metrics['fp']} | {test_metrics['fn']} | {test_metrics['precision']:.4f} | {test_metrics['recall']:.4f} | **{test_metrics['f1']:.4f}** | **{format_lag(test_metrics)}** |
| LightGBM | Validation | {lightgbm_validation['events']} | {lightgbm_validation['predictions']} | {lightgbm_validation['tp']} | {lightgbm_validation['fp']} | {lightgbm_validation['fn']} | {lightgbm_validation['precision']:.4f} | {lightgbm_validation['recall']:.4f} | {lightgbm_validation['f1']:.4f} | {format_lag(lightgbm_validation)} |
| LightGBM | Test | {lightgbm_test['events']} | {lightgbm_test['predictions']} | {lightgbm_test['tp']} | {lightgbm_test['fp']} | {lightgbm_test['fn']} | {lightgbm_test['precision']:.4f} | {lightgbm_test['recall']:.4f} | {lightgbm_test['f1']:.4f} | {format_lag(lightgbm_test)} |
| periodic_10 | Test | {periodic_test['events']} | {periodic_test['predictions']} | {periodic_test['tp']} | {periodic_test['fp']} | {periodic_test['fn']} | {periodic_test['precision']:.4f} | {periodic_test['recall']:.4f} | {periodic_test['f1']:.4f} | {format_lag(periodic_test)} |

Per-bar CatBoost на test: Precision={manifest['per_bar_metrics']['test_catboost']['precision']:.4f}, Recall={manifest['per_bar_metrics']['test_catboost']['recall']:.4f}, F1={manifest['per_bar_metrics']['test_catboost']['f1']:.4f}.

## Вывод

{conclusion}

## Важность признаков CatBoost

{chr(10).join(f'- `{name}`: {value:.4f}' for name, value in list(importances.items())[:15])}

## Артефакты

- Модель: `{MODEL_PATH.as_posix()}`
- Манифест: `manifests/reversal-catboost-model-manifest.json`
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(conclusion)
    print(f"Отчёт: {REPORT_PATH}; модель: {MODEL_PATH}")


if __name__ == "__main__":
    run_catboost_training()
