import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import yaml
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.train_reversal import (
    ALL_FEATURES,
    CONFIG_PATH,
    MODEL_PATH as LIGHTGBM_PATH,
    build_datasets,
    evaluate_probabilities,
    event_frame,
    format_lag,
    match_reversal_events,
    per_bar_metrics,
    periodic_events,
    sha256_file,
)

ARTIFACT_DIR = Path("artifacts/reversal-comparison")
MANIFEST_PATH = Path("manifests/reversal-model-comparison.json")
REPORT_PATH = Path("reports/reversal-model-comparison.md")
CATBOOST_PATH = Path("artifacts/reversal_catboost_1m.joblib")
THRESHOLD_GRID = [0.01, 0.025, 0.05, 0.075] + [round(value, 1) for value in np.arange(0.1, 0.91, 0.1)]


def predict_both(model, validation, test):
    return (
        model.predict_proba(validation["X"])[:, 1],
        model.predict_proba(test["X"])[:, 1],
    )


def train_new_models(datasets, seed):
    train = datasets["train"]
    validation = datasets["validation"]
    test = datasets["test"]
    positive = int(train["y"].sum())
    scale_pos_weight = (len(train["y"]) - positive) / positive
    models = {}

    print("Обучение XGBoost", flush=True)
    xgboost = XGBClassifier(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        early_stopping_rounds=30,
        n_jobs=-1,
        random_state=seed,
    )
    xgboost.fit(
        train["X"], train["y"],
        eval_set=[(validation["X"], validation["y"])],
        verbose=False,
    )
    models["xgboost"] = {
        "model": xgboost,
        "probabilities": predict_both(xgboost, validation, test),
        "params": "500 trees, depth=6, lr=0.03, scale_pos_weight",
    }

    print("Обучение ExtraTrees", flush=True)
    extra_trees = ExtraTreesClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=50,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )
    extra_trees.fit(train["X"], train["y"])
    models["extra_trees"] = {
        "model": extra_trees,
        "probabilities": predict_both(extra_trees, validation, test),
        "params": "200 trees, depth=12, min_samples_leaf=50",
    }

    print("Обучение SGD logistic regression", flush=True)
    logistic = make_pipeline(
        StandardScaler(),
        SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=1e-5,
            class_weight="balanced",
            max_iter=1000,
            tol=1e-4,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            average=True,
            random_state=seed,
        ),
    )
    logistic.fit(train["X"], train["y"])
    models["sgd_logistic"] = {
        "model": logistic,
        "probabilities": predict_both(logistic, validation, test),
        "params": "StandardScaler + SGD log_loss, alpha=1e-5, average=True",
    }

    print("Обучение candidate CatBoost с hard negatives", flush=True)
    train_candidates = train["rule"] > 0
    validation_candidates = validation["rule"] > 0
    test_candidates = test["rule"] > 0
    candidate_model = CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.03,
        loss_function="Logloss",
        auto_class_weights="Balanced",
        random_seed=seed,
        thread_count=-1,
        od_type="Iter",
        od_wait=30,
        allow_writing_files=False,
        verbose=False,
    )
    candidate_model.fit(
        train["X"][train_candidates], train["y"][train_candidates],
        eval_set=(validation["X"][validation_candidates], validation["y"][validation_candidates]),
        use_best_model=True,
    )
    validation_probabilities = np.zeros(len(validation["y"]), dtype=np.float64)
    test_probabilities = np.zeros(len(test["y"]), dtype=np.float64)
    validation_probabilities[validation_candidates] = candidate_model.predict_proba(
        validation["X"][validation_candidates]
    )[:, 1]
    test_probabilities[test_candidates] = candidate_model.predict_proba(
        test["X"][test_candidates]
    )[:, 1]
    models["candidate_catboost"] = {
        "model": candidate_model,
        "probabilities": (validation_probabilities, test_probabilities),
        "params": "rd_divergence candidates only; false divergences are hard negatives",
        "candidate_stats": {
            "train_candidates": int(train_candidates.sum()),
            "train_positive": int(train["y"][train_candidates].sum()),
            "validation_candidates": int(validation_candidates.sum()),
            "test_candidates": int(test_candidates.sum()),
        },
    }
    return models


def select_threshold(dataset, probabilities, max_lag, cooldown):
    results = {}
    for threshold in THRESHOLD_GRID:
        metrics, _ = evaluate_probabilities(
            dataset, probabilities, float(threshold), max_lag, cooldown
        )
        results[str(float(threshold))] = metrics
    selected = float(max(
        results,
        key=lambda value: (results[value]["f1"], results[value]["precision"]),
    ))
    return selected, results


def main():
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    seed = int(cfg["train"]["random_seed"])
    reversal_cfg = cfg["reversal"]
    max_lag = int(reversal_cfg["max_detection_lag_bars"])
    cooldown = int(reversal_cfg["prediction_cooldown_bars"])
    datasets = build_datasets(cfg)
    validation = datasets["validation"]
    test = datasets["test"]

    models = {}
    for name, path in (("lightgbm", LIGHTGBM_PATH), ("catboost", CATBOOST_PATH)):
        bundle = joblib.load(path)
        model = bundle["model"]
        models[name] = {
            "model": model,
            "probabilities": predict_both(model, validation, test),
            "params": "existing artifact",
            "fixed_threshold": float(bundle["threshold"]),
        }
    models.update(train_new_models(datasets, seed))

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    model_results = {}
    for name, item in models.items():
        validation_probabilities, test_probabilities = item["probabilities"]
        if "fixed_threshold" in item:
            threshold = item["fixed_threshold"]
            threshold_results = None
        else:
            threshold, threshold_results = select_threshold(
                validation, validation_probabilities, max_lag, cooldown
            )
        validation_metrics, _ = evaluate_probabilities(
            validation, validation_probabilities, threshold, max_lag, cooldown
        )
        test_metrics, _ = evaluate_probabilities(
            test, test_probabilities, threshold, max_lag, cooldown
        )
        artifact_path = ARTIFACT_DIR / f"{name}.joblib"
        joblib.dump({
            "model": item["model"],
            "feature_names": ALL_FEATURES,
            "threshold": threshold,
            "max_detection_lag_bars": max_lag,
            "prediction_cooldown_bars": cooldown,
        }, artifact_path)
        model_results[name] = {
            "params": item["params"],
            "threshold": threshold,
            "validation": validation_metrics,
            "test": test_metrics,
            "test_per_bar": per_bar_metrics(test["y"], test_probabilities, threshold),
            "validation_thresholds": threshold_results,
            "artifact": str(artifact_path.as_posix()),
            "artifact_sha256": sha256_file(artifact_path),
        }
        if "candidate_stats" in item:
            model_results[name]["candidate_stats"] = item["candidate_stats"]
        print(
            f"{name}: threshold={threshold:g}, test F1={test_metrics['f1']:.4f}, "
            f"P={test_metrics['precision']:.4f}, R={test_metrics['recall']:.4f}",
            flush=True,
        )

    rd_validation, _ = evaluate_probabilities(validation, validation["rule"], 0.5, max_lag, cooldown)
    rd_test, _ = evaluate_probabilities(test, test["rule"], 0.5, max_lag, cooldown)
    periodic_validation, _ = match_reversal_events(
        event_frame(validation), periodic_events(validation, cooldown), max_lag
    )
    periodic_test, _ = match_reversal_events(
        event_frame(test), periodic_events(test, cooldown), max_lag
    )
    best_name = max(
        model_results,
        key=lambda name: (
            model_results[name]["validation"]["f1"],
            model_results[name]["validation"]["precision"],
        ),
    )
    best_f1 = model_results[best_name]["test"]["f1"]
    best_gain = best_f1 - periodic_test["f1"]
    if best_gain > 0:
        conclusion = f"Выбранная по validation модель {best_name} превзошла periodic_10 на test на {best_gain:.4f} F1."
    else:
        conclusion = (
            f"Выбранная по validation модель {best_name} уступила periodic_10 на test на {abs(best_gain):.4f} F1. "
            "Преимущество обученной модели над тривиальным бейзлайном не подтверждено."
        )

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "timeframe": "1m",
            "features": ALL_FEATURES,
            "max_detection_lag_bars": max_lag,
            "prediction_cooldown_bars": cooldown,
            "threshold_selection": "event F1 on validation",
            "model_selection": "event F1 on validation",
        },
        "models": model_results,
        "baselines": {
            "rd_divergence": {"validation": rd_validation, "test": rd_test},
            "periodic_10": {"validation": periodic_validation, "test": periodic_test},
        },
        "comparison": {
            "best_model_by_validation_f1": best_name,
            "best_f1_gain_over_periodic": round(float(best_gain), 6),
            "conclusion": conclusion,
        },
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Сравнение алгоритмов детекции reversal 1m",
        "",
        "## Протокол",
        "Все модели используют один набор из 44 признаков и прежний временной сплит. Для новых моделей порог выбран по event F1 на validation. Cooldown 10 баров, допустимый lag 10 баров. Предсказания и события сопоставляются one-to-one.",
        "",
        "## Event-based результаты на validation",
        "| Модель | Порог | Precision | Recall | F1 | Lag median / p90 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, result in model_results.items():
        m = result["validation"]
        lines.append(f"| {name} | {result['threshold']} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {format_lag(m)} |")
    lines.extend([
        f"| rd_divergence | — | {rd_validation['precision']:.4f} | {rd_validation['recall']:.4f} | {rd_validation['f1']:.4f} | {format_lag(rd_validation)} |",
        f"| periodic_10 | — | {periodic_validation['precision']:.4f} | {periodic_validation['recall']:.4f} | {periodic_validation['f1']:.4f} | {format_lag(periodic_validation)} |",
        "",
        "## Event-based результаты на test",
        "| Модель | Предсказания | TP | FP | FN | Precision | Recall | F1 | Lag median / p90 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, result in model_results.items():
        m = result["test"]
        lines.append(
            f"| {name} | {m['predictions']} | {m['tp']} | {m['fp']} | {m['fn']} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | **{m['f1']:.4f}** | {format_lag(m)} |"
        )
    for name, m in (("rd_divergence", rd_test), ("periodic_10", periodic_test)):
        lines.append(
            f"| {name} | {m['predictions']} | {m['tp']} | {m['fp']} | {m['fn']} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | **{m['f1']:.4f}** | {format_lag(m)} |"
        )
    candidate_stats = model_results["candidate_catboost"]["candidate_stats"]
    lines.extend([
        "",
        "## Candidate CatBoost",
        f"Кандидаты train: {candidate_stats['train_candidates']}, положительные: {candidate_stats['train_positive']}. Кандидаты test: {candidate_stats['test_candidates']}. Ложные дивергенции использованы как hard negatives; остальным барам присвоена нулевая вероятность.",
        "",
        "## Вывод",
        conclusion,
        "",
        "## Per-bar метрики на test",
        "| Модель | Precision | Recall | F1 |",
        "|---|---:|---:|---:|",
    ])
    for name, result in model_results.items():
        m = result["test_per_bar"]
        lines.append(f"| {name} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |")
    lines.extend([
        "",
        "## Ограничения",
        "Сравнение проведено на одном месяце, test уже использовался в предыдущих экспериментах. Различия между моделями требуют подтверждения на новом периоде. Event-метрики зависят от cooldown и допустимого lag.",
        "",
        "## Артефакты",
        "Модели: `artifacts/reversal-comparison/`. Полный манифест с порогами validation и SHA256: `manifests/reversal-model-comparison.json`.",
        "",
    ])
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(conclusion)
    print(f"Отчёт: {REPORT_PATH}")


if __name__ == "__main__":
    main()
