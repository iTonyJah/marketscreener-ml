import hashlib
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np

from experiments.reversal.core import (
    HISTORY,
    REPORT_ROOT,
    RESULT_ROOT,
    TRAIN_END,
    VAL_END,
    build_context,
    iter_ohlcv,
    split_mask,
)
from experiments.reversal.run import (
    cusum_signals,
    divergence_signals,
    exhaustion_signals,
    hammer_signals,
    mean_reversion_signals,
    structure_signals,
)

CANDIDATES = [
    "hammer",
    "pivot_bos",
    "rsi_divergence",
    "rd_divergence",
    "range_2_volume_close",
    "vwap_z_2",
    "vwap_z_2_rsi",
    "cusum_4",
]
BASE_FEATURES = [
    "direction",
    "abs_prior_trend_10",
    "signed_ret_1",
    "signed_ret_3",
    "signed_ret_5",
    "signed_ret_10",
    "signed_ret_20",
    "body_pct",
    "upper_pct",
    "lower_pct",
    "oriented_close_pos",
    "range_atr",
    "volume_ratio20",
    "rsi14",
    "signed_rd_diff3",
    "signed_rd_diff5",
    "signed_rd_z20",
    "signed_vwap_z",
    "atr_pct",
    "signed_ema20_slope5",
]
FEATURE_NAMES = BASE_FEATURES + [f"candidate_{name}" for name in CANDIDATES]
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
MODEL_PATH = Path("artifacts/reversal-experiments/meta_5m.joblib")


def candidate_signals(df, ctx):
    signals = {}
    signals.update(hammer_signals(df, ctx))
    signals.update(structure_signals(df, ctx))
    signals.update(divergence_signals(df, ctx))
    signals.update(exhaustion_signals(df, ctx))
    signals.update(mean_reversion_signals(df, ctx))
    signals.update(cusum_signals(df, ctx))
    return {name: signals[name] for name in CANDIDATES}


def series_values(ctx, name, idx):
    return ctx[name].to_numpy(dtype=np.float64)[idx]


def safe_divide(numerator, denominator):
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=np.float64),
        where=denominator != 0,
    )


def file_examples(date, symbol, df, ctx, signals):
    if len(df) <= HISTORY + 2:
        return None
    idx = np.arange(HISTORY, len(df) - 2)
    contiguous = (ctx["timestamp"].to_numpy(dtype=np.int64)[idx + 2] - ctx["timestamp"].to_numpy(dtype=np.int64)[idx - HISTORY]) == (HISTORY + 2) * 300_000
    close = ctx["close"].to_numpy(dtype=np.float64)
    forward = close[idx + 2] / close[idx] - 1
    prior = series_values(ctx, "prior_ret10", idx)
    bull_flags = np.column_stack([signals[name][0][idx] for name in CANDIDATES])
    bear_flags = np.column_stack([signals[name][1][idx] for name in CANDIDATES])
    output = []
    for direction, trend, flags in (
        (1.0, prior <= -0.001, bull_flags),
        (-1.0, prior >= 0.001, bear_flags),
    ):
        union = flags.any(axis=1)
        selected_local = contiguous & trend & union & np.isfinite(forward)
        if not selected_local.any():
            continue
        selected = idx[selected_local]
        selected_flags = flags[selected_local]
        close_pos = series_values(ctx, "close_pos", selected)
        oriented_close_pos = close_pos if direction == 1 else 1 - close_pos
        ema = ctx["ema20"]
        ema_slope5 = ema / ema.shift(5) - 1
        columns = [
            np.full(len(selected), direction),
            np.abs(prior[selected_local]),
            direction * series_values(ctx, "ret1", selected),
            direction * series_values(ctx, "ret3", selected),
            direction * series_values(ctx, "ret5", selected),
            direction * series_values(ctx, "ret10", selected),
            direction * series_values(ctx, "ret20", selected),
            safe_divide(series_values(ctx, "body", selected), series_values(ctx, "range", selected)),
            safe_divide(series_values(ctx, "upper", selected), series_values(ctx, "range", selected)),
            safe_divide(series_values(ctx, "lower", selected), series_values(ctx, "range", selected)),
            oriented_close_pos,
            series_values(ctx, "range_atr", selected),
            series_values(ctx, "volume_ratio20", selected),
            series_values(ctx, "rsi14", selected),
            direction * series_values(ctx, "rd_diff3", selected),
            direction * series_values(ctx, "rd_diff5", selected),
            direction * series_values(ctx, "rd_z20", selected),
            direction * series_values(ctx, "vwap_z", selected),
            series_values(ctx, "atr14", selected) / close[selected],
            direction * ema_slope5.to_numpy(dtype=np.float64)[selected],
        ]
        x = np.column_stack([*columns, selected_flags]).astype(np.float32)
        signed_return = direction * forward[selected_local]
        y = (signed_return > 0.0005).astype(np.int8)
        finite = np.isfinite(x).all(axis=1)
        if not finite.any():
            continue
        output.append({
            "X": x[finite],
            "y": y[finite],
            "returns": signed_return[finite],
            "dates": np.full(int(finite.sum()), date),
            "symbols": np.full(int(finite.sum()), symbol),
            "directions": np.full(int(finite.sum()), direction),
            "candidate_flags": selected_flags[finite],
        })
    return output


def build_dataset():
    parts = []
    for file_no, (date, symbol, df) in enumerate(iter_ohlcv(5), 1):
        if len(df) < 65:
            continue
        ctx = build_context(df)
        signals = candidate_signals(df, ctx)
        parts.extend(file_examples(date, symbol, df, ctx, signals))
        if file_no % 1000 == 0:
            print(f"meta: processed={file_no}/5698", flush=True)
    if not parts:
        raise RuntimeError("No meta-labeling examples")
    return {
        key: np.concatenate([part[key] for part in parts], axis=0)
        for key in ("X", "y", "returns", "dates", "symbols", "directions", "candidate_flags")
    }


def event_metrics(y, returns, selected=None):
    if selected is None:
        selected = np.ones(len(y), dtype=bool)
    total = len(y)
    n = int(selected.sum())
    if not n:
        return {"n": 0, "coverage_pct": 0.0}
    chosen_returns = returns[selected]
    return {
        "n": n,
        "coverage_pct": round(100 * n / total, 3),
        "gt5_pct": round(100 * float(y[selected].mean()), 3),
        "reversal_pct": round(100 * float((chosen_returns > 0).mean()), 3),
        "gross_bp": round(1e4 * float(chosen_returns.mean()), 4),
        "net_2bp": round(1e4 * float(chosen_returns.mean()) - 2, 4),
        "median_bp": round(1e4 * float(np.median(chosen_returns)), 4),
        "sum_net_2bp": round(1e4 * float(chosen_returns.sum()) - 2 * n, 2),
    }


def threshold_metrics(dataset, probabilities, split):
    dates = dataset["dates"]
    selected_split = np.array([split_mask(date, split) for date in dates])
    y = dataset["y"][selected_split]
    returns = dataset["returns"][selected_split]
    probs = probabilities[selected_split]
    result = {"all_candidates": event_metrics(y, returns)}
    for threshold in THRESHOLDS:
        result[str(threshold)] = event_metrics(y, returns, probs >= threshold)
    return result


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_meta_report(results):
    lines = [
        "# Эксперимент 6: Meta-labeling фильтр разворотов",
        "",
        "## Гипотеза",
        "LightGBM может отфильтровать часть кандидатов на разворот и повысить частоту движения более 5 bp и доходность после условных издержек.",
        "",
        "## Протокол",
        "- Кандидаты: hammer, pivot BOS, RSI/rd divergence, ATR-volume exhaustion, VWAP z-score и CUSUM.",
        "- Бычьи и медвежьи примеры объединены; направленные признаки приведены к стороне предполагаемого разворота.",
        "- Target: доходность в направлении разворота через 2 бара 5m >5 bp.",
        "- Train: до 2026-10-20; validation: 2026-10-21..23; test: 2026-10-24..27.",
        "- Порог выбран по средней доходности validation после условных 2 bp при минимуме 200 отобранных событий.",
        "- Метрики являются событием-анализом с перекрывающимися сигналами, без портфельного исполнения.",
        "",
        "## Размеры данных",
        f"- Train: {results['dataset']['train']}",
        f"- Validation: {results['dataset']['validation']}",
        f"- Test: {results['dataset']['test']}",
        f"- Лучшая итерация: {results['model']['best_iteration']}",
        f"- Выбранный порог: **{results['model']['selected_threshold']}**",
        "",
        "## Метрики по порогам",
        "| Сплит | Порог | N | Покрытие, % | Доходность >5 bp, % | Разворот, % | Gross, bp | Net при 2 bp, bp |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "validation", "test"):
        for threshold, metrics in results["thresholds"][split].items():
            if not metrics.get("n"):
                continue
            lines.append(
                f"| {split} | {threshold} | {metrics['n']} | {metrics['coverage_pct']} | "
                f"{metrics['gt5_pct']} | {metrics['reversal_pct']} | {metrics['gross_bp']} | {metrics['net_2bp']} |"
            )
    selected = str(results["model"]["selected_threshold"])
    baseline = results["thresholds"]["test"]["all_candidates"]
    filtered = results["thresholds"]["test"][selected]
    lines.extend([
        "",
        "## Сравнение на test",
        f"- Все кандидаты: N={baseline['n']}, >5 bp={baseline['gt5_pct']}%, gross={baseline['gross_bp']} bp.",
        f"- После фильтра: N={filtered.get('n', 0)}, >5 bp={filtered.get('gt5_pct', 0)}%, gross={filtered.get('gross_bp', 0)} bp, net при 2 bp={filtered.get('net_2bp', 0)} bp.",
        "",
        "## Результат фильтра по типам кандидатов на test",
        "| Кандидат | N | >5 bp, % | Разворот, % | Gross, bp | Net при 2 bp, bp |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, metrics in results["test_by_candidate"].items():
        if metrics.get("n"):
            lines.append(f"| `{name}` | {metrics['n']} | {metrics['gt5_pct']} | {metrics['reversal_pct']} | {metrics['gross_bp']} | {metrics['net_2bp']} |")
    breakdown = results["breakdown"]
    lines.extend([
        "",
        "## Концентрация результата",
        f"- Квантили доходности test 5/25/50/75/95%: {list(breakdown['test_return_quantiles_bp'].values())} bp.",
        f"- Инструментов в отобранных событиях: {breakdown['test_symbol_concentration']['unique_symbols']}.",
        f"- Доля крупнейшего инструмента: {breakdown['test_symbol_concentration']['top_1_signal_pct']}%; топ-5: {breakdown['test_symbol_concentration']['top_5_signal_pct']}%.",
        "",
        "| Группа | N | >5 bp, % | Gross, bp | Net при 2 bp, bp |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, metrics in breakdown["test_by_day"].items():
        lines.append(f"| day {name} | {metrics['n']} | {metrics.get('gt5_pct', 0)} | {metrics.get('gross_bp', 0)} | {metrics.get('net_2bp', 0)} |")
    for name, metrics in breakdown["test_by_direction"].items():
        lines.append(f"| direction {name} | {metrics['n']} | {metrics.get('gt5_pct', 0)} | {metrics.get('gross_bp', 0)} | {metrics.get('net_2bp', 0)} |")
    lines.extend(["", "### Топ-10 инструментов по числу отобранных событий", "", "| Инструмент | N | >5 bp, % | Gross, bp |", "|---|---:|---:|---:|"])
    for name, metrics in list(breakdown["test_by_symbol"].items())[:10]:
        lines.append(f"| `{name}` | {metrics['n']} | {metrics['gt5_pct']} | {metrics['gross_bp']} |")
    lines.extend(["", "## Важность признаков", ""])
    for name, importance in results["model"]["top_features"].items():
        lines.append(f"- `{name}`: {importance}")
    lines.extend(["", "## Вывод", results["conclusion"], "", "## Риск пересчёта rd_value", "rd_value пересчитывается в v1. Meta-результат и важность RD-признаков являются offline-исследованием и не доказывают онлайн-эффект. Сопоставимый 1m-контроль без RD: reports/reversal-no-rd.md.", "", "## Ограничения", "Test уже использовался в предыдущих свечных исследованиях. Необходимы новый период, калибровка вероятностей и портфельный backtest с комиссиями, проскальзыванием и запретом перекрывающихся позиций.", ""])
    path = REPORT_ROOT / "06-meta.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run_meta_experiment():
    dataset = build_dataset()
    dates = dataset["dates"]
    train = np.array([split_mask(date, "train") for date in dates])
    validation = np.array([split_mask(date, "validation") for date in dates])
    test = np.array([split_mask(date, "test") for date in dates])
    X = dataset["X"]
    y = dataset["y"]
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=100,
        colsample_bytree=0.8,
        subsample=0.8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X[train], y[train],
        eval_set=[(X[validation], y[validation])],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    probabilities = model.predict_proba(X)[:, 1]
    thresholds = {
        split: threshold_metrics(dataset, probabilities, split)
        for split in ("train", "validation", "test")
    }
    eligible_thresholds = [
        threshold for threshold in THRESHOLDS
        if thresholds["validation"][str(threshold)].get("n", 0) >= 200
    ]
    selected_threshold = max(
        eligible_thresholds,
        key=lambda threshold: thresholds["validation"][str(threshold)]["net_2bp"],
    )
    selected_test = test & (probabilities >= selected_threshold)
    test_by_candidate = {}
    for index, name in enumerate(CANDIDATES):
        selected = selected_test & dataset["candidate_flags"][:, index].astype(bool)
        test_by_candidate[name] = event_metrics(y[test], dataset["returns"][test], selected[test])
    test_by_day = {}
    for day in sorted(np.unique(dates[test])):
        group = test & (dates == day)
        selected = selected_test & group
        test_by_day[str(day)] = event_metrics(y[group], dataset["returns"][group], selected[group])
    test_by_direction = {}
    for direction, name in ((1.0, "bullish"), (-1.0, "bearish")):
        group = test & (dataset["directions"] == direction)
        selected = selected_test & group
        test_by_direction[name] = event_metrics(y[group], dataset["returns"][group], selected[group])
    test_by_symbol = {}
    for symbol in sorted(np.unique(dataset["symbols"][test])):
        group = test & (dataset["symbols"] == symbol)
        selected = selected_test & group
        metrics = event_metrics(y[group], dataset["returns"][group], selected[group])
        if metrics["n"]:
            test_by_symbol[str(symbol)] = metrics
    test_by_symbol = dict(sorted(test_by_symbol.items(), key=lambda item: item[1]["n"], reverse=True))
    selected_returns = dataset["returns"][selected_test]
    sorted_symbol_n = sorted((metrics["n"] for metrics in test_by_symbol.values()), reverse=True)
    breakdown = {
        "test_by_day": test_by_day,
        "test_by_direction": test_by_direction,
        "test_by_symbol": test_by_symbol,
        "test_return_quantiles_bp": {
            str(percentile): round(1e4 * float(np.percentile(selected_returns, percentile)), 4)
            for percentile in (5, 25, 50, 75, 95)
        },
        "test_symbol_concentration": {
            "unique_symbols": len(test_by_symbol),
            "top_1_signal_pct": round(100 * sum(sorted_symbol_n[:1]) / len(selected_returns), 3),
            "top_5_signal_pct": round(100 * sum(sorted_symbol_n[:5]) / len(selected_returns), 3),
        },
    }
    baseline = thresholds["test"]["all_candidates"]
    filtered = thresholds["test"][str(selected_threshold)]
    if filtered.get("n", 0) >= 200 and filtered["gt5_pct"] > baseline["gt5_pct"] and filtered["net_2bp"] > 0:
        conclusion = "Фильтр улучшил частоту движений более 5 bp и показал положительную среднюю доходность после условных 2 bp на test. Результат требует подтверждения на новом периоде и в портфельном backtest."
    elif filtered.get("n", 0) >= 200 and filtered["gt5_pct"] > baseline["gt5_pct"]:
        conclusion = "Фильтр повысил частоту движений более 5 bp, но средняя доходность после условных 2 bp осталась отрицательной. Экономический эффект не подтверждён."
    else:
        conclusion = "Фильтр не показал достаточного улучшения на test. Гипотеза meta-labeling в текущей конфигурации не подтверждена."
    importances = dict(sorted(
        zip(FEATURE_NAMES, [int(value) for value in model.feature_importances_]),
        key=lambda item: item[1], reverse=True,
    ))
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,
        "feature_names": FEATURE_NAMES,
        "candidate_names": CANDIDATES,
        "selected_threshold": selected_threshold,
        "timeframe": "5m",
        "horizon_bars": 2,
    }, MODEL_PATH)
    results = {
        "dataset": {
            "total": int(len(y)),
            "train": int(train.sum()),
            "validation": int(validation.sum()),
            "test": int(test.sum()),
            "target_gt5_pct": round(100 * float(y.mean()), 3),
        },
        "model": {
            "algorithm": "LightGBM binary, class_weight=balanced",
            "best_iteration": int(model.best_iteration_ or model.n_estimators),
            "selected_threshold": selected_threshold,
            "feature_names": FEATURE_NAMES,
            "top_features": dict(list(importances.items())[:15]),
            "artifact": str(MODEL_PATH),
            "artifact_sha256": sha256_file(MODEL_PATH),
        },
        "thresholds": thresholds,
        "test_by_candidate": test_by_candidate,
        "breakdown": breakdown,
        "conclusion": conclusion,
    }
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    (RESULT_ROOT / "meta.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    report = write_meta_report(results)
    print(f"report={report}")
    print(json.dumps({
        "dataset": results["dataset"],
        "selected_threshold": selected_threshold,
        "validation_selected": thresholds["validation"][str(selected_threshold)],
        "test_baseline": baseline,
        "test_filtered": filtered,
        "test_by_candidate": test_by_candidate,
        "breakdown": breakdown,
        "top_features": results["model"]["top_features"],
        "conclusion": conclusion,
    }, ensure_ascii=False, indent=2))
    return results


if __name__ == "__main__":
    run_meta_experiment()
