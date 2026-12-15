import argparse
import json

import numpy as np
import pandas as pd

from experiments.reversal.core import (
    StudyEvaluator,
    build_context,
    iter_ohlcv,
    save_results,
    write_event_report,
)


def masks(bullish, bearish):
    return (
        pd.Series(bullish).fillna(False).to_numpy(dtype=bool),
        pd.Series(bearish).fillna(False).to_numpy(dtype=bool),
    )


def hammer_signals(df: pd.DataFrame, ctx: dict) -> dict:
    shape = (
        (ctx["range"] > 0)
        & (ctx["body"] <= 0.30 * ctx["range"])
        & (ctx["upper"] >= 0.50 * ctx["range"])
        & (ctx["lower"] <= 0.10 * ctx["range"])
        & (ctx["upper"] >= 2 * ctx["body"])
    )
    return {"hammer": masks(shape, shape)}


def structure_signals(df: pd.DataFrame, ctx: dict) -> dict:
    h = ctx["high"]
    low = ctx["low"]
    c = ctx["close"]
    pivot_high = (
        (h > h.shift(1)) & (h > h.shift(2))
        & (h > h.shift(-1)) & (h > h.shift(-2))
    )
    pivot_low = (
        (low < low.shift(1)) & (low < low.shift(2))
        & (low < low.shift(-1)) & (low < low.shift(-2))
    )
    confirmed_high = h.where(pivot_high).ffill().shift(2)
    confirmed_low = low.where(pivot_low).ffill().shift(2)
    donchian_high10 = h.shift(1).rolling(10).max()
    donchian_low10 = low.shift(1).rolling(10).min()
    donchian_high20 = h.shift(1).rolling(20).max()
    donchian_low20 = low.shift(1).rolling(20).min()
    return {
        "pivot_bos": masks(c > confirmed_high, c < confirmed_low),
        "donchian_10": masks(c > donchian_high10, c < donchian_low10),
        "donchian_20": masks(c > donchian_high20, c < donchian_low20),
    }


def divergence_signals(df: pd.DataFrame, ctx: dict) -> dict:
    low = ctx["low"].to_numpy(dtype=np.float64)
    high = ctx["high"].to_numpy(dtype=np.float64)
    rsi_values = ctx["rsi14"].to_numpy(dtype=np.float64)
    rd = ctx["rd"].to_numpy(dtype=np.float64)
    rsi_bull = np.zeros(len(df), dtype=bool)
    rsi_bear = np.zeros(len(df), dtype=bool)
    rd_bull = np.zeros(len(df), dtype=bool)
    rd_bear = np.zeros(len(df), dtype=bool)
    for t in range(20, len(df)):
        previous_low = t - 20 + int(np.argmin(low[t - 20:t]))
        previous_high = t - 20 + int(np.argmax(high[t - 20:t]))
        if low[t] < low[previous_low]:
            rsi_bull[t] = rsi_values[t] > rsi_values[previous_low]
            rd_bull[t] = rd[t] > rd[previous_low]
        if high[t] > high[previous_high]:
            rsi_bear[t] = rsi_values[t] < rsi_values[previous_high]
            rd_bear[t] = rd[t] < rd[previous_high]
    return {
        "rsi_divergence": (rsi_bull, rsi_bear),
        "rd_divergence": (rd_bull, rd_bear),
        "both_divergence": (rsi_bull & rd_bull, rsi_bear & rd_bear),
    }


def exhaustion_signals(df: pd.DataFrame, ctx: dict) -> dict:
    bull_close = ctx["close_pos"] >= 0.6
    bear_close = ctx["close_pos"] <= 0.4
    high_volume = ctx["volume_ratio20"] >= 2.0
    return {
        "range_1.5_close": masks((ctx["range_atr"] >= 1.5) & bull_close, (ctx["range_atr"] >= 1.5) & bear_close),
        "range_2_close": masks((ctx["range_atr"] >= 2.0) & bull_close, (ctx["range_atr"] >= 2.0) & bear_close),
        "range_2_volume_close": masks(
            (ctx["range_atr"] >= 2.0) & high_volume & bull_close,
            (ctx["range_atr"] >= 2.0) & high_volume & bear_close,
        ),
        "volume_close": masks(high_volume & bull_close, high_volume & bear_close),
    }


def mean_reversion_signals(df: pd.DataFrame, ctx: dict) -> dict:
    bull_candle = ctx["close"] > ctx["open"]
    bear_candle = ctx["close"] < ctx["open"]
    return {
        "vwap_z_1.5": masks(ctx["vwap_z"] <= -1.5, ctx["vwap_z"] >= 1.5),
        "vwap_z_2": masks(ctx["vwap_z"] <= -2.0, ctx["vwap_z"] >= 2.0),
        "vwap_z_2_candle": masks(
            (ctx["vwap_z"] <= -2.0) & bull_candle,
            (ctx["vwap_z"] >= 2.0) & bear_candle,
        ),
        "vwap_z_2_rsi": masks(
            (ctx["vwap_z"] <= -2.0) & (ctx["rsi14"] <= 35),
            (ctx["vwap_z"] >= 2.0) & (ctx["rsi14"] >= 65),
        ),
    }


def candlestick_signals(df: pd.DataFrame, ctx: dict) -> dict:
    o = ctx["open"]
    h = ctx["high"]
    low = ctx["low"]
    c = ctx["close"]
    previous_bull = c.shift(1) > o.shift(1)
    previous_bear = c.shift(1) < o.shift(1)
    current_bull = c > o
    current_bear = c < o
    engulf_bull = previous_bear & current_bull & (o <= c.shift(1)) & (c >= o.shift(1))
    engulf_bear = previous_bull & current_bear & (o >= c.shift(1)) & (c <= o.shift(1))
    outside = (h > h.shift(1)) & (low < low.shift(1))
    first_mid = (o.shift(2) + c.shift(2)) / 2
    first_range = ctx["range"].shift(2)
    first_body = ctx["body"].shift(2)
    second_small = ctx["body"].shift(1) <= 0.3 * ctx["range"].shift(1)
    morning = (
        (c.shift(2) < o.shift(2)) & (first_body >= 0.5 * first_range)
        & second_small & current_bull & (c >= first_mid)
    )
    evening = (
        (c.shift(2) > o.shift(2)) & (first_body >= 0.5 * first_range)
        & second_small & current_bear & (c <= first_mid)
    )
    piercing = (
        previous_bear & current_bull & (o < c.shift(1))
        & (c > (o.shift(1) + c.shift(1)) / 2) & (c < o.shift(1))
    )
    dark_cloud = (
        previous_bull & current_bear & (o > c.shift(1))
        & (c < (o.shift(1) + c.shift(1)) / 2) & (c > o.shift(1))
    )
    low_values = low.to_numpy(dtype=np.float64)
    high_values = h.to_numpy(dtype=np.float64)
    close_pos = ctx["close_pos"].to_numpy(dtype=np.float64)
    atr = ctx["atr14_previous"].to_numpy(dtype=np.float64)
    double_bull = np.zeros(len(df), dtype=bool)
    double_bear = np.zeros(len(df), dtype=bool)
    for t in range(20, len(df)):
        previous_low = t - 20 + int(np.argmin(low_values[t - 20:t]))
        previous_high = t - 20 + int(np.argmax(high_values[t - 20:t]))
        if np.isfinite(atr[t]):
            double_bull[t] = (
                abs(low_values[t] - low_values[previous_low]) <= 0.2 * atr[t]
                and close_pos[previous_low] >= 0.6 and close_pos[t] >= 0.6
            )
            double_bear[t] = (
                abs(high_values[t] - high_values[previous_high]) <= 0.2 * atr[t]
                and close_pos[previous_high] <= 0.4 and close_pos[t] <= 0.4
            )
    return {
        "engulfing": masks(engulf_bull, engulf_bear),
        "outside_bar": masks(outside & (ctx["close_pos"] >= 0.6), outside & (ctx["close_pos"] <= 0.4)),
        "morning_evening_star": masks(morning, evening),
        "piercing_dark_cloud": masks(piercing, dark_cloud),
        "double_rejection": (double_bull, double_bear),
    }


def cusum_signals(df: pd.DataFrame, ctx: dict) -> dict:
    ts = ctx["timestamp"].to_numpy(dtype=np.int64)
    log_return = np.log(ctx["close"]).diff()
    mean = log_return.shift(1).rolling(60).mean()
    std = log_return.shift(1).rolling(60).std(ddof=1).replace(0, np.nan)
    z = ((log_return - mean) / std).fillna(0).to_numpy(dtype=np.float64)
    output = {}
    for threshold in (3.0, 4.0, 5.0):
        bull = np.zeros(len(df), dtype=bool)
        bear = np.zeros(len(df), dtype=bool)
        positive = 0.0
        negative = 0.0
        for t, value in enumerate(z):
            if t == 0 or ts[t] - ts[t - 1] != 300_000 or not np.isfinite(value):
                positive = 0.0
                negative = 0.0
                continue
            previous_positive = positive
            previous_negative = negative
            positive = max(0.0, positive + value - 0.5)
            negative = min(0.0, negative + value + 0.5)
            bull[t] = previous_positive < threshold <= positive
            bear[t] = previous_negative > -threshold >= negative
            if bull[t] or bear[t]:
                positive = 0.0
                negative = 0.0
        output[f"cusum_{int(threshold)}"] = (bull, bear)
    return output


EXPERIMENTS = {
    "baseline": {
        "number": 0,
        "title": "Контрольный свечной паттерн",
        "hypothesis": "Перевёрнутый молот после снижения и падающая звезда после роста дают преимущество перед аналогичным трендовым контекстом.",
        "rules": ["Тело ≤30% диапазона; верхняя тень ≥50% диапазона и ≥2 тел; нижняя тень ≤10%.", "Одна форма используется после противоположных трендов: бычий сценарий после снижения, медвежий после роста."],
        "signals": hammer_signals,
    },
    "structure": {
        "number": 1,
        "title": "Слом рыночной структуры",
        "hypothesis": "Пробой подтверждённого swing-экстремума или Donchian-канала против предшествующего тренда отмечает разворот.",
        "rules": ["`pivot_bos`: swing подтверждён двумя свечами справа и становится доступен с задержкой две свечи.", "`donchian_10` и `donchian_20`: закрытие за экстремумом предыдущих 10 или 20 баров.", "Для бычьего сигнала пробой вверх проверяется после снижения, для медвежьего пробой вниз — после роста."],
        "signals": structure_signals,
    },
    "divergence": {
        "number": 2,
        "title": "Дивергенции RSI и rd_value",
        "hypothesis": "Новый экстремум цены без подтверждения индикатором повышает вероятность разворота.",
        "rules": ["Бычья дивергенция: текущий low ниже минимального low предыдущих 20 баров, а RSI14 или rd_value выше значения на прежнем ценовом минимуме.", "Медвежья дивергенция строится зеркально по high.", "`both_divergence` требует одновременного подтверждения RSI14 и rd_value."],
        "signals": divergence_signals,
    },
    "exhaustion": {
        "number": 3,
        "title": "Истощение движения и капитуляция",
        "hypothesis": "Большой диапазон, высокий объём и закрытие против исходного тренда выделяют истощение движения.",
        "rules": ["Диапазон свечи сравнивается с ATR14, рассчитанным по предыдущим свечам.", "Высокий объём: текущий объём ≥2 средних объёмов предыдущих 20 баров.", "Бычье закрытие: close_pos ≥0,6; медвежье: close_pos ≤0,4."],
        "signals": exhaustion_signals,
    },
    "mean_reversion": {
        "number": 4,
        "title": "Статистический mean reversion",
        "hypothesis": "Экстремальное отклонение от rolling VWAP20 повышает вероятность возврата против предшествующего тренда.",
        "rules": ["VWAP20 рассчитывается по typical price и объёму текущих и прошлых 19 баров.", "Z-score: отклонение close от VWAP20, делённое на стандартное отклонение close за 20 баров.", "Дополнительные фильтры: направление текущей свечи или RSI14 ≤35 для покупки и ≥65 для продажи."],
        "signals": mean_reversion_signals,
    },
    "candlesticks": {
        "number": 7,
        "title": "Дополнительные свечные формации",
        "hypothesis": "Поглощение, outside bar, звезды, piercing/dark cloud и двойной отказ от экстремума повышают вероятность разворота.",
        "rules": ["`engulfing`: текущее тело полностью перекрывает тело противоположной предыдущей свечи.", "`outside_bar`: high и low перекрывают предыдущую свечу; направление задаётся close_pos ≥0,6 или ≤0,4.", "`morning_evening_star`: сильная первая свеча, маленькая вторая и закрытие третьей за серединой первой.", "`piercing_dark_cloud`: открытие за закрытием предыдущей свечи и возврат за середину её тела без полного поглощения.", "`double_rejection`: повторный экстремум в пределах 0,2 ATR от экстремума предыдущих 20 баров с отказом в close_pos обеих свечей."],
        "signals": candlestick_signals,
    },
    "cusum": {
        "number": 5,
        "title": "CUSUM смена режима",
        "hypothesis": "Накопление стандартизованных доходностей против предшествующего тренда позволяет обнаружить смену режима.",
        "rules": ["Log-return стандартизируется средним и стандартным отклонением предыдущих 60 доходностей.", "CUSUM использует drift 0,5 и пороги 3, 4 и 5; состояние сбрасывается после сигнала и на временном разрыве.", "Сигнал формируется только при пересечении порога, без повторных сигналов внутри одного эпизода."],
        "signals": cusum_signals,
    },
}


def run_event_experiment(name: str) -> dict:
    spec = EXPERIMENTS[name]
    evaluator = StudyEvaluator()
    variant_names = None
    for file_no, (date, symbol, df) in enumerate(iter_ohlcv(5), 1):
        if len(df) < 65:
            continue
        ctx = build_context(df)
        variants = spec["signals"](df, ctx)
        variant_names = list(variants)
        evaluator.add(date, df, variants, ctx)
        if file_no % 1500 == 0:
            print(f"{name}: processed={file_no}/5698", flush=True)
    results = evaluator.result(variant_names or [])
    results["experiment"] = {"name": name, "title": spec["title"], "hypothesis": spec["hypothesis"], "rules": spec["rules"]}
    save_results(name, results)
    report_path = write_event_report(spec["number"], name, spec["title"], spec["hypothesis"], spec["rules"], results)
    print(f"report={report_path}")
    summary = {}
    for variant in variant_names or []:
        summary[variant] = {
            kind: {
                split: results["variants"][variant][kind]["splits"][split]["h2"]
                for split in ("test", "all")
            }
            for kind in ("bullish", "bearish")
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=[*EXPERIMENTS, "meta", "all"])
    args = parser.parse_args()
    if args.experiment == "all":
        for name in EXPERIMENTS:
            run_event_experiment(name)
        from experiments.reversal.meta import run_meta_experiment
        run_meta_experiment()
    elif args.experiment == "meta":
        from experiments.reversal.meta import run_meta_experiment
        run_meta_experiment()
    else:
        run_event_experiment(args.experiment)


if __name__ == "__main__":
    main()
