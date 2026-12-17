import numpy as np
import pandas as pd

REVERSAL_FEATURE_NAMES = [
    "reversal_body_pct",
    "reversal_upper_pct",
    "reversal_lower_pct",
    "reversal_close_pos",
    "reversal_range_atr",
    "reversal_volume_ratio20",
    "reversal_rsi14",
    "reversal_vwap_z20",
    "reversal_ret20",
    "reversal_sma20_slope5",
    "reversal_rd_divergence_bull",
    "reversal_rd_divergence_bear",
    "reversal_new_high20",
    "reversal_new_low20",
    "reversal_price_pos20",
]
INPUT_COLUMNS = ["rd_value", "open", "high", "low", "close", "volume"]


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period, min_periods=period).mean()
    avg_loss = loss.rolling(period, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    result = 100 - 100 / (1 + rs)
    result = result.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    return result.mask((avg_loss == 0) & (avg_gain == 0), 50.0)


def compute_reversal_features_for_df(df: pd.DataFrame) -> pd.DataFrame:
    work = df[["timestamp", "symbol"] + INPUT_COLUMNS].sort_values("timestamp").reset_index(drop=True)
    o = work["open"]
    h = work["high"]
    low = work["low"]
    c = work["close"]
    v = work["volume"]
    rd = work["rd_value"]
    candle_range = h - low
    previous_close = c.shift(1)
    true_range = pd.concat([
        h - low,
        (h - previous_close).abs(),
        (low - previous_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = true_range.rolling(14).mean().shift(1)
    typical = (h + low + c) / 3
    vwap20 = (typical * v).rolling(20).sum() / v.rolling(20).sum().replace(0, np.nan)
    sma20 = c.rolling(20, min_periods=20).mean()
    previous_high20 = h.shift(1).rolling(20).max()
    previous_low20 = low.shift(1).rolling(20).min()

    low_values = low.to_numpy(dtype=np.float64)
    high_values = h.to_numpy(dtype=np.float64)
    rd_values = rd.to_numpy(dtype=np.float64)
    divergence_bull = np.zeros(len(work), dtype=np.float64)
    divergence_bear = np.zeros(len(work), dtype=np.float64)
    for t in range(20, len(work)):
        previous_low = t - 20 + int(np.argmin(low_values[t - 20:t]))
        previous_high = t - 20 + int(np.argmax(high_values[t - 20:t]))
        divergence_bull[t] = float(
            low_values[t] < low_values[previous_low] and rd_values[t] > rd_values[previous_low]
        )
        divergence_bear[t] = float(
            high_values[t] > high_values[previous_high] and rd_values[t] < rd_values[previous_high]
        )

    features = pd.DataFrame({
        "reversal_body_pct": (c - o).abs() / candle_range.replace(0, np.nan),
        "reversal_upper_pct": (h - pd.concat([o, c], axis=1).max(axis=1)) / candle_range.replace(0, np.nan),
        "reversal_lower_pct": (pd.concat([o, c], axis=1).min(axis=1) - low) / candle_range.replace(0, np.nan),
        "reversal_close_pos": (c - low) / candle_range.replace(0, np.nan),
        "reversal_range_atr": candle_range / atr14.replace(0, np.nan),
        "reversal_volume_ratio20": v / v.shift(1).rolling(20).mean().replace(0, np.nan),
        "reversal_rsi14": rsi(c),
        "reversal_vwap_z20": (c - vwap20) / c.rolling(20).std(ddof=1).replace(0, np.nan),
        "reversal_ret20": c.pct_change(20),
        "reversal_sma20_slope5": sma20 / sma20.shift(5) - 1,
        "reversal_rd_divergence_bull": divergence_bull,
        "reversal_rd_divergence_bear": divergence_bear,
        "reversal_new_high20": (h > previous_high20).astype(float),
        "reversal_new_low20": (low < previous_low20).astype(float),
        "reversal_price_pos20": (c - previous_low20) / (previous_high20 - previous_low20).replace(0, np.nan),
    })
    return pd.concat([work[["timestamp", "symbol"]], features[REVERSAL_FEATURE_NAMES]], axis=1)


def compute_reversal_features_from_window(window: np.ndarray) -> np.ndarray:
    arr = np.asarray(window, dtype=np.float64)
    if arr.shape != (64, len(INPUT_COLUMNS)):
        raise ValueError(f"Expected window shape (64, 6), got {arr.shape}")
    frame = pd.DataFrame(arr, columns=INPUT_COLUMNS)
    frame.insert(0, "symbol", "WINDOW")
    frame.insert(0, "timestamp", np.arange(64, dtype=np.int64) * 60_000)
    features = compute_reversal_features_for_df(frame)
    return features.iloc[-1][REVERSAL_FEATURE_NAMES].to_numpy(dtype=np.float64)
