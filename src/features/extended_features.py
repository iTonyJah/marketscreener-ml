# Дополнительные признаки для модели 1m (Task 9)
#
# Признаки считаются по тому же окну 64 бара и по времени закрытого бара.
# Базовые 29 признаков и их схема не меняются.

from typing import List

import numpy as np
import pandas as pd

from src.features.feature_builder import (
    EPS,
    FEATURE_NAMES,
    INPUT_COLUMNS,
    LOOKBACK_STEPS,
    compute_features_for_df,
)

BAR_MS = 60_000

WINDOW_FEATURES: List[str] = [
    "rsi_14",
    "range_mean_5",
    "range_mean_14",
    "range_mean_60",
    "range_max_30",
    "abs_ret_max_60",
    "flat_share_30",
    "efficiency_10",
    "signed_volume_10",
    "vwap_dev_30",
    "wick_balance",
    "volume_zscore_60",
]
TIME_FEATURES: List[str] = ["hour_utc", "minute_of_hour"]

RD_FEATURES: List[str] = [f for f in FEATURE_NAMES if f.startswith("rd_")]
PRICE_FEATURES: List[str] = [f for f in FEATURE_NAMES if f not in RD_FEATURES]

# Полный набор и набор без rd_value (причина - в reports/improved-1m.md)
FULL_FEATURES: List[str] = FEATURE_NAMES + WINDOW_FEATURES + TIME_FEATURES
SAFE_FEATURES: List[str] = PRICE_FEATURES + WINDOW_FEATURES + TIME_FEATURES


def compute_extended_for_df(df: pd.DataFrame) -> pd.DataFrame:
    """Считает базовые и дополнительные признаки. Строки с неполным окном или разрывом получают NaN."""
    base = compute_features_for_df(df)
    work = df.sort_values("timestamp").reset_index(drop=True)
    o, h, l, c, v = (work[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    ret = c.pct_change(fill_method=None)
    log_range = np.log((h + EPS) / (l + EPS))
    log_vol = np.log1p(v)

    ext = pd.DataFrame(index=work.index)
    up = ret.clip(lower=0).rolling(14).mean()
    down = (-ret.clip(upper=0)).rolling(14).mean()
    ext["rsi_14"] = up / (up + down + EPS)
    ext["range_mean_5"] = log_range.rolling(5).mean()
    ext["range_mean_14"] = log_range.rolling(14).mean()
    ext["range_mean_60"] = log_range.rolling(60).mean()
    ext["range_max_30"] = log_range.rolling(30).max()
    ext["abs_ret_max_60"] = ret.abs().rolling(60).max()
    ext["flat_share_30"] = (ret == 0).astype(float).rolling(30).mean()
    # Отношение чистого движения к пройденному пути: около 1 - тренд, около 0 - шум
    path_10 = ret.abs().rolling(10).sum()
    ext["efficiency_10"] = (c / (c.shift(10) + EPS) - 1).abs() / (path_10 + EPS)
    ext["signed_volume_10"] = (np.sign(ret) * v).rolling(10).sum() / (v.rolling(10).sum() + EPS)
    vwap_30 = (c * v).rolling(30).sum() / (v.rolling(30).sum() + EPS)
    ext["vwap_dev_30"] = np.where(vwap_30 > 0, c / vwap_30.where(vwap_30 > 0) - 1, 0.0)
    ext["wick_balance"] = ((h - np.maximum(o, c)) - (np.minimum(o, c) - l)) / (c + EPS)
    ext["volume_zscore_60"] = (log_vol - log_vol.rolling(60).mean()) / (log_vol.rolling(60).std() + EPS)

    minutes = work["timestamp"] // BAR_MS
    ext["hour_utc"] = ((minutes // 60) % 24).astype(float)
    ext["minute_of_hour"] = (minutes % 60).astype(float)

    # Базовый модуль уже отметил разрывы и неполные окна, используем ту же маску
    ext.loc[base[FEATURE_NAMES[0]].isna(), :] = np.nan
    return pd.concat([base, ext], axis=1)


def compute_extended_from_window(window: np.ndarray, window_end_ts: int) -> pd.Series:
    """
    Считает признаки для одного окна [64][6]. Использует ту же функцию, что и обучение,
    поэтому online и offline значения не могут разойтись по формулам.
    """
    arr = np.asarray(window, dtype=np.float64)
    if arr.shape != (LOOKBACK_STEPS, len(INPUT_COLUMNS)):
        raise ValueError(f"Ожидалось окно (64, 6), получено {arr.shape}")
    df = pd.DataFrame(arr, columns=INPUT_COLUMNS)
    df["timestamp"] = window_end_ts + (np.arange(LOOKBACK_STEPS) - (LOOKBACK_STEPS - 1)) * BAR_MS
    df["symbol"] = "window"
    return compute_extended_for_df(df).iloc[-1][FULL_FEATURES].astype(float)
