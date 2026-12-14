# Causal feature builder (Task 3)

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd

MANIFEST_PATH = Path("manifests/feature-schema.json")

INPUT_COLUMNS = ["rd_value", "open", "high", "low", "close", "volume"]
LOOKBACK_STEPS = 64
BAR_MS = 60_000
EPS = 1e-9

FEATURE_NAMES: List[str] = [
    # 1. Текущий индикатор rd_value и его динамика
    "rd_last",
    "rd_diff_1",
    "rd_diff_3",
    "rd_diff_5",
    "rd_diff_10",
    "rd_mean_5",
    "rd_mean_15",
    "rd_mean_30",
    "rd_std_15",
    "rd_std_30",
    "rd_zscore_30",
    "rd_zscore_64",
    "rd_min_max_pos_30",
    # 2. Доходности и моментум цены закрытия
    "ret_1",
    "ret_3",
    "ret_5",
    "ret_10",
    "ret_15",
    "ret_30",
    "ret_63",
    # 3. Волатильность и положение цены в диапазоне окна
    "vol_std_10",
    "vol_std_30",
    "vol_ratio_10_30",
    "close_pos_in_range_15",
    "close_pos_in_range_64",
    # 4. Микроструктура последней свечи и объём
    "bar_body_pct",
    "bar_range_pct",
    "vol_log_last",
    "vol_ratio_15",
]


def compute_features_from_window(window: np.ndarray) -> np.ndarray:
    """
    Рассчитывает вектор из 29 каузальных признаков по одному входному окну формы (64, 6).
    Порядок колонок во входной матрице: [rd_value, open, high, low, close, volume].
    Строго использует только данные внутри переданного окна (от индекса 0 до 63).
    """
    arr = np.asarray(window, dtype=np.float64)
    if arr.shape != (LOOKBACK_STEPS, len(INPUT_COLUMNS)):
        raise ValueError(f"Expected window shape (64, 6), got {arr.shape}")

    rd = arr[:, 0]
    o = arr[:, 1]
    h = arr[:, 2]
    l = arr[:, 3]
    c = arr[:, 4]
    v = arr[:, 5]

    # 1. rd_value
    rd_last = rd[-1]
    rd_diff_1 = rd[-1] - rd[-2]
    rd_diff_3 = rd[-1] - rd[-4]
    rd_diff_5 = rd[-1] - rd[-6]
    rd_diff_10 = rd[-1] - rd[-11]

    rd_mean_5 = np.mean(rd[-5:])
    rd_mean_15 = np.mean(rd[-15:])
    rd_mean_30 = np.mean(rd[-30:])
    rd_std_15 = np.std(rd[-15:], ddof=1)
    rd_std_30 = np.std(rd[-30:], ddof=1)
    rd_std_64 = np.std(rd, ddof=1)

    rd_zscore_30 = (rd_last - rd_mean_30) / (rd_std_30 + EPS)
    rd_zscore_64 = (rd_last - np.mean(rd)) / (rd_std_64 + EPS)

    rd_min_30 = np.min(rd[-30:])
    rd_max_30 = np.max(rd[-30:])
    rd_min_max_pos_30 = (rd_last - rd_min_30) / (rd_max_30 - rd_min_30 + EPS)

    # 2. Доходности цены close
    ret_1 = (c[-1] - c[-2]) / (c[-2] + EPS)
    ret_3 = (c[-1] - c[-4]) / (c[-4] + EPS)
    ret_5 = (c[-1] - c[-6]) / (c[-6] + EPS)
    ret_10 = (c[-1] - c[-11]) / (c[-11] + EPS)
    ret_15 = (c[-1] - c[-16]) / (c[-16] + EPS)
    ret_30 = (c[-1] - c[-31]) / (c[-31] + EPS)
    ret_63 = (c[-1] - c[0]) / (c[0] + EPS)

    # 3. Волатильность и положение цены
    rets_1m = np.diff(c) / (c[:-1] + EPS)
    vol_std_10 = np.std(rets_1m[-10:], ddof=1)
    vol_std_30 = np.std(rets_1m[-30:], ddof=1)
    vol_ratio_10_30 = vol_std_10 / (vol_std_30 + EPS)

    high_15, low_15 = np.max(h[-15:]), np.min(l[-15:])
    close_pos_in_range_15 = (c[-1] - low_15) / (high_15 - low_15 + EPS)

    high_64, low_64 = np.max(h), np.min(l)
    close_pos_in_range_64 = (c[-1] - low_64) / (high_64 - low_64 + EPS)

    # 4. Свеча и объём
    bar_body_pct = (c[-1] - o[-1]) / (o[-1] + EPS)
    bar_range_pct = (h[-1] - l[-1]) / (o[-1] + EPS)
    vol_log_last = np.log1p(max(0.0, v[-1]))
    vol_ratio_15 = v[-1] / (np.mean(v[-15:]) + EPS)

    return np.array(
        [
            rd_last, rd_diff_1, rd_diff_3, rd_diff_5, rd_diff_10,
            rd_mean_5, rd_mean_15, rd_mean_30, rd_std_15, rd_std_30,
            rd_zscore_30, rd_zscore_64, rd_min_max_pos_30,
            ret_1, ret_3, ret_5, ret_10, ret_15, ret_30, ret_63,
            vol_std_10, vol_std_30, vol_ratio_10_30,
            close_pos_in_range_15, close_pos_in_range_64,
            bar_body_pct, bar_range_pct, vol_log_last, vol_ratio_15,
        ],
        dtype=np.float64,
    )


def compute_features_for_df(df: pd.DataFrame, bar_ms: int = BAR_MS) -> pd.DataFrame:
    """
    Векторизованный расчёт тех же 29 признаков для суточного DataFrame.
    Помечает строки как невалидные (NaN), если в предыдущих 63 шагах был временной разрыв (> 60_000 мс)
    или недостаточно истории для окна в 64 свечи.
    """
    work = df[["timestamp", "symbol"] + INPUT_COLUMNS].sort_values("timestamp").reset_index(drop=True)

    # Проверка непрерывности окна из 64 баров назад: timestamp[t] - timestamp[t - 63] == 63 * 60_000
    is_contiguous_64 = (work["timestamp"] - work["timestamp"].shift(LOOKBACK_STEPS - 1)) == (
        (LOOKBACK_STEPS - 1) * bar_ms
    )

    rd = work["rd_value"]
    o = work["open"]
    h = work["high"]
    l = work["low"]
    c = work["close"]
    v = work["volume"]

    feats: Dict[str, pd.Series] = {}

    # 1. rd_value
    feats["rd_last"] = rd
    feats["rd_diff_1"] = rd - rd.shift(1)
    feats["rd_diff_3"] = rd - rd.shift(3)
    feats["rd_diff_5"] = rd - rd.shift(5)
    feats["rd_diff_10"] = rd - rd.shift(10)

    feats["rd_mean_5"] = rd.rolling(5).mean()
    feats["rd_mean_15"] = rd.rolling(15).mean()
    rd_mean_30 = rd.rolling(30).mean()
    feats["rd_mean_30"] = rd_mean_30
    feats["rd_std_15"] = rd.rolling(15).std(ddof=1)
    rd_std_30 = rd.rolling(30).std(ddof=1)
    feats["rd_std_30"] = rd_std_30

    rd_mean_64 = rd.rolling(64).mean()
    rd_std_64 = rd.rolling(64).std(ddof=1)
    feats["rd_zscore_30"] = (rd - rd_mean_30) / (rd_std_30 + EPS)
    feats["rd_zscore_64"] = (rd - rd_mean_64) / (rd_std_64 + EPS)

    rd_min_30 = rd.rolling(30).min()
    rd_max_30 = rd.rolling(30).max()
    feats["rd_min_max_pos_30"] = (rd - rd_min_30) / (rd_max_30 - rd_min_30 + EPS)

    # 2. Доходности
    for k in (1, 3, 5, 10, 15, 30, 63):
        feats[f"ret_{k}"] = (c - c.shift(k)) / (c.shift(k) + EPS)

    # 3. Волатильность и положение цены
    ret_1m = (c - c.shift(1)) / (c.shift(1) + EPS)
    vol_std_10 = ret_1m.rolling(10).std(ddof=1)
    vol_std_30 = ret_1m.rolling(30).std(ddof=1)
    feats["vol_std_10"] = vol_std_10
    feats["vol_std_30"] = vol_std_30
    feats["vol_ratio_10_30"] = vol_std_10 / (vol_std_30 + EPS)

    high_15, low_15 = h.rolling(15).max(), l.rolling(15).min()
    feats["close_pos_in_range_15"] = (c - low_15) / (high_15 - low_15 + EPS)

    high_64, low_64 = h.rolling(64).max(), l.rolling(64).min()
    feats["close_pos_in_range_64"] = (c - low_64) / (high_64 - low_64 + EPS)

    # 4. Свеча и объём
    feats["bar_body_pct"] = (c - o) / (o + EPS)
    feats["bar_range_pct"] = (h - l) / (o + EPS)
    feats["vol_log_last"] = np.log1p(np.maximum(0.0, v))
    feats["vol_ratio_15"] = v / (v.rolling(15).mean() + EPS)

    feat_df = pd.DataFrame(feats)[FEATURE_NAMES]
    feat_df.loc[~is_contiguous_64, :] = np.nan

    return pd.concat([work[["timestamp", "symbol"]], feat_df], axis=1)


def save_feature_schema() -> None:
    schema = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "timeframe": "1m",
        "lookback_steps": LOOKBACK_STEPS,
        "input_columns": INPUT_COLUMNS,
        "num_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "causality_guarantees": {
            "uses_future_bars": False,
            "uses_signal_barrier": False,
            "cross_gap_stitching": False,
            "online_offline_parity": "verified_by_unit_test",
        },
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Схема из {len(FEATURE_NAMES)} признаков сохранена в {MANIFEST_PATH}")


if __name__ == "__main__":
    save_feature_schema()
