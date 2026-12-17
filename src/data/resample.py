# Агрегация минутных свечей в старшие таймфреймы (Task 10)
#
# Правила:
# - старший бар собираем только из полного набора минут своего интервала;
#   если внутри интервала есть разрыв, бар не создаем (неполная свеча искажает OHLCV);
# - бар доступен только после закрытия своей последней минуты (close_time);
# - signal_barrier не читаем и не агрегируем.

from typing import Dict, Optional

import numpy as np
import pandas as pd

BAR_MS = 60_000
LOOKBACK_STEPS = 64

# Таймфрейм -> длина бара в минутах
TIMEFRAMES: Dict[str, int] = {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1D": 1440}

INPUT_COLUMNS = ["rd_value", "open", "high", "low", "close", "volume"]
# Агрегаты индикатора внутри закрытого бара. В признаки модели они не входят.
RD_COLUMNS = ["rd_open", "rd_high", "rd_low", "rd_close"]


def resample_bars(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """
    Агрегирует минутные свечи одного инструмента в бары длиной minutes.
    Вход может охватывать несколько суток и содержать разрывы.
    Выход: timestamp (время открытия бара), close_time (время, когда бар закрыт и доступен),
    symbol, rd_value, open, high, low, close, volume, rd_open, rd_high, rd_low, rd_close.
    rd_value равен rd_close: на нем построены 29 признаков. В выход попадают только полные бары.
    """
    tf_ms = minutes * BAR_MS
    work = (
        df[["timestamp", "symbol"] + INPUT_COLUMNS]
        .sort_values("timestamp")
        .drop_duplicates(subset="timestamp")
    )
    # Начало интервала считаем от полуночи UTC. Так дневной бар совпадает с суточным файлом.
    bucket = (work["timestamp"] // tf_ms) * tf_ms
    grouped = work.groupby(bucket, sort=True)
    bars = grouped.agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        rd_open=("rd_value", "first"),
        rd_high=("rd_value", "max"),
        rd_low=("rd_value", "min"),
        # Значение на последней минуте: это индикатор в момент закрытия бара
        rd_close=("rd_value", "last"),
        n_minutes=("timestamp", "size"),
    )
    bars = bars[bars["n_minutes"] == minutes]
    bars.index.name = "timestamp"
    bars = bars.reset_index()
    bars["close_time"] = bars["timestamp"] + tf_ms
    bars["rd_value"] = bars["rd_close"]
    bars["symbol"] = work["symbol"].iloc[0] if len(work) else None
    return bars[["timestamp", "close_time", "symbol"] + INPUT_COLUMNS + RD_COLUMNS].reset_index(drop=True)


def build_online_window(minute_df: pd.DataFrame, minutes: int, now_ms: int) -> Optional[np.ndarray]:
    """
    Онлайн-сценарий: по минутным свечам, известным к моменту now_ms, собирает окно
    из 64 последних закрытых старших баров формы (64, 6).
    Возвращает None, если 64 непрерывных полных бара собрать нельзя (прогрев или разрыв).
    """
    known = minute_df[minute_df["timestamp"] + BAR_MS <= now_ms]
    bars = resample_bars(known, minutes)
    bars = bars[bars["close_time"] <= now_ms]
    if len(bars) < LOOKBACK_STEPS:
        return None
    window = bars.iloc[-LOOKBACK_STEPS:]
    if window["timestamp"].iloc[-1] - window["timestamp"].iloc[0] != (LOOKBACK_STEPS - 1) * minutes * BAR_MS:
        return None
    return window[INPUT_COLUMNS].to_numpy(dtype=np.float64)
