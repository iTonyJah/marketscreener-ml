# Агрегация минутных свечей в старшие таймфреймы (Task 10)
#
# Правила:
# - старший бар собираем только из полного набора минут своего интервала;
#   если внутри интервала есть разрыв, бар не создаем (неполная свеча искажает OHLCV);
# - бар доступен только после закрытия своей последней минуты (close_time);
# - signal_barrier не читаем и не агрегируем.

import json
import os
from pathlib import Path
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


class OnlineAggregator:
    """
    Накопитель закрытых минут одного инструмента для онлайн-инференса на старшем таймфрейме.
    Хранит только минуты, которые нужны для окна из 64 баров и текущего незакрытого бара.
    Состояние можно сохранить в JSON и восстановить после перезапуска сервиса.
    """

    STATE_VERSION = 1

    def __init__(self, symbol: str, minutes: int):
        if minutes not in TIMEFRAMES.values():
            raise ValueError(f"Неизвестная длина бара: {minutes} минут")
        self.symbol = symbol
        self.minutes = minutes
        # timestamp -> значения в порядке INPUT_COLUMNS
        self._rows: Dict[int, list] = {}

    def add_minute(self, minute: dict, now_ms: int) -> bool:
        """
        Добавляет минутную свечу. Возвращает False, если минута еще не закрыта,
        уже есть в накопителе или слишком старая для окна.
        """
        ts = int(minute["timestamp"])
        values = [float(minute[col]) for col in INPUT_COLUMNS]
        if ts % BAR_MS != 0 or not np.all(np.isfinite(values)):
            raise ValueError(f"Некорректная минутная свеча: timestamp={ts}")
        if ts + BAR_MS > now_ms or ts in self._rows:
            return False
        if self._rows and ts < self._oldest_needed(max(self._rows)):
            return False
        self._rows[ts] = values
        oldest = self._oldest_needed(max(self._rows))
        self._rows = {t: v for t, v in self._rows.items() if t >= oldest}
        return True

    def get_window(self, now_ms: int) -> Optional[np.ndarray]:
        """
        Возвращает окно (64, 6) из последних баров, закрытых к now_ms.
        Возвращает None на прогреве и при разрыве. Если не хватает минут последнего
        закрытого бара, тоже возвращает None: более старое окно уже не актуально.
        """
        tf_ms = self.minutes * BAR_MS
        end = (now_ms // tf_ms) * tf_ms
        start = end - LOOKBACK_STEPS * tf_ms
        known = [ts for ts in sorted(self._rows) if start <= ts < end]
        if len(known) != LOOKBACK_STEPS * self.minutes:
            return None
        minute_df = pd.DataFrame([self._rows[ts] for ts in known], columns=INPUT_COLUMNS)
        minute_df["timestamp"] = known
        minute_df["symbol"] = self.symbol
        return build_online_window(minute_df, self.minutes, now_ms)

    def save_state(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "version": self.STATE_VERSION,
            "symbol": self.symbol,
            "minutes": self.minutes,
            "columns": ["timestamp"] + INPUT_COLUMNS,
            "rows": [[ts] + self._rows[ts] for ts in sorted(self._rows)],
        }
        # Пишем во временный файл и заменяем: сбой во время записи не испортит старое состояние
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load_state(cls, path: Path) -> "OnlineAggregator":
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        if state["version"] != cls.STATE_VERSION or state["columns"] != ["timestamp"] + INPUT_COLUMNS:
            raise ValueError(f"Неподдерживаемый формат состояния: {path}")
        agg = cls(state["symbol"], state["minutes"])
        agg._rows = {int(row[0]): row[1:] for row in state["rows"]}
        return agg

    def _oldest_needed(self, last_ts: int) -> int:
        # Бар с последней минутой может быть не закрыт, поэтому храним его и 64 бара до него
        tf_ms = self.minutes * BAR_MS
        return (last_ts // tf_ms) * tf_ms - LOOKBACK_STEPS * tf_ms
