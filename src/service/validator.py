from pathlib import Path
from typing import List, Literal, Optional, Set, Tuple

import numpy as np
import yaml
from pydantic import BaseModel, Field

CONFIG_PATH = Path("configs/config.yaml")
CONTRACT_VERSION = "model-window-64x6-v1"
EXPECTED_COLUMNS = ["rd_value", "open", "high", "low", "close", "volume"]
LOOKBACK_STEPS = 64
NUM_FEATURES = 6
BAR_MS = 60_000
DEFAULT_MAX_STALENESS_MS = 900_000


def load_max_staleness_ms(config_path: Path = CONFIG_PATH) -> int:
    if config_path.exists():
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if "max_staleness_ms" in cfg and cfg["max_staleness_ms"] is not None:
            return int(cfg["max_staleness_ms"])
    return DEFAULT_MAX_STALENESS_MS


class WindowItem(BaseModel):
    symbol: str
    state: str
    reason: Optional[str] = None
    windowStartTimestamp: Optional[int] = None
    windowEndTimestamp: int
    pointsCollected: Optional[int] = None
    expectedPoints: Optional[int] = None
    features: List[List[float]]


class InferenceEnvelope(BaseModel):
    contractVersion: Optional[str] = Field(default=CONTRACT_VERSION)
    timeframe: str = Field(default="1m")
    lookbackSteps: int = Field(default=LOOKBACK_STEPS)
    featureColumns: List[str]
    generatedAt: int
    items: List[WindowItem]


class WindowValidator:
    def __init__(
        self,
        max_staleness_ms: Optional[int] = None,
        config_path: Path = CONFIG_PATH,
    ):
        self.max_staleness_ms = (
            int(max_staleness_ms)
            if max_staleness_ms is not None
            else load_max_staleness_ms(config_path)
        )
        self._processed_keys: Set[Tuple[str, str, int, str]] = set()

    def validate_envelope(self, envelope: InferenceEnvelope) -> Tuple[bool, str]:
        if envelope.contractVersion is not None and envelope.contractVersion != CONTRACT_VERSION:
            return False, f"Unsupported contractVersion: {envelope.contractVersion}"
        if envelope.timeframe != "1m":
            return False, f"Unsupported timeframe: {envelope.timeframe}"
        if envelope.lookbackSteps != LOOKBACK_STEPS:
            return False, f"Invalid lookbackSteps: {envelope.lookbackSteps}"
        if envelope.featureColumns != EXPECTED_COLUMNS:
            return False, f"Invalid column order: {envelope.featureColumns}"
        return True, "OK"

    def validate_item(
        self,
        item: WindowItem,
        generated_at: int,
        model_version: str,
        timeframe: str = "1m",
    ) -> Tuple[Literal["READY", "WARMUP", "STALE", "DUPLICATE", "INVALID"], str]:
        if item.state == "STALE":
            return "STALE", f"Upstream state is STALE: {item.reason}"
        if item.state != "READY":
            return "WARMUP", f"Upstream state is {item.state}: {item.reason}"

        dedup_key = (item.symbol, timeframe, item.windowEndTimestamp, model_version)
        if dedup_key in self._processed_keys:
            return "DUPLICATE", "Window already processed"

        # Проверяем устаревание строго независимо от upstream state == "READY"
        if (generated_at - item.windowEndTimestamp) > self.max_staleness_ms:
            return "STALE", "Window timestamp is too old"

        if item.expectedPoints is not None and item.expectedPoints != LOOKBACK_STEPS:
            return "INVALID", f"Invalid expectedPoints: {item.expectedPoints}"
        if item.pointsCollected is not None and item.pointsCollected != LOOKBACK_STEPS:
            return "INVALID", f"Invalid pointsCollected for READY window: {item.pointsCollected}"
        if item.windowStartTimestamp is not None:
            expected_span = (LOOKBACK_STEPS - 1) * BAR_MS
            if (item.windowEndTimestamp - item.windowStartTimestamp) != expected_span:
                return "INVALID", "Window timestamps do not span 64 consecutive 1m bars"

        arr = np.asarray(item.features, dtype=np.float64)
        if arr.shape != (LOOKBACK_STEPS, NUM_FEATURES):
            return "INVALID", f"Expected shape (64, 6), got {arr.shape}"

        if not np.all(np.isfinite(arr)):
            return "INVALID", "Features contain NaN or Inf"

        o, h, l, c, v = arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]
        if np.any(h < np.maximum(o, c)) or np.any(l > np.minimum(o, c)) or np.any(v < 0):
            return "INVALID", "OHLCV integrity check failed"

        self._processed_keys.add(dedup_key)
        return "READY", "OK"