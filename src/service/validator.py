from typing import List, Literal, Optional, Set, Tuple
import numpy as np
from pydantic import BaseModel, Field

EXPECTED_COLUMNS = ["rd_value", "open", "high", "low", "close", "volume"]
LOOKBACK_STEPS = 64
NUM_FEATURES = 6

class WindowItem(BaseModel):
    symbol: str
    state: str
    reason: Optional[str] = None
    windowEndTimestamp: int
    features: List[List[float]]

class InferenceEnvelope(BaseModel):
    timeframe: str = Field(default="1m")
    lookbackSteps: int = Field(default=LOOKBACK_STEPS)
    featureColumns: List[str]
    generatedAt: int
    items: List[WindowItem]

class WindowValidator:
    def __init__(self, max_staleness_ms: int = 120_000):
        self.max_staleness_ms = max_staleness_ms
        self._processed_keys: Set[Tuple[str, str, int, str]] = set()

    def validate_envelope(self, envelope: InferenceEnvelope) -> Tuple[bool, str]:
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
        if item.state != "READY":
            return "WARMUP", f"Upstream state is {item.state}: {item.reason}"

        dedup_key = (item.symbol, timeframe, item.windowEndTimestamp, model_version)
        if dedup_key in self._processed_keys:
            return "DUPLICATE", "Window already processed"

        if (generated_at - item.windowEndTimestamp) > self.max_staleness_ms:
            return "STALE", "Window timestamp is too old"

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
