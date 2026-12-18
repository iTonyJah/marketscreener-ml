import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RAW_DIR = Path("data/raw/marketscreener")
CONFIG_PATH = Path("configs/config.yaml")
OUTPUT_CSV = Path("artifacts/labels/reversal_labels_1m.csv.gz")
MANIFEST_PATH = Path("manifests/reversal-label-definition.json")
ALLOWED_COLS = ["timestamp", "symbol", "close"]
BAR_MS = 60_000


def compute_reversal_labels_for_series(
    df: pd.DataFrame,
    horizon_bars: int = 10,
    vol_window: int = 30,
    vol_multiplier: float = 0.8,
    min_return_pct: float = 0.0015,
    min_state_bars: int = 5,
) -> pd.DataFrame:
    work = df[ALLOWED_COLS].copy().sort_values("timestamp").reset_index(drop=True)
    n = len(work)
    timestamps = work["timestamp"].to_numpy(dtype=np.int64)
    close = work["close"].to_numpy(dtype=np.float64)
    reversal = np.zeros(n, dtype=np.int8)
    direction = np.zeros(n, dtype=np.int8)
    available = np.full(n, np.nan)
    confirmation_lag = np.full(n, np.nan)
    event_deadband = np.full(n, np.nan)
    label_valid = np.zeros(n, dtype=bool)
    event_count = 0

    segment_start = 0
    for segment_end in range(1, n + 1):
        is_end = segment_end == n or timestamps[segment_end] - timestamps[segment_end - 1] != BAR_MS
        if not is_end:
            continue
        segment = work.iloc[segment_start:segment_end]
        returns = segment["close"].pct_change()
        rolling_vol = returns.rolling(
            vol_window,
            min_periods=min(vol_window, max(5, vol_window // 2)),
        ).std()
        deadband = np.maximum(
            min_return_pct,
            (rolling_vol * np.sqrt(horizon_bars) * vol_multiplier).fillna(min_return_pct),
        ).to_numpy(dtype=np.float64)
        valid = rolling_vol.notna().to_numpy()
        label_valid[segment_start:segment_end] = valid
        prices = close[segment_start:segment_end]
        segment_length = len(segment)
        last_confirmed_idx = None
        if segment_length < 2:
            label_valid[segment_start:segment_end] = False
            segment_start = segment_end
            continue

        state = 0
        anchor = prices[0]
        extreme = prices[0]
        extreme_idx = 0
        last_switch = 0
        for local_idx in range(1, segment_length):
            if not valid[local_idx]:
                continue
            price = prices[local_idx]
            threshold = deadband[local_idx]
            if state == 0:
                if price >= anchor * (1 + threshold):
                    state = 1
                    extreme = price
                    extreme_idx = local_idx
                    last_switch = local_idx
                elif price <= anchor * (1 - threshold):
                    state = -1
                    extreme = price
                    extreme_idx = local_idx
                    last_switch = local_idx
                continue

            if state == 1:
                if price > extreme:
                    extreme = price
                    extreme_idx = local_idx
                elif local_idx - last_switch >= min_state_bars and price <= extreme * (1 - threshold):
                    global_event_idx = segment_start + extreme_idx
                    global_confirmation_idx = segment_start + local_idx
                    event_count += 1
                    last_confirmed_idx = local_idx
                    reversal[global_event_idx] = 1
                    direction[global_event_idx] = -1
                    # Допущение: номинальное закрытие подтверждающего бара (open_ts + 60_000 мс)
                    available[global_event_idx] = timestamps[global_confirmation_idx] + BAR_MS
                    confirmation_lag[global_event_idx] = local_idx - extreme_idx
                    event_deadband[global_event_idx] = threshold
                    state = -1
                    extreme = price
                    extreme_idx = local_idx
                    last_switch = local_idx
            else:
                if price < extreme:
                    extreme = price
                    extreme_idx = local_idx
                elif local_idx - last_switch >= min_state_bars and price >= extreme * (1 + threshold):
                    global_event_idx = segment_start + extreme_idx
                    global_confirmation_idx = segment_start + local_idx
                    event_count += 1
                    last_confirmed_idx = local_idx
                    reversal[global_event_idx] = 1
                    direction[global_event_idx] = 1
                    available[global_event_idx] = timestamps[global_confirmation_idx] + BAR_MS
                    confirmation_lag[global_event_idx] = local_idx - extreme_idx
                    event_deadband[global_event_idx] = threshold
                    state = 1
                    extreme = price
                    extreme_idx = local_idx
                    last_switch = local_idx
        tail_start = 0 if last_confirmed_idx is None else last_confirmed_idx + 1
        label_valid[segment_start + tail_start:segment_end] = False
        segment_start = segment_end

    result = work.copy()
    result["date"] = pd.to_datetime(result["timestamp"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    result["reversal"] = reversal
    result["reversal_direction"] = direction
    result["label_available_timestamp"] = available
    result["confirmation_lag_bars"] = confirmation_lag
    result["deadband"] = event_deadband
    result["label_valid"] = label_valid
    return result


def build_all_reversal_labels() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    label_cfg = cfg["labels"]
    reversal_cfg = cfg["reversal"]
    files = sorted(RAW_DIR.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"CSV-файлы не найдены в {RAW_DIR}")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    parts = []
    total_rows = 0
    valid_rows = 0
    total_events = 0
    bullish_events = 0
    bearish_events = 0
    lags = []

    for file_no, path in enumerate(files, 1):
        df = pd.read_csv(path, usecols=ALLOWED_COLS, dtype={"symbol": str})
        labeled = compute_reversal_labels_for_series(
            df,
            horizon_bars=label_cfg["horizon_bars"],
            vol_window=label_cfg["vol_window"],
            vol_multiplier=label_cfg["vol_multiplier"],
            min_return_pct=label_cfg["min_return_pct"],
            min_state_bars=reversal_cfg["min_state_bars"],
        )
        events = labeled[labeled["reversal"] == 1]
        total_rows += len(labeled)
        valid_rows += int(labeled["label_valid"].sum())
        total_events += len(events)
        bullish_events += int((events["reversal_direction"] == 1).sum())
        bearish_events += int((events["reversal_direction"] == -1).sum())
        lags.extend(events["confirmation_lag_bars"].tolist())
        parts.append(labeled)
        if file_no % 1000 == 0:
            print(f"Разметка reversal: {file_no}/{len(files)}", flush=True)

    full = pd.concat(parts, ignore_index=True)
    full.to_csv(OUTPUT_CSV, index=False, compression="gzip")
    lag_array = np.asarray(lags, dtype=np.float64)
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "timeframe": "1m",
        "method": "causal_deadband_zigzag_with_state_hysteresis",
        "event_definition": {
            "bullish": "SELL_HOLD -> BUY_HOLD at the confirmed lowest close",
            "bearish": "BUY_HOLD -> SELL_HOLD at the confirmed highest close",
            "event_timestamp": "extreme close that starts the opposite stable state",
            "label_available_timestamp": "nominal close of the confirmation bar (open_ts + 60000 ms) whose close crosses the opposite deadband; API delivery latency is not modeled",
            "minimum_state_bars": reversal_cfg["min_state_bars"],
        },
        "deadband": {
            "formula": "max(min_return_pct, rolling_std_1m * sqrt(horizon_bars) * vol_multiplier)",
            "parameters": label_cfg,
        },
        "leakage_controls": {
            "signal_barrier_used": False,
            "cross_day_stitching": False,
            "cross_gap_stitching": False,
            "offline_label_availability_recorded": True,
            "unconfirmed_tail_policy": "exclude bars after the last confirmed reversal; exclude the whole segment if no reversal was confirmed",
            "unconfirmed_tail_assigned_no_turn": False,
        },
        "evaluation": {
            "max_detection_lag_bars": reversal_cfg["max_detection_lag_bars"],
            "prediction_cooldown_bars": reversal_cfg["prediction_cooldown_bars"],
        },
        "stats": {
            "rows": total_rows,
            "valid_rows": valid_rows,
            "events": total_events,
            "bullish_events": bullish_events,
            "bearish_events": bearish_events,
            "events_per_1000_valid_rows": round(1000 * total_events / valid_rows, 6),
            "confirmation_lag_mean_bars": round(float(lag_array.mean()), 4),
            "confirmation_lag_median_bars": round(float(np.median(lag_array)), 4),
            "confirmation_lag_p90_bars": round(float(np.percentile(lag_array, 90)), 4),
            "confirmation_lag_max_bars": int(lag_array.max()),
            "output_artifact": str(OUTPUT_CSV.as_posix()),
        },
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"События reversal: {total_events:,} из {valid_rows:,} валидных строк")
    print(f"Метки: {OUTPUT_CSV}; манифест: {MANIFEST_PATH}")


if __name__ == "__main__":
    build_all_reversal_labels()
