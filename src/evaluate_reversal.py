import numpy as np
import pandas as pd

BAR_MS = 60_000


def probabilities_to_events(
    probabilities: np.ndarray,
    timestamps: np.ndarray,
    symbols: np.ndarray,
    dates: np.ndarray,
    threshold: float,
    cooldown_bars: int,
    directions: np.ndarray | None = None,
) -> pd.DataFrame:
    probability_array = np.asarray(probabilities, dtype=np.float64)
    direction_aware = probability_array.ndim == 2
    if direction_aware:
        if probability_array.shape[1] != 3:
            raise ValueError(f"Expected three class probabilities, got {probability_array.shape}")
        turn_down = probability_array[:, 0]
        turn_up = probability_array[:, 2]
        scores = np.maximum(turn_down, turn_up)
        event_directions = np.where(turn_up >= turn_down, 1, -1)
    else:
        scores = probability_array
        event_directions = (
            np.zeros(len(scores), dtype=np.int8)
            if directions is None else np.asarray(directions, dtype=np.int8)
        )
    frame = pd.DataFrame({
        "timestamp": np.asarray(timestamps, dtype=np.int64),
        "symbol": np.asarray(symbols),
        "date": np.asarray(dates),
        "probability": scores,
        "reversal_direction": event_directions,
    }).sort_values(["symbol", "date", "timestamp"])
    outputs = []
    for (symbol, date), group in frame.groupby(["symbol", "date"], sort=False):
        previous_active = False
        last_emitted = None
        for row in group.itertuples(index=False):
            active = row.probability >= threshold
            if (
                active and not previous_active
                and (last_emitted is None or row.timestamp - last_emitted > cooldown_bars * BAR_MS)
            ):
                outputs.append({
                    "timestamp": int(row.timestamp),
                    "symbol": symbol,
                    "date": date,
                    "probability": float(row.probability),
                    "reversal_direction": int(row.reversal_direction),
                })
                last_emitted = row.timestamp
            previous_active = active
    return pd.DataFrame(
        outputs,
        columns=["timestamp", "symbol", "date", "probability", "reversal_direction"],
    )


def match_reversal_events(
    events: pd.DataFrame,
    predictions: pd.DataFrame,
    max_lag_bars: int,
) -> tuple[dict, pd.DataFrame]:
    matches = []
    direction_aware = (
        "reversal_direction" in predictions
        and bool((predictions["reversal_direction"] != 0).any())
    )
    event_groups = {
        symbol: group.sort_values("timestamp")
        for symbol, group in events.groupby("symbol", sort=False)
    }
    prediction_groups = {
        symbol: group.sort_values("timestamp").reset_index(drop=True)
        for symbol, group in predictions.groupby("symbol", sort=False)
    }
    for symbol, event_group in event_groups.items():
        if symbol not in prediction_groups:
            continue
        prediction_group = prediction_groups[symbol]
        prediction_ts = prediction_group["timestamp"].to_numpy(dtype=np.int64)
        prediction_directions = (
            prediction_group["reversal_direction"].to_numpy(dtype=np.int8)
            if "reversal_direction" in prediction_group else np.zeros(len(prediction_group), dtype=np.int8)
        )
        used = np.zeros(len(prediction_group), dtype=bool)
        prediction_idx = 0
        for event in event_group.itertuples(index=False):
            while prediction_idx < len(prediction_group) and prediction_ts[prediction_idx] < event.timestamp:
                prediction_idx += 1
            candidate = prediction_idx
            while candidate < len(prediction_group):
                lag = (prediction_ts[candidate] - event.timestamp) / BAR_MS
                if lag > max_lag_bars:
                    break
                direction_matches = (
                    not direction_aware
                    or prediction_directions[candidate] == event.reversal_direction
                )
                if not used[candidate] and direction_matches:
                    break
                candidate += 1
            if candidate >= len(prediction_group):
                break
            lag = (prediction_ts[candidate] - event.timestamp) / BAR_MS
            if lag > max_lag_bars:
                continue
            used[candidate] = True
            matches.append({
                "symbol": symbol,
                "event_timestamp": int(event.timestamp),
                "prediction_timestamp": int(prediction_ts[candidate]),
                "reversal_direction": int(event.reversal_direction),
                "lag_bars": float(lag),
            })
            prediction_idx = candidate + 1

    match_df = pd.DataFrame(matches)
    tp = len(match_df)
    prediction_count = len(predictions)
    event_count = len(events)
    precision = tp / prediction_count if prediction_count else 0.0
    recall = tp / event_count if event_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    lag_values = match_df["lag_bars"].to_numpy(dtype=np.float64) if tp else np.array([])
    result = {
        "events": int(event_count),
        "predictions": int(prediction_count),
        "tp": int(tp),
        "fp": int(prediction_count - tp),
        "fn": int(event_count - tp),
        "precision": round(float(precision), 6),
        "recall": round(float(recall), 6),
        "f1": round(float(f1), 6),
        "direction_aware": direction_aware,
        "lag_mean_bars": round(float(lag_values.mean()), 4) if tp else None,
        "lag_median_bars": round(float(np.median(lag_values)), 4) if tp else None,
        "lag_p90_bars": round(float(np.percentile(lag_values, 90)), 4) if tp else None,
        "lag_max_bars": round(float(lag_values.max()), 4) if tp else None,
        "by_direction": {},
    }
    for direction, name in ((1, "bullish"), (-1, "bearish")):
        direction_events = events[events["reversal_direction"] == direction]
        direction_matches = match_df[match_df["reversal_direction"] == direction] if tp else match_df
        direction_recall = len(direction_matches) / len(direction_events) if len(direction_events) else 0.0
        direction_lags = direction_matches["lag_bars"].to_numpy(dtype=np.float64) if len(direction_matches) else np.array([])
        result["by_direction"][name] = {
            "events": int(len(direction_events)),
            "tp": int(len(direction_matches)),
            "fn": int(len(direction_events) - len(direction_matches)),
            "recall": round(float(direction_recall), 6),
            "lag_median_bars": round(float(np.median(direction_lags)), 4) if len(direction_lags) else None,
        }
    return result, match_df
