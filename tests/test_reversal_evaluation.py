import numpy as np
import pandas as pd

from src.evaluate_reversal import match_reversal_events, probabilities_to_events


def test_event_matching_is_one_to_one_and_reports_lag():
    events = pd.DataFrame({
        "timestamp": [0, 10 * 60_000, 0],
        "symbol": ["A", "A", "B"],
        "reversal_direction": [1, -1, 1],
    })
    predictions = pd.DataFrame({
        "timestamp": [0, 5 * 60_000, 12 * 60_000, 20 * 60_000, 6 * 60_000],
        "symbol": ["A", "A", "A", "A", "B"],
    })
    metrics, matches = match_reversal_events(events, predictions, max_lag_bars=5)
    assert metrics["tp"] == 2
    assert metrics["fp"] == 3
    assert metrics["fn"] == 1
    assert metrics["precision"] == 0.4
    assert metrics["recall"] == round(2 / 3, 6)
    assert matches["lag_bars"].tolist() == [0.0, 2.0]
    assert metrics["lag_median_bars"] == 1.0


def test_probability_events_use_threshold_crossing_and_cooldown():
    timestamps = np.arange(5) * 60_000
    predictions = probabilities_to_events(
        probabilities=np.array([0.1, 0.8, 0.9, 0.2, 0.9]),
        timestamps=timestamps,
        symbols=np.array(["A"] * 5),
        dates=np.array(["2026-10-01"] * 5),
        threshold=0.7,
        cooldown_bars=10,
    )
    assert predictions["timestamp"].tolist() == [60_000]
