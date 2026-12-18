import numpy as np
import pandas as pd

from src.features.reversal_features import (
    INPUT_COLUMNS,
    REVERSAL_FEATURE_NAMES,
    compute_reversal_features_for_df,
    compute_reversal_features_from_window,
)
from src.labels.build_reversal_labels import compute_reversal_labels_for_series


def price_frame(prices):
    return pd.DataFrame({
        "timestamp": 1_700_000_000_000 + np.arange(len(prices)) * 60_000,
        "symbol": "TEST",
        "close": np.asarray(prices, dtype=float),
    })


def test_deadband_reversal_labels_record_extreme_and_confirmation():
    df = price_frame([100, 100, 100, 100, 100, 102, 103, 101, 99, 100, 102, 103])
    result = compute_reversal_labels_for_series(
        df,
        vol_window=4,
        min_return_pct=0.01,
        vol_multiplier=0.0,
        min_state_bars=2,
    )
    events = result[result["reversal"] == 1]
    assert events["reversal_direction"].tolist() == [-1, 1]
    assert events.index.tolist() == [6, 8]
    assert (events["label_available_timestamp"] > events["timestamp"]).all()
    assert events["confirmation_lag_bars"].tolist() == [1, 1]
    assert not result.loc[10:, "label_valid"].any()
    # Допущение: номинальное закрытие подтверждающего бара наступает через (confirmation_lag_bars + 1) * 60_000 мс
    np.testing.assert_array_equal(
        events["label_available_timestamp"] - events["timestamp"],
        (events["confirmation_lag_bars"] + 1) * 60_000,
    )


def test_reversal_labeling_resets_at_time_gap():
    df = price_frame([100, 100, 100, 100, 100, 102, 103, 101, 99, 100, 102, 103])
    df.loc[6:, "timestamp"] += 60_000
    result = compute_reversal_labels_for_series(
        df,
        vol_window=4,
        min_return_pct=0.01,
        min_state_bars=2,
    )
    assert result["reversal"].sum() == 0
    assert not result["label_valid"].any()



def test_reversal_features_do_not_use_future_bars():
    df = price_frame(100 + np.cumsum(np.linspace(0.01, 0.8, 80)))
    df["open"] = df["close"].shift(1).fillna(df["close"])
    df["high"] = df[["open", "close"]].max(axis=1) + 0.1
    df["low"] = df[["open", "close"]].min(axis=1) - 0.1
    df["volume"] = 100 + np.arange(len(df))
    df["rd_value"] = np.linspace(-2, 2, len(df))
    original = compute_reversal_features_for_df(df)
    changed = df.copy()
    changed.loc[71:, "close"] *= 3
    changed.loc[71:, "high"] *= 4
    changed.loc[71:, "low"] *= 0.2
    changed.loc[71:, "rd_value"] += 100
    modified = compute_reversal_features_for_df(changed)
    np.testing.assert_allclose(
        original.loc[70, REVERSAL_FEATURE_NAMES].to_numpy(dtype=float),
        modified.loc[70, REVERSAL_FEATURE_NAMES].to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
    )



def test_reversal_online_offline_feature_parity():
    close = 100 + np.cumsum(np.linspace(0.01, 0.8, 80))
    df = price_frame(close)
    df["open"] = df["close"].shift(1).fillna(df["close"])
    df["high"] = df[["open", "close"]].max(axis=1) + 0.1
    df["low"] = df[["open", "close"]].min(axis=1) - 0.1
    df["volume"] = 100 + np.arange(len(df))
    df["rd_value"] = np.linspace(-2, 2, len(df))
    offline = compute_reversal_features_for_df(df)
    window = df.iloc[7:71][INPUT_COLUMNS].to_numpy(dtype=np.float64)
    online = compute_reversal_features_from_window(window)
    np.testing.assert_allclose(
        online,
        offline.loc[70, REVERSAL_FEATURE_NAMES].to_numpy(dtype=np.float64),
        rtol=1e-12,
        atol=1e-12,
    )
