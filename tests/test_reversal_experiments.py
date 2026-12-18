import numpy as np
import pandas as pd

from experiments.reversal.core import StudyEvaluator, build_context, resample_ohlcv
from experiments.reversal.run import structure_signals


def make_minutes(n=10):
    ts = 1_700_000_100_000 + np.arange(n) * 60_000
    close = 100 + np.arange(n, dtype=float)
    return pd.DataFrame({
        "timestamp": ts,
        "symbol": "TEST",
        "open": close - 0.5,
        "high": close + 1,
        "low": close - 1,
        "close": close,
        "volume": np.arange(n) + 1,
        "rd_value": np.arange(n) * 0.1,
    })


def test_resample_ohlcv_uses_complete_buckets_only():
    df = make_minutes(10)
    result = resample_ohlcv(df, 5)
    assert len(result) == 2
    assert result.iloc[0]["open"] == df.iloc[0]["open"]
    assert result.iloc[0]["high"] == df.iloc[:5]["high"].max()
    assert result.iloc[0]["low"] == df.iloc[:5]["low"].min()
    assert result.iloc[0]["close"] == df.iloc[4]["close"]
    assert result.iloc[0]["volume"] == df.iloc[:5]["volume"].sum()
    assert result.iloc[0]["rd_value"] == df.iloc[4]["rd_value"]

    incomplete = df.drop(index=4).reset_index(drop=True)
    result = resample_ohlcv(incomplete, 5)
    assert len(result) == 1
    assert result.iloc[0]["timestamp"] == df.iloc[9]["timestamp"]


def test_confirmed_pivot_signals_do_not_change_from_later_bars():
    df = resample_ohlcv(make_minutes(400), 5)
    ctx = build_context(df)
    original = structure_signals(df, ctx)
    changed = df.copy()
    changed.loc[61:, "high"] *= 10
    changed.loc[61:, "low"] *= 0.1
    modified = structure_signals(changed, build_context(changed))
    for variant in original:
        np.testing.assert_array_equal(original[variant][0][60], modified[variant][0][60])
        np.testing.assert_array_equal(original[variant][1][60], modified[variant][1][60])


def test_evaluator_rejects_signal_with_gap_inside_history():
    df = resample_ohlcv(make_minutes(500), 5)
    df.loc[65:, "timestamp"] += 300_000
    bull = np.zeros(len(df), dtype=bool)
    bear = np.zeros(len(df), dtype=bool)
    bull[70] = True
    evaluator = StudyEvaluator(horizons=(1,))
    evaluator.add("2026-10-01", df, {"test": (bull, bear)})
    assert not evaluator.records
