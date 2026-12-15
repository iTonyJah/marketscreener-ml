from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.check_rd_value import bar_start_pairs
from src.features.extended_features import (
    FULL_FEATURES,
    SAFE_FEATURES,
    compute_extended_for_df,
    compute_extended_from_window,
)
from src.features.feature_builder import INPUT_COLUMNS
from src.infer import DirectionInferenceService
from src.train_improved import apply_threshold, best_threshold

BAR_MS = 60_000


def make_df(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame({
        "timestamp": 1_790_812_800_000 + np.arange(n) * BAR_MS,
        "symbol": "TEST",
        "rd_value": rng.normal(0, 1, n),
        "open": open_,
        "high": np.maximum(open_, close) * 1.0005,
        "low": np.minimum(open_, close) * 0.9995,
        "close": close,
        "volume": rng.uniform(10, 1000, n),
    })


def test_extended_parity_and_no_future():
    df = make_df()
    t = 90
    offline = compute_extended_for_df(df).loc[t, FULL_FEATURES].astype(float)
    window = df.loc[t - 63:t, INPUT_COLUMNS].to_numpy()
    online = compute_extended_from_window(window, int(df.loc[t, "timestamp"]))
    assert offline.notna().all()
    np.testing.assert_allclose(online, offline, rtol=1e-7, atol=1e-9)

    # Меняем будущие бары: признаки на шаге t не должны измениться
    changed = df.copy()
    changed.loc[t + 1:, INPUT_COLUMNS] *= 3.0
    after = compute_extended_for_df(changed).loc[t, FULL_FEATURES].astype(float)
    np.testing.assert_allclose(after, offline, rtol=1e-12)


def test_safe_set_does_not_depend_on_rd_value():
    df = make_df()
    changed = df.assign(rd_value=df["rd_value"] * 10 + 5)
    a = compute_extended_for_df(df)[SAFE_FEATURES]
    b = compute_extended_for_df(changed)[SAFE_FEATURES]
    pd.testing.assert_frame_equal(a, b)


def test_gap_gives_nan():
    df = make_df()
    df.loc[70:, "timestamp"] += BAR_MS
    assert compute_extended_for_df(df).loc[90, FULL_FEATURES].isna().all()


@pytest.mark.parametrize("leak", [True, False])
def test_rd_check_finds_known_leak(leak):
    # Строим индикатор, который знает закрытие бара 5m, и такой же каузальный
    rng = np.random.default_rng(1)
    n = 20_000
    ts = np.arange(n) * BAR_MS
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.001, n))))
    bar_ret = close.groupby(np.arange(n) // 5).transform("last").pct_change(5, fill_method=None) * 100
    rd = bar_ret if leak else bar_ret.shift(5)
    pairs = bar_start_pairs(pd.DataFrame({"rd_value": rd.to_numpy(), "close": close.to_numpy()}, index=ts), 1, 5)
    corr = pairs["drd"].corr(pairs["same_bar"], method="spearman")
    assert corr > 0.3 if leak else abs(corr) < 0.05


class FixedModel:
    def __init__(self, probs):
        self.probs = probs

    def predict_proba(self, x):
        assert x.shape == (1, len(SAFE_FEATURES))
        return np.array([self.probs])


@pytest.mark.parametrize("probs, state", [([0.5, 0.2, 0.3], 0), ([0.7, 0.2, 0.1], -1)])
def test_service_applies_threshold(tmp_path: Path, probs, state):
    path = tmp_path / "model.joblib"
    joblib.dump({
        "model": FixedModel(probs), "feature_names": SAFE_FEATURES, "feature_set": "extended",
        "threshold": 0.6, "classes": [-1, 0, 1], "model_version": "test",
    }, path)
    df = make_df(64)
    res = DirectionInferenceService(path).predict_window(
        df[INPUT_COLUMNS].to_numpy(), int(df["timestamp"].iloc[-1])
    )
    assert res["direction_state"] == state


def test_best_threshold_hides_weak_signals():
    probs = np.array([[0.5, 0.3, 0.2], [0.8, 0.1, 0.1], [0.1, 0.1, 0.8], [0.1, 0.4, 0.5]])
    y = np.array([0, -1, 1, 0])
    thr, f1 = best_threshold(probs, y)
    assert f1 == 1.0
    np.testing.assert_array_equal(apply_threshold(probs, thr), y)
