# Тесты ресемплинга в старшие таймфреймы: корректность OHLCV, полные бары,
# отсутствие утечки будущего и совпадение online/offline признаков.

import numpy as np
import pandas as pd
import pytest

from src.data.resample import BAR_MS, LOOKBACK_STEPS, OnlineAggregator, build_online_window, resample_bars
from src.features.feature_builder import FEATURE_NAMES, compute_features_for_df, compute_features_from_window
from src.labels.build_labels import compute_labels_for_series

# Полночь UTC, чтобы границы старших баров были предсказуемы
DAY0 = 1_790_812_800_000


def make_minutes(n: int, seed: int = 0, start: int = DAY0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    return pd.DataFrame({
        "timestamp": start + np.arange(n) * BAR_MS,
        "symbol": "TEST",
        "rd_value": rng.normal(0, 1, n).cumsum(),
        "open": open_,
        "high": np.maximum(open_, close) * (1 + rng.uniform(0, 0.001, n)),
        "low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.001, n)),
        "close": close,
        "volume": rng.uniform(0, 100, n),
        "signal_barrier": rng.integers(-1, 2, n),
    })


def test_ohlcv_aggregation():
    df = make_minutes(30)
    bars = resample_bars(df, 15)
    assert len(bars) == 2
    first = df.iloc[:15]
    row = bars.iloc[0]
    assert row["timestamp"] == DAY0
    assert row["close_time"] == DAY0 + 15 * BAR_MS
    assert row["open"] == first["open"].iloc[0]
    assert row["high"] == first["high"].max()
    assert row["low"] == first["low"].min()
    assert row["close"] == first["close"].iloc[-1]
    assert row["rd_value"] == first["rd_value"].iloc[-1]
    assert row["volume"] == pytest.approx(first["volume"].sum())


def test_rd_aggregates():
    df = make_minutes(30, seed=8)
    bars = resample_bars(df, 15)
    for i, row in bars.iterrows():
        rd = df["rd_value"].iloc[i * 15:(i + 1) * 15]
        assert row["rd_open"] == rd.iloc[0]
        assert row["rd_high"] == rd.max()
        assert row["rd_low"] == rd.min()
        assert row["rd_close"] == rd.iloc[-1]
    # rd_value остается закрытием индикатора, чтобы 29 признаков не изменились
    pd.testing.assert_series_equal(bars["rd_value"], bars["rd_close"], check_names=False)


def test_incomplete_bar_is_dropped():
    df = make_minutes(60)
    # Убираем одну минуту во втором 15-минутном интервале
    df = df.drop(index=20)
    bars = resample_bars(df, 15)
    assert list(bars["timestamp"]) == [DAY0, DAY0 + 30 * BAR_MS, DAY0 + 45 * BAR_MS]


def test_daily_bar_matches_utc_day():
    df = make_minutes(2 * 1440 + 100, start=DAY0)
    bars = resample_bars(df, 1440)
    # Третьи сутки неполные, поэтому дневных баров два
    assert list(bars["timestamp"]) == [DAY0, DAY0 + 1440 * BAR_MS]


def test_no_future_leakage_on_truncation():
    # Бары, которые закрыты к моменту t, не зависят от того, есть ли данные после t
    df = make_minutes(600, seed=1)
    full = resample_bars(df, 15)
    for cut in (DAY0 + 37 * BAR_MS, DAY0 + 300 * BAR_MS, DAY0 + 451 * BAR_MS):
        known = df[df["timestamp"] + BAR_MS <= cut]
        partial = resample_bars(known, 15)
        # Незакрытый интервал не должен попасть в выход
        assert (partial["close_time"] <= cut).all()
        expected = full[full["close_time"] <= cut].reset_index(drop=True)
        pd.testing.assert_frame_equal(partial, expected)


def test_future_changes_do_not_affect_closed_bars():
    df = make_minutes(300, seed=2)
    base = resample_bars(df, 60)
    changed = df.copy()
    future = changed["timestamp"] >= DAY0 + 120 * BAR_MS
    changed.loc[future, ["open", "high", "low", "close"]] *= 2.0
    changed.loc[future, "volume"] += 1000.0
    after = resample_bars(changed, 60)
    pd.testing.assert_frame_equal(base.iloc[:2], after.iloc[:2])


def test_signal_barrier_ignored():
    df = make_minutes(120, seed=3)
    other = df.copy()
    other["signal_barrier"] = 99
    pd.testing.assert_frame_equal(resample_bars(df, 5), resample_bars(other, 5))


def test_online_window_matches_offline_features():
    minutes = 5
    df = make_minutes((LOOKBACK_STEPS + 20) * minutes, seed=4)
    bars = resample_bars(df, minutes)
    offline = compute_features_for_df(bars, bar_ms=minutes * BAR_MS)

    # Момент времени в середине бара: последним закрытым должен быть предыдущий бар
    idx = LOOKBACK_STEPS + 10
    now = int(bars["close_time"].iloc[idx]) + 2 * BAR_MS
    window = build_online_window(df, minutes, now)
    assert window is not None
    online = compute_features_from_window(window)
    np.testing.assert_allclose(online, offline.loc[idx, FEATURE_NAMES].to_numpy(dtype=float), rtol=1e-9, atol=1e-12)


def test_online_window_warmup_and_gap():
    minutes = 5
    df = make_minutes((LOOKBACK_STEPS + 20) * minutes, seed=5)
    # Прогрев: закрытых баров меньше 64
    assert build_online_window(df, minutes, DAY0 + 30 * minutes * BAR_MS) is None
    # Разрыв в минутах делает один бар неполным, окно из 64 баров через него не собирается
    gapped = df.drop(index=range(50 * minutes + 1, 50 * minutes + 3))
    end = DAY0 + (LOOKBACK_STEPS + 20) * minutes * BAR_MS
    assert build_online_window(gapped, minutes, end) is None


def feed(agg: OnlineAggregator, df: pd.DataFrame) -> None:
    # Каждая минута приходит в момент своего закрытия
    for row in df.to_dict("records"):
        agg.add_minute(row, now_ms=row["timestamp"] + BAR_MS)


def test_aggregator_restart_gives_same_windows(tmp_path):
    minutes = 5
    df = make_minutes((LOOKBACK_STEPS + 10) * minutes, seed=9)
    # Останавливаемся в середине бара, чтобы проверить и незакрытый бар
    stop = (LOOKBACK_STEPS - 1) * minutes + 2
    whole = OnlineAggregator("TEST", minutes)
    feed(whole, df.iloc[:stop])
    assert whole.get_window(DAY0 + stop * BAR_MS) is None  # прогрев: 63 закрытых бара

    path = tmp_path / "state.json"
    whole.save_state(path)
    restored = OnlineAggregator.load_state(path)
    # После перезапуска источник может повторить последнюю минуту
    repeated = df.iloc[stop - 1].to_dict()
    assert restored.add_minute(repeated, now_ms=DAY0 + stop * BAR_MS) is False

    ready = 0
    for i in range(stop, len(df)):
        now = DAY0 + (i + 1) * BAR_MS
        for agg in (whole, restored):
            assert agg.add_minute(df.iloc[i].to_dict(), now_ms=now)
        expected = build_online_window(df, minutes, now)
        a, b = whole.get_window(now), restored.get_window(now)
        if expected is None:
            assert a is None and b is None
        else:
            np.testing.assert_array_equal(a, expected)
            np.testing.assert_array_equal(b, expected)
            ready += 1
    assert ready > 0
    # Лишняя история не накапливается
    assert len(restored._rows) <= (LOOKBACK_STEPS + 1) * minutes


def test_aggregator_gap_and_unclosed_minute():
    minutes = 5
    n = (LOOKBACK_STEPS + 5) * minutes
    df = make_minutes(n, seed=10)
    end = DAY0 + n * BAR_MS
    # Нет одной минуты последнего закрытого бара: старое окно отдавать нельзя
    agg = OnlineAggregator("TEST", minutes)
    feed(agg, df.drop(index=n - 2))
    assert agg.get_window(end) is None
    # Минута пришла с опозданием: окно снова полное
    assert agg.add_minute(df.iloc[n - 2].to_dict(), now_ms=end)
    assert agg.get_window(end) is not None
    # Незакрытая минута не принимается
    future = df.iloc[-1].to_dict() | {"timestamp": end}
    assert agg.add_minute(future, now_ms=end + 30_000) is False


def test_features_and_labels_respect_bar_size():
    minutes = 15
    tf_ms = minutes * BAR_MS
    bars = resample_bars(make_minutes(150 * minutes, seed=6), minutes)
    assert len(bars) == 150
    feats = compute_features_for_df(bars, bar_ms=tf_ms)
    # С правильной длиной бара окно валидно с 64-го бара
    assert feats[FEATURE_NAMES].iloc[LOOKBACK_STEPS - 1:].notna().all().all()

    labels = compute_labels_for_series(bars, horizon_bars=10, bar_ms=tf_ms)
    assert labels["target"].iloc[30:140].notna().all()
    assert labels["target"].iloc[140:].isna().all()
    # Допущение: номинальное закрытие подтверждающего бара t + horizon_bars наступает через (horizon_bars + 1) * tf_ms
    assert (labels["label_available_timestamp"].dropna() - labels["timestamp"][labels["target"].notna()] == (10 + 1) * tf_ms).all()

    # Пропуск одного старшего бара: метки, чей горизонт его пересекает, невалидны
    gapped = bars.drop(index=100).reset_index(drop=True)
    labels_gap = compute_labels_for_series(gapped, horizon_bars=10, bar_ms=tf_ms)
    assert labels_gap["target"].iloc[90:100].isna().all()
