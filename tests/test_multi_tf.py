# Тесты сборки строк и сплита с очисткой (purge) для старших таймфреймов.

import numpy as np
import pandas as pd

from src.data.resample import BAR_MS
from src.features.feature_builder import FEATURE_NAMES
from src.train_multi_tf import build_tf_rows, day_start_ms, split_rows
from tests.test_resample import make_minutes

LABEL_PARAMS = {
    "horizon_bars": 10,
    "vol_window": 30,
    "vol_multiplier": 0.8,
    "min_return_pct": 0.0015,
    "stability_ratio": 0.5,
}


def test_build_tf_rows_columns_and_label_end():
    minutes = 15
    rows = build_tf_rows(make_minutes(200 * minutes, seed=1), minutes, LABEL_PARAMS)
    assert not rows.empty
    assert rows[FEATURE_NAMES].notna().all().all()
    assert set(rows["target"]).issubset({-1, 0, 1})
    # Последний бар метки: t + H, он закрывается через (H + 1) баров после открытия бара t
    assert (rows["label_end_ms"] - rows["timestamp"] == 11 * minutes * BAR_MS).all()


def test_split_purges_rows_that_look_into_next_split():
    # Строки на 1h-барах вокруг границ train / val / test
    tf_ms = 60 * BAR_MS
    ts = np.arange(day_start_ms("2026-10-20"), day_start_ms("2026-10-25"), tf_ms)
    rows = pd.DataFrame({
        "timestamp": ts,
        "date": pd.to_datetime(ts, unit="ms", utc=True).strftime("%Y-%m-%d"),
        "label_end_ms": ts + 11 * tf_ms,
        "target": 0,
    })
    splits = split_rows(rows, "2026-10-20", "2026-10-23")
    val_start = day_start_ms("2026-10-21")
    test_start = day_start_ms("2026-10-24")

    assert (splits["train"]["label_end_ms"] <= val_start).all()
    assert (splits["val"]["label_end_ms"] <= test_start).all()
    # Из 24 часовых баров 20-го числа в train остаются 14: метка бара 13:00 заканчивается ровно в 24:00,
    # а у последних 10 баров метка заходит в val
    assert len(splits["train"]) == 24 - 10
    assert (splits["test"]["date"] > "2026-10-23").all()
    # Выборки не пересекаются
    idx = [set(s.index) for s in splits.values()]
    assert not (idx[0] & idx[1]) and not (idx[1] & idx[2]) and not (idx[0] & idx[2])


def test_confidence_threshold():
    from src.tune_multi_tf import apply_threshold, best_threshold

    # Столбцы: [-1, 0, 1]
    probs = np.array([
        [0.50, 0.20, 0.30],  # SELL с уверенностью 0.50
        [0.10, 0.20, 0.70],  # BUY с уверенностью 0.70
        [0.20, 0.60, 0.20],  # NEUTRAL
        [0.80, 0.10, 0.10],  # сильный SELL
    ])
    assert list(apply_threshold(probs, 0.0)) == [-1, 1, 0, -1]
    # Порог 0.6: слабый SELL становится NEUTRAL, сильный BUY остается
    assert list(apply_threshold(probs, 0.6)) == [0, 1, 0, -1]

    # Если истинный класс первой строки NEUTRAL, лучший порог должен убрать слабый SELL
    thr, f1 = best_threshold(probs, np.array([0, 1, 0, -1]))
    assert 0.5 < thr <= 0.7
    assert f1 == 1.0
