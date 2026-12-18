import json
from pathlib import Path
import numpy as np
import pandas as pd

from src.features.feature_builder import (
    FEATURE_NAMES,
    INPUT_COLUMNS,
    compute_features_for_df,
    compute_features_from_window,
)
from src.infer import run_inference
from src.service.validator import EXPECTED_COLUMNS, WindowValidator


def _make_synthetic_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    ts = 1700000000000 + np.arange(n) * 60_000
    close = 100.0 + np.cumsum(rng.normal(0, 0.2, size=n))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 0.05, size=n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 0.05, size=n))
    volume = rng.uniform(100, 1000, size=n)
    rd_value = rng.normal(0, 1.5, size=n)
    return pd.DataFrame({
        "timestamp": ts,
        "symbol": "TEST",
        "rd_value": rd_value,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })


def test_offline_online_feature_parity_and_no_leakage():
    df = _make_synthetic_df(80)
    offline_df = compute_features_for_df(df)

    # Проверяем на индексе t = 70 (окно [7..70], ровно 64 бара)
    t = 70
    window = df.iloc[t - 63 : t + 1][INPUT_COLUMNS].to_numpy(dtype=np.float64)
    online_vec = compute_features_from_window(window)
    offline_vec = offline_df.iloc[t][FEATURE_NAMES].to_numpy(dtype=np.float64)

    np.testing.assert_allclose(online_vec, offline_vec, rtol=1e-10, atol=1e-10)

    # Проверка отсутствия утечки будущего: меняем бары после t (71..79), признаки на шаге t не должны измениться
    df_modified = df.copy()
    df_modified.loc[71:, "close"] *= 5.0
    df_modified.loc[71:, "rd_value"] += 100.0
    offline_mod = compute_features_for_df(df_modified)
    offline_vec_mod = offline_mod.iloc[t][FEATURE_NAMES].to_numpy(dtype=np.float64)

    np.testing.assert_allclose(offline_vec, offline_vec_mod, rtol=1e-12, atol=1e-12)


def test_gap_invalidates_window_in_df():
    df = _make_synthetic_df(75)
    # Вносим разрыв в 2 минуты между 50 и 51 строкой
    df.loc[51:, "timestamp"] += 60_000
    offline_df = compute_features_for_df(df)
    # Строка 70 захватывает разрыв внутри своего окна 64 баров -> должна быть NaN
    assert offline_df.iloc[70][FEATURE_NAMES].isna().all()


def test_valid_duplicate_and_invalid_inference():
    sample_path = Path("fixtures/sample_window_1m.json")
    if sample_path.exists():
        payload = json.loads(sample_path.read_text(encoding="utf-8"))
    else:
        df = _make_synthetic_df(64)
        payload = {
            "timeframe": "1m",
            "lookbackSteps": 64,
            "featureColumns": EXPECTED_COLUMNS,
            "generatedAt": int(df["timestamp"].iloc[-1]) + 1000,
            "items": [{
                "symbol": "TEST",
                "state": "READY",
                "windowEndTimestamp": int(df["timestamp"].iloc[-1]),
                "features": df[EXPECTED_COLUMNS].to_numpy(dtype=float).tolist(),
            }],
        }

    val = WindowValidator()
    res1 = run_inference(payload, val)
    assert res1[0]["status"] == "OK"
    assert res1[0]["direction_state"] in (-1, 0, 1)

    res2 = run_inference(payload, val)
    assert res2[0]["status"] == "DUPLICATE"
    assert res2[0]["signal"] is None


def test_confidence_threshold_filter_applied():
    """
    Проверяет, что при срабатывании порога уверенности:
    - filter_applied = True
    - direction_state = 0 (NEUTRAL)
    - confidence = вероятность итогового класса (NEUTRAL)
    
    Тест детерминированный и не зависит от .joblib файла.
    """
    from unittest.mock import MagicMock, patch
    import numpy as np
    from src.infer import DirectionInferenceService
    
    # Создаем сервис (без загрузки реальной модели)
    service = DirectionInferenceService()
    
    # Создаем dummy-модель с фиксированными вероятностями
    dummy_model = MagicMock()
    # Вероятности: [SELL_HOLD=0.48, NEUTRAL=0.22, BUY_HOLD=0.30]
    # Максимум = 0.48 (SELL_HOLD), но 0.48 < 0.55 → фильтр сработает
    dummy_model.predict_proba.return_value = np.array([[0.48, 0.22, 0.30]])
    
    # Подменяем bundle на dummy-данные
    service.bundle = {
        "model": dummy_model,
        "classes": [-1, 0, 1],
        "threshold": 0.55,
        "feature_set": "basic",  # не "extended", чтобы пошёл по базовой ветке
    }
    service.confidence_threshold = 0.55
    
    # Мокаем compute_features_from_window, чтобы она возвращала фиксированный вектор
    with patch("src.infer.compute_features_from_window") as mock_compute:
        mock_compute.return_value = np.zeros(29, dtype=np.float32)  # 29 признаков
        
        # Фиксированные входные данные (не случайные!)
        fake_features = np.zeros((64, 6), dtype=np.float64)
        
        # Делаем предсказание
        result = service.predict_window(fake_features)
    
    # Проверяем наличие поля filter_applied
    assert "filter_applied" in result, "Поле filter_applied отсутствует в ответе"
    assert isinstance(result["filter_applied"], bool), "filter_applied должен быть булевым значением"
    
    # Проверяем, что фильтр сработал (max_prob=0.48 < threshold=0.55)
    assert result["filter_applied"] is True, "Фильтр должен был сработать"
    
    # Проверяем, что состояние NEUTRAL (0)
    assert result["direction_state"] == 0, "При сработавшем фильтре состояние должно быть NEUTRAL (0)"
    
    # Проверяем confidence = вероятность итогового класса (NEUTRAL = 0.22)
    assert result["confidence"] == 0.22, f"Confidence должен быть 0.22, получено {result['confidence']}"