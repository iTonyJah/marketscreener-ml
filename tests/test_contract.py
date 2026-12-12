from src.infer import run_inference
from src.service.validator import EXPECTED_COLUMNS, WindowValidator

def _make_valid_features():
    row = [1.5, 100.0, 101.0, 99.0, 100.5, 500.0]
    return [row[:] for _ in range(64)]

def test_valid_and_duplicate_window():
    payload = {
        "timeframe": "1m",
        "lookbackSteps": 64,
        "featureColumns": EXPECTED_COLUMNS,
        "generatedAt": 1700000060000,
        "items": [
            {
                "symbol": "BTCUSDT",
                "state": "READY",
                "windowEndTimestamp": 1700000000000,
                "features": _make_valid_features(),
            }
        ],
    }
    val = WindowValidator()
    res1 = run_inference(payload, val)
    assert res1[0]["status"] == "OK"
    assert res1[0]["direction_label"] == "NEUTRAL"

    res2 = run_inference(payload, val)
    assert res2[0]["status"] == "DUPLICATE"
    assert res2[0]["signal"] is None

def test_invalid_shape_no_signal():
    payload = {
        "timeframe": "1m",
        "lookbackSteps": 64,
        "featureColumns": EXPECTED_COLUMNS,
        "generatedAt": 1700000060000,
        "items": [
            {
                "symbol": "BTCUSDT",
                "state": "READY",
                "windowEndTimestamp": 1700000000000,
                "features": _make_valid_features()[:30],
            }
        ],
    }
    val = WindowValidator()
    res = run_inference(payload, val)
    assert res[0]["status"] == "INVALID"
    assert res[0]["signal"] is None
