# Тесты HTTP API и CLI-режима инференса.
# Без файла модели сервис работает в режиме заглушки, контракт при этом не меняется.

import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from src.infer import main as infer_main
from src.service.app import app
from src.service.validator import EXPECTED_COLUMNS

client = TestClient(app)


def make_payload(end_ts: int, symbol: str = "TEST") -> dict:
    rng = np.random.default_rng(7)
    close = 100.0 + np.cumsum(rng.normal(0, 0.2, 64))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + 0.05
    low = np.minimum(open_, close) - 0.05
    rows = np.column_stack([rng.normal(0, 1, 64), open_, high, low, close, rng.uniform(100, 1000, 64)])
    return {
        "timeframe": "1m",
        "lookbackSteps": 64,
        "featureColumns": EXPECTED_COLUMNS,
        "generatedAt": end_ts + 5_000,
        "items": [{
            "symbol": symbol,
            "state": "READY",
            "windowEndTimestamp": end_ts,
            "features": rows.tolist(),
        }],
    }


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "model_version" in body and "model_loaded" in body


def test_predict_ok_then_duplicate():
    # Уникальная метка времени, чтобы тест не зависел от других запросов к тому же процессу
    payload = make_payload(1_800_000_000_000, symbol="API_DUP")
    first = client.post("/predict", json=payload)
    assert first.status_code == 200
    res = first.json()["results"][0]
    assert res["status"] == "OK"
    assert res["direction_label"] in {"SELL_HOLD", "NEUTRAL", "BUY_HOLD"}

    second = client.post("/predict", json=payload).json()["results"][0]
    assert second["status"] == "DUPLICATE"
    assert second["signal"] is None


def test_predict_bad_envelope():
    payload = make_payload(1_800_000_060_000)
    payload["timeframe"] = "5m"
    res = client.post("/predict", json=payload).json()["results"][0]
    assert res["status"] == "ERROR"

    # Нет обязательного поля items: ответ 422
    del payload["items"]
    assert client.post("/predict", json=payload).status_code == 422


def test_cli_writes_output(tmp_path: Path):
    in_path = tmp_path / "in.json"
    out_path = tmp_path / "out.json"
    in_path.write_text(json.dumps(make_payload(1_800_000_120_000)), encoding="utf-8")
    assert infer_main(["--input", str(in_path), "--output", str(out_path)]) == 0
    result = json.loads(out_path.read_text(encoding="utf-8"))
    assert result[0]["status"] == "OK"


def test_cli_missing_input(tmp_path: Path):
    assert infer_main(["--input", str(tmp_path / "missing.json")]) == 1
