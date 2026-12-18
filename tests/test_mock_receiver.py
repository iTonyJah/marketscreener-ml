import copy
import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from src.features.feature_builder import FEATURE_NAMES
from src.infer import DirectionInferenceService, MODEL_PATH
from src.service.validator import WindowValidator
from src.transport.mock_receiver import (
    MockSignalReceiver,
    RECEIVER_CONTRACT_VERSION,
    SignalDeliveryPayload,
    build_delivery_payload,
    deliver_window_envelope,
)

SAMPLE_FIXTURE = Path("fixtures/sample_window_1m.json")


class _DeterministicModel:
    """Проверяет, что feature builder выдал корректный вектор (1, 29), и возвращает фиксированные вероятности."""

    def __init__(self, probs):
        self._probs = np.asarray([probs], dtype=np.float64)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert X.shape == (1, len(FEATURE_NAMES))
        assert np.all(np.isfinite(X))
        return self._probs


def _load_sample_payload() -> dict:
    return json.loads(SAMPLE_FIXTURE.read_text(encoding="utf-8"))


def _make_mock_service(tmp_path: Path, probs=(0.10, 0.15, 0.75)) -> DirectionInferenceService:
    srv = DirectionInferenceService(model_path=tmp_path / "missing.joblib")
    srv.bundle = {
        "model": _DeterministicModel(probs),
        "feature_names": FEATURE_NAMES,
        "classes": [-1, 0, 1],
        "model_version": "0.1.0-lgbm-1m-test",
        "threshold": 0.55,
    }
    srv.model_version = "0.1.0-lgbm-1m-test"
    return srv


def test_e2e_fixture_to_mock_receiver_success_and_idempotency(tmp_path):
    payload = _load_sample_payload()
    validator = WindowValidator()
    service = _make_mock_service(tmp_path, probs=(0.10, 0.15, 0.75))
    receiver = MockSignalReceiver()

    deliveries = deliver_window_envelope(payload, validator, service, receiver)
    assert len(deliveries) == 1

    delivery = deliveries[0]
    msg = delivery["payload"]
    ack = delivery["ack"]

    assert ack["accepted"] is True
    assert ack["delivery_status"] == "ACCEPTED"
    assert msg["contract_version"] == RECEIVER_CONTRACT_VERSION
    assert msg["status"] == "OK"
    assert msg["symbol"] == "0G"
    assert msg["windowEndTimestamp"] == payload["items"][0]["windowEndTimestamp"]
    assert msg["model_version"] == "0.1.0-lgbm-1m-test"
    assert msg["feature_schema_version"]
    assert msg["predicted_turn_state"] == "BUY_HOLD"
    assert msg["state_probabilities"] == {"SELL_HOLD": 0.1, "NEUTRAL": 0.15, "BUY_HOLD": 0.75}
    assert msg["predicted_turn_event"] is None
    assert msg["event_probabilities"] is None
    assert msg["signal"] is not None
    assert receiver.stats() == {"accepted": 1, "skipped_no_signal": 0, "duplicates_ignored": 0}

    # Повторная доставка того же payload напрямую в receiver должна быть идемпотентной
    dup_ack = receiver.receive(msg)
    assert dup_ack["accepted"] is False
    assert dup_ack["delivery_status"] == "DUPLICATE_IGNORED"
    assert dup_ack["signal"] is None
    assert receiver.stats() == {"accepted": 1, "skipped_no_signal": 0, "duplicates_ignored": 1}

    # Повторный прогон того же конверта через тот же валидатор отсекается как DUPLICATE (no-signal)
    second_deliveries = deliver_window_envelope(payload, validator, service, receiver)
    assert len(second_deliveries) == 1
    assert second_deliveries[0]["payload"]["status"] == "DUPLICATE"
    assert second_deliveries[0]["payload"]["signal"] is None
    assert second_deliveries[0]["ack"]["delivery_status"] == "NO_SIGNAL_SKIPPED"
    assert receiver.stats() == {"accepted": 1, "skipped_no_signal": 1, "duplicates_ignored": 1}


def test_e2e_no_signal_for_warmup_stale_invalid_and_error(tmp_path):
    base = _load_sample_payload()
    service = _make_mock_service(tmp_path)
    receiver = MockSignalReceiver()

    # 1. WARMUP
    warmup = copy.deepcopy(base)
    warmup["items"][0]["state"] = "WARMUP"
    warmup["items"][0]["reason"] = "INSUFFICIENT_BARS"
    res_warmup = deliver_window_envelope(warmup, WindowValidator(), service, receiver)[0]
    assert res_warmup["payload"]["status"] == "WARMUP"
    assert res_warmup["payload"]["signal"] is None
    assert res_warmup["payload"]["predicted_turn_state"] is None
    assert res_warmup["ack"]["accepted"] is False

    # 2. STALE (возраст 20 минут — гарантированно старше и 2-мин, и 15-мин порога)
    stale = copy.deepcopy(base)
    stale["generatedAt"] = stale["items"][0]["windowEndTimestamp"] + 20 * 60_000
    res_stale = deliver_window_envelope(stale, WindowValidator(), service, receiver)[0]
    assert res_stale["payload"]["status"] == "STALE"
    assert res_stale["payload"]["signal"] is None
    assert res_stale["ack"]["accepted"] is False

    # 3. INVALID (нарушение OHLCV: high < close)
    invalid = copy.deepcopy(base)
    invalid["items"][0]["features"][-1][2] = 0.0001
    res_invalid = deliver_window_envelope(invalid, WindowValidator(), service, receiver)[0]
    assert res_invalid["payload"]["status"] == "INVALID"
    assert res_invalid["payload"]["signal"] is None
    assert res_invalid["ack"]["accepted"] is False

    # 4. ERROR (неподдерживаемый таймфрейм на уровне конверта)
    bad_env = copy.deepcopy(base)
    bad_env["timeframe"] = "5m"
    res_err = deliver_window_envelope(bad_env, WindowValidator(), service, receiver)[0]
    assert res_err["payload"]["status"] == "ERROR"
    assert res_err["payload"]["signal"] is None
    assert res_err["ack"]["accepted"] is False

    # 5. ERROR (отсутствуют веса модели -> MODEL_NOT_LOADED не должен порождать сигнал)
    unloaded_service = DirectionInferenceService(model_path=tmp_path / "no_model.joblib")
    res_unloaded = deliver_window_envelope(base, WindowValidator(), unloaded_service, receiver)[0]
    assert res_unloaded["payload"]["status"] == "ERROR"
    assert res_unloaded["payload"]["reason"] == "MODEL_NOT_LOADED"
    assert res_unloaded["payload"]["signal"] is None
    assert res_unloaded["payload"]["predicted_turn_state"] is None
    assert res_unloaded["ack"]["accepted"] is False

    assert receiver.stats() == {"accepted": 0, "skipped_no_signal": 5, "duplicates_ignored": 0}


def test_receiver_rejects_signal_when_status_not_ok():
    with pytest.raises(ValidationError):
        SignalDeliveryPayload(
            symbol="0G",
            timeframe="1m",
            windowEndTimestamp=1790817180000,
            status="WARMUP",
            predicted_turn_state="BUY_HOLD",
            signal={"direction_state": 1},
        )


def test_build_delivery_payload_supports_reversal_fields():
    reversal_out = {
        "symbol": "0G",
        "timeframe": "1m",
        "windowEndTimestamp": 1790817180000,
        "model_version": "0.2.0-reversal-lgbm-1m-3class",
        "feature_schema_version": "1m-reversal44-v1",
        "status": "OK",
        "predicted_turn_event": "TURN_UP",
        "event_probabilities": {"TURN_DOWN": 0.05, "NO_TURN": 0.20, "TURN_UP": 0.75},
        "confidence": 0.75,
        "price": 0.3032,
    }
    payload = build_delivery_payload(reversal_out)
    receiver = MockSignalReceiver()
    ack = receiver.receive(payload)
    assert ack["accepted"] is True
    assert ack["predicted_turn_event"] == "TURN_UP"
    assert payload.event_probabilities["TURN_UP"] == 0.75


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="Real trained 1m model artifact not present")
def test_e2e_with_real_model_artifact():
    payload = _load_sample_payload()
    validator = WindowValidator()
    service = DirectionInferenceService(model_path=MODEL_PATH)
    receiver = MockSignalReceiver()

    deliveries = deliver_window_envelope(payload, validator, service, receiver)
    assert len(deliveries) == 1
    assert deliveries[0]["payload"]["status"] == "OK"
    assert deliveries[0]["payload"]["predicted_turn_state"] in {"SELL_HOLD", "NEUTRAL", "BUY_HOLD"}
    assert deliveries[0]["ack"]["accepted"] is True