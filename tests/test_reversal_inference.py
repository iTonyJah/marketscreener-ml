import copy
import json
from pathlib import Path

import numpy as np

from src.features.feature_builder import FEATURE_NAMES
from src.features.reversal_features import REVERSAL_FEATURE_NAMES
from src.infer_reversal import ReversalInferenceService, run_reversal_inference
from src.service.validator import WindowValidator


class DummyReversalModel:
    def __init__(self):
        self.calls = 0

    def predict_proba(self, X):
        self.calls += 1
        return np.tile(np.array([[0.1, 0.1, 0.8]]), (len(X), 1))


def service_with_dummy():
    model = DummyReversalModel()
    service = ReversalInferenceService(bundle={
        "model": model,
        "feature_names": FEATURE_NAMES + REVERSAL_FEATURE_NAMES,
        "classes": [-1, 0, 1],
        "model_version": "test-reversal-3class",
        "threshold": 0.6,
    })
    return service, model


def fixture_payload():
    return json.loads(Path("fixtures/sample_window_1m.json").read_text(encoding="utf-8"))


def test_reversal_inference_returns_three_class_probabilities():
    service, model = service_with_dummy()
    result = run_reversal_inference(fixture_payload(), WindowValidator(), service)[0]
    assert result["status"] == "OK"
    assert result["event_class"] == 1
    assert result["event_label"] == "TURN_UP"
    assert result["event_probabilities"] == {
        "TURN_DOWN": 0.1,
        "NO_TURN": 0.1,
        "TURN_UP": 0.8,
    }
    assert model.calls == 1


def test_reversal_inference_handles_warmup_stale_invalid_and_duplicate():
    payload = fixture_payload()
    service, model = service_with_dummy()
    validator = WindowValidator()
    assert run_reversal_inference(payload, validator, service)[0]["status"] == "OK"
    duplicate = run_reversal_inference(payload, validator, service)[0]
    assert duplicate["status"] == "DUPLICATE"
    assert duplicate["event_probabilities"] is None

    warmup_payload = copy.deepcopy(payload)
    warmup_payload["items"][0]["state"] = "NOT_READY"
    warmup = run_reversal_inference(warmup_payload, WindowValidator(), service)[0]
    assert warmup["status"] == "WARMUP"

    stale_payload = copy.deepcopy(payload)
    stale_payload["generatedAt"] = stale_payload["items"][0]["windowEndTimestamp"] + 120_001
    stale = run_reversal_inference(stale_payload, WindowValidator(), service)[0]
    assert stale["status"] == "STALE"

    invalid_payload = copy.deepcopy(payload)
    invalid_payload["items"][0]["features"] = invalid_payload["items"][0]["features"][:-1]
    invalid = run_reversal_inference(invalid_payload, WindowValidator(), service)[0]
    assert invalid["status"] == "INVALID"
    assert model.calls == 1
