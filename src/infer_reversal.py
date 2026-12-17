import json
from pathlib import Path

import joblib
import numpy as np

from src.features.feature_builder import FEATURE_NAMES, compute_features_from_window
from src.features.reversal_features import REVERSAL_FEATURE_NAMES, compute_reversal_features_from_window
from src.service.validator import InferenceEnvelope, WindowValidator
from src.train_reversal import CLASS_NAMES, MODEL_PATH


class ReversalInferenceService:
    def __init__(self, model_path: Path = MODEL_PATH, bundle: dict | None = None):
        if bundle is None:
            if not model_path.exists():
                raise FileNotFoundError(f"Reversal model not found: {model_path}")
            bundle = joblib.load(model_path)
        if bundle.get("classes") != [-1, 0, 1]:
            raise ValueError("Reversal model must provide TURN_DOWN, NO_TURN, TURN_UP")
        self.bundle = bundle
        self.model = bundle["model"]
        self.feature_names = bundle["feature_names"]
        self.model_version = bundle["model_version"]
        self.threshold = float(bundle["threshold"])

    def predict_window(self, features: np.ndarray) -> dict:
        base = compute_features_from_window(features)
        reversal = compute_reversal_features_from_window(features)
        vector_map = dict(zip(FEATURE_NAMES + REVERSAL_FEATURE_NAMES, np.concatenate([base, reversal])))
        vector = np.array(
            [vector_map[name] for name in self.feature_names],
            dtype=np.float32,
        ).reshape(1, -1)
        probabilities = self.model.predict_proba(vector)[0]
        if probabilities.shape != (3,):
            raise ValueError(f"Expected three model probabilities, got {probabilities.shape}")
        turn_down, no_turn, turn_up = (float(value) for value in probabilities)
        direction = 1 if turn_up >= turn_down else -1
        event_score = max(turn_down, turn_up)
        detected = event_score >= self.threshold
        event_class = direction if detected else 0
        return {
            "event_class": event_class,
            "event_label": CLASS_NAMES[event_class + 1],
            "event_detected": detected,
            "event_score": round(event_score, 6),
            "event_probabilities": {
                "TURN_DOWN": round(turn_down, 6),
                "NO_TURN": round(no_turn, 6),
                "TURN_UP": round(turn_up, 6),
            },
            "price": float(features[-1, 4]),
        }


def run_reversal_inference(
    payload: dict,
    validator: WindowValidator,
    service: ReversalInferenceService | None = None,
) -> list:
    srv = service or ReversalInferenceService()
    envelope = InferenceEnvelope(**payload)
    ok, message = validator.validate_envelope(envelope)
    if not ok:
        return [{"status": "ERROR", "reason": message}]
    outputs = []
    for item in envelope.items:
        status, reason = validator.validate_item(
            item,
            envelope.generatedAt,
            srv.model_version,
            envelope.timeframe,
        )
        if status != "READY":
            outputs.append({
                "symbol": item.symbol,
                "timeframe": envelope.timeframe,
                "windowEndTimestamp": item.windowEndTimestamp,
                "model_version": srv.model_version,
                "status": status,
                "reason": reason,
                "event_class": None,
                "event_label": None,
                "event_probabilities": None,
            })
            continue
        prediction = srv.predict_window(np.asarray(item.features, dtype=np.float64))
        outputs.append({
            "symbol": item.symbol,
            "timeframe": envelope.timeframe,
            "windowEndTimestamp": item.windowEndTimestamp,
            "model_version": srv.model_version,
            "status": "OK",
            **prediction,
        })
    return outputs


def main():
    sample_path = Path("fixtures/sample_window_1m.json")
    payload = json.loads(sample_path.read_text(encoding="utf-8"))
    result = run_reversal_inference(payload, WindowValidator())
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
