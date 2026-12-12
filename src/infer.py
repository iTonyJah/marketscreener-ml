import json
from pathlib import Path
import numpy as np
from src.service.validator import InferenceEnvelope, WindowValidator

MODEL_VERSION = "0.1.0-stub"

def predict_stub(features: np.ndarray) -> dict:
    last_close = float(features[-1, 4])
    return {
        "direction_state": 0,
        "direction_label": "NEUTRAL",
        "confidence": 1.0,
        "probabilities": {"SELL_HOLD": 0.0, "NEUTRAL": 1.0, "BUY_HOLD": 0.0},
        "price": last_close,
    }

def run_inference(payload: dict, validator: WindowValidator) -> list:
    envelope = InferenceEnvelope(**payload)
    ok, msg = validator.validate_envelope(envelope)
    if not ok:
        return [{"status": "ERROR", "reason": msg}]

    outputs = []
    for item in envelope.items:
        status, reason = validator.validate_item(
            item, envelope.generatedAt, MODEL_VERSION, envelope.timeframe
        )
        if status != "READY":
            outputs.append({
                "symbol": item.symbol,
                "timeframe": envelope.timeframe,
                "windowEndTimestamp": item.windowEndTimestamp,
                "model_version": MODEL_VERSION,
                "status": status,
                "reason": reason,
                "signal": None,
            })
            continue

        arr = np.asarray(item.features, dtype=np.float64)
        pred = predict_stub(arr)
        outputs.append({
            "symbol": item.symbol,
            "timeframe": envelope.timeframe,
            "windowEndTimestamp": item.windowEndTimestamp,
            "model_version": MODEL_VERSION,
            "status": "OK",
            **pred,
        })
    return outputs

if __name__ == "__main__":
    sample_path = Path("fixtures/sample_window_1m.json")
    if sample_path.exists():
        data = json.loads(sample_path.read_text(encoding="utf-8"))
        val = WindowValidator()
        print(json.dumps(run_inference(data, val), indent=2, ensure_ascii=False))
