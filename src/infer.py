import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import yaml

from src.features.extended_features import compute_extended_from_window
from src.features.feature_builder import compute_features_from_window
from src.service.validator import InferenceEnvelope, WindowValidator

MODEL_PATH = Path("artifacts/model_lgbm_1m.joblib")
CONFIG_PATH = Path("configs/config.yaml")
LABEL_MAP = {-1: "SELL_HOLD", 0: "NEUTRAL", 1: "BUY_HOLD"}
DEFAULT_FEATURE_SCHEMA_VERSION = "1m-base29-v1"


class DirectionInferenceService:
    def __init__(self, model_path: Path = MODEL_PATH, config_path: Path = CONFIG_PATH):
        self.model_path = model_path
        self.bundle: Optional[dict] = None
        self.model_version = "unloaded"

        # Загружаем порог уверенности из конфига
        if config_path.exists():
            cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            self.confidence_threshold = float(
                cfg.get("inference", {}).get("confidence_threshold", 0.55)
            )
        else:
            self.confidence_threshold = 0.55

        if self.model_path.exists():
            self.bundle = joblib.load(self.model_path)
            self.model_version = self.bundle.get("model_version", "0.1.0-lgbm-1m")

    @property
    def feature_schema_version(self) -> str:
        if not self.bundle:
            return DEFAULT_FEATURE_SCHEMA_VERSION
        if "feature_schema_version" in self.bundle:
            return str(self.bundle["feature_schema_version"])
        if self.bundle.get("feature_set") == "extended":
            names = self.bundle.get("feature_names", [])
            has_rd = any(str(name).startswith("rd_") for name in names)
            return "1m-extended-full43-v1" if has_rd else "1m-extended-safe30-v1"
        return DEFAULT_FEATURE_SCHEMA_VERSION

    def predict_window(self, features: np.ndarray, window_end_ts: Optional[int] = None) -> dict:
        last_close = float(features[-1, 4])
        if self.bundle is None:
            return {
                "status": "ERROR",
                "reason": "MODEL_NOT_LOADED",
                "signal": None,
                "predicted_turn_state": None,
                "state_probabilities": None,
                "predicted_turn_event": None,
                "event_probabilities": None,
                "price": last_close,
            }

        if self.bundle.get("feature_set") == "extended":
            if window_end_ts is None:
                raise ValueError("Для расширенной модели нужно время последнего бара окна")
            feats = compute_extended_from_window(features, window_end_ts)
            feat_vec = feats[self.bundle["feature_names"]].to_numpy().reshape(1, -1).astype(np.float32)
        else:
            feat_vec = compute_features_from_window(features).reshape(1, -1).astype(np.float32)

        model = self.bundle["model"]
        probs = model.predict_proba(feat_vec)[0]  # порядок классов: [-1, 0, 1]

        # Каузальный фильтр уверенности
        best_idx = int(np.argmax(probs))
        max_prob = float(probs[best_idx])

        # Берем порог: из модели (если есть), иначе из конфига
        threshold = float(self.bundle.get("threshold", self.confidence_threshold))

        filter_applied = False
        final_idx = best_idx

        # Применяем порог ТОЛЬКО к активным классам (индекс != 1, т.е. не NEUTRAL)
        if best_idx != 1 and max_prob < threshold:
            final_idx = 1  # Принудительно NEUTRAL
            filter_applied = True

        state = int(self.bundle["classes"][final_idx])
        label = LABEL_MAP[state]
        # Confidence - это вероятность ИТОГОВОГО выбранного класса
        final_confidence = float(probs[final_idx])
        probs_dict = {
            "SELL_HOLD": round(float(probs[0]), 4),
            "NEUTRAL": round(float(probs[1]), 4),
            "BUY_HOLD": round(float(probs[2]), 4),
        }

        return {
            "direction_state": state,
            "direction_label": label,
            "predicted_turn_state": label,
            "state_probabilities": probs_dict,
            "predicted_turn_event": None,
            "event_probabilities": None,
            "confidence": round(final_confidence, 4),
            "probabilities": probs_dict,
            "price": last_close,
            "filter_applied": filter_applied,
        }


def run_inference(
    payload: dict,
    validator: WindowValidator,
    service: Optional[DirectionInferenceService] = None,
) -> list:
    srv = service or DirectionInferenceService()
    envelope = InferenceEnvelope(**payload)
    ok, msg = validator.validate_envelope(envelope)
    if not ok:
        return [{
            "status": "ERROR",
            "reason": msg,
            "model_version": srv.model_version,
            "feature_schema_version": srv.feature_schema_version,
            "signal": None,
        }]

    outputs = []
    for item in envelope.items:
        status, reason = validator.validate_item(
            item, envelope.generatedAt, srv.model_version, envelope.timeframe
        )
        if status != "READY":
            outputs.append({
                "symbol": item.symbol,
                "timeframe": envelope.timeframe,
                "windowEndTimestamp": item.windowEndTimestamp,
                "model_version": srv.model_version,
                "feature_schema_version": srv.feature_schema_version,
                "status": status,
                "reason": reason,
                "signal": None,
            })
            continue

        if srv.bundle is None:
            outputs.append({
                "symbol": item.symbol,
                "timeframe": envelope.timeframe,
                "windowEndTimestamp": item.windowEndTimestamp,
                "model_version": srv.model_version,
                "feature_schema_version": srv.feature_schema_version,
                "status": "ERROR",
                "reason": "MODEL_NOT_LOADED",
                "signal": None,
            })
            continue

        arr = np.asarray(item.features, dtype=np.float64)
        pred = srv.predict_window(arr, item.windowEndTimestamp)
        outputs.append({
            "symbol": item.symbol,
            "timeframe": envelope.timeframe,
            "windowEndTimestamp": item.windowEndTimestamp,
            "model_version": srv.model_version,
            "feature_schema_version": srv.feature_schema_version,
            "status": "OK",
            **pred,
        })
    return outputs


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Пакетный инференс direction-state 1m по JSON-файлу")
    parser.add_argument("--input", type=Path, default=Path("fixtures/sample_window_1m.json"),
                        help="входной JSON-конверт")
    parser.add_argument("--output", type=Path, default=None,
                        help="файл для результата; без него результат выводится в консоль")
    args = parser.parse_args(argv)

    if not args.input.exists():
        print(f"Входной файл {args.input} не найден")
        return 1

    data = json.loads(args.input.read_text(encoding="utf-8"))
    result_json = json.dumps(run_inference(data, WindowValidator()), indent=2, ensure_ascii=False)
    if args.output is None:
        print(result_json)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result_json, encoding="utf-8")
        print(f"Результат сохранен в {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())