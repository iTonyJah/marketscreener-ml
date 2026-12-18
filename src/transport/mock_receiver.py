"""Версионированный mock-получатель сигналов MarketScreener (v1).

Реализует контракт передачи результата:
  fixture -> WindowValidator -> feature builder -> модель -> SignalDeliveryPayload -> MockSignalReceiver.

Гарантии:
- Явная версия контракта получателя (`mock-signal-receiver-v1`), `model_version` и `feature_schema_version`.
- При `WARMUP`, `STALE`, `INVALID`, `DUPLICATE`, `ERROR` сигнал не формируется (`signal: null`).
- Идемпотентность по ключу `(symbol, timeframe, windowEndTimestamp, model_version, contract_version)`.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

from pydantic import BaseModel, Field, model_validator

from src.infer import DirectionInferenceService, MODEL_PATH, run_inference
from src.service.validator import WindowValidator

RECEIVER_CONTRACT_VERSION = "mock-signal-receiver-v1"
DEFAULT_FEATURE_SCHEMA_VERSION = "1m-base29-v1"

DeliveryStatus = Literal["OK", "WARMUP", "STALE", "INVALID", "DUPLICATE", "ERROR"]
TurnState = Literal["SELL_HOLD", "NEUTRAL", "BUY_HOLD"]
TurnEvent = Literal["TURN_DOWN", "NO_TURN", "TURN_UP"]


class SignalDeliveryPayload(BaseModel):
    contract_version: str = Field(default=RECEIVER_CONTRACT_VERSION)
    symbol: Optional[str] = None
    timeframe: Optional[str] = None
    windowEndTimestamp: Optional[int] = None
    status: DeliveryStatus
    predicted_turn_event: Optional[TurnEvent] = None
    event_probabilities: Optional[Dict[str, float]] = None
    predicted_turn_state: Optional[TurnState] = None
    state_probabilities: Optional[Dict[str, float]] = None
    model_version: str = "unknown"
    feature_schema_version: str = DEFAULT_FEATURE_SCHEMA_VERSION
    reason: Optional[str] = None
    signal: Optional[Dict[str, Any]] = None
    received_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @model_validator(mode="after")
    def _enforce_no_signal_on_non_ok(self) -> "SignalDeliveryPayload":
        if self.status != "OK":
            if self.signal is not None:
                raise ValueError(f"Signal must be null when status={self.status}")
            if self.predicted_turn_state is not None or self.predicted_turn_event is not None:
                raise ValueError(f"Predicted classes must be null when status={self.status}")
            return self

        if not self.symbol or self.windowEndTimestamp is None:
            raise ValueError("symbol and windowEndTimestamp are required when status=OK")
        if self.signal is None:
            raise ValueError("signal payload is required when status=OK")
        if self.predicted_turn_state is None and self.predicted_turn_event is None:
            raise ValueError("At least one of predicted_turn_state or predicted_turn_event is required")
        return self


def build_delivery_payload(
    inference_item: Dict[str, Any],
    default_feature_schema_version: str = DEFAULT_FEATURE_SCHEMA_VERSION,
) -> SignalDeliveryPayload:
    """Преобразует результат инференса в версионированный payload mock-получателя."""
    status = inference_item.get("status", "ERROR")
    reason = inference_item.get("reason")
    model_version = str(inference_item.get("model_version", "unknown"))
    feature_schema_version = str(
        inference_item.get("feature_schema_version", default_feature_schema_version)
    )

    # Защита от формирования фиктивного сигнала при отсутствии загруженных весов
    if reason == "MODEL_NOT_LOADED":
        status = "ERROR"

    if status != "OK":
        return SignalDeliveryPayload(
            symbol=inference_item.get("symbol"),
            timeframe=inference_item.get("timeframe"),
            windowEndTimestamp=inference_item.get("windowEndTimestamp"),
            status=status,
            model_version=model_version,
            feature_schema_version=feature_schema_version,
            reason=reason or status,
            signal=None,
        )

    predicted_state = inference_item.get("predicted_turn_state") or inference_item.get("direction_label")
    state_probs = inference_item.get("state_probabilities") or inference_item.get("probabilities")
    predicted_event = inference_item.get("predicted_turn_event")
    event_probs = inference_item.get("event_probabilities")

    signal_body: Dict[str, Any] = {
        "predicted_turn_state": predicted_state,
        "predicted_turn_event": predicted_event,
        "direction_state": inference_item.get("direction_state"),
        "confidence": inference_item.get("confidence"),
        "price": inference_item.get("price"),
        "filter_applied": inference_item.get("filter_applied"),
    }

    return SignalDeliveryPayload(
        symbol=inference_item["symbol"],
        timeframe=inference_item.get("timeframe", "1m"),
        windowEndTimestamp=int(inference_item["windowEndTimestamp"]),
        status="OK",
        predicted_turn_event=predicted_event,
        event_probabilities=event_probs,
        predicted_turn_state=predicted_state,
        state_probabilities=state_probs,
        model_version=model_version,
        feature_schema_version=feature_schema_version,
        reason=None,
        signal=signal_body,
    )


class MockSignalReceiver:
    """In-memory версионированный mock-получатель с проверкой контракта и идемпотентностью."""

    def __init__(self, contract_version: str = RECEIVER_CONTRACT_VERSION):
        self.contract_version = contract_version
        self._seen_keys: Set[Tuple[str, str, int, str, str]] = set()
        self.accepted: List[SignalDeliveryPayload] = []
        self.skipped: List[SignalDeliveryPayload] = []
        self.duplicates: List[SignalDeliveryPayload] = []

    def receive(self, raw_payload: Dict[str, Any] | SignalDeliveryPayload) -> Dict[str, Any]:
        payload = (
            raw_payload
            if isinstance(raw_payload, SignalDeliveryPayload)
            else SignalDeliveryPayload(**raw_payload)
        )
        if payload.contract_version != self.contract_version:
            raise ValueError(
                f"Unsupported receiver contract_version: {payload.contract_version} "
                f"(expected {self.contract_version})"
            )

        if payload.status != "OK":
            self.skipped.append(payload)
            return {
                "contract_version": self.contract_version,
                "accepted": False,
                "delivery_status": "NO_SIGNAL_SKIPPED",
                "status": payload.status,
                "reason": payload.reason,
                "signal": None,
            }

        idempotency_key = (
            str(payload.symbol),
            str(payload.timeframe or "1m"),
            int(payload.windowEndTimestamp),
            payload.model_version,
            payload.contract_version,
        )
        if idempotency_key in self._seen_keys:
            self.duplicates.append(payload)
            return {
                "contract_version": self.contract_version,
                "accepted": False,
                "delivery_status": "DUPLICATE_IGNORED",
                "status": "DUPLICATE",
                "idempotency_key": list(idempotency_key),
                "signal": None,
            }

        self._seen_keys.add(idempotency_key)
        self.accepted.append(payload)
        return {
            "contract_version": self.contract_version,
            "accepted": True,
            "delivery_status": "ACCEPTED",
            "status": "OK",
            "idempotency_key": list(idempotency_key),
            "predicted_turn_state": payload.predicted_turn_state,
            "predicted_turn_event": payload.predicted_turn_event,
        }

    def stats(self) -> Dict[str, int]:
        return {
            "accepted": len(self.accepted),
            "skipped_no_signal": len(self.skipped),
            "duplicates_ignored": len(self.duplicates),
        }


def deliver_window_envelope(
    envelope_payload: Dict[str, Any],
    validator: WindowValidator,
    service: DirectionInferenceService,
    receiver: MockSignalReceiver,
) -> List[Dict[str, Any]]:
    """Сквозной прогон: конверт -> валидатор -> фичи/модель -> mock-получатель."""
    inference_outputs = run_inference(envelope_payload, validator=validator, service=service)
    deliveries = []
    for item_out in inference_outputs:
        delivery_payload = build_delivery_payload(item_out)
        ack = receiver.receive(delivery_payload)
        deliveries.append({
            "payload": delivery_payload.model_dump(),
            "ack": ack,
        })
    return deliveries


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Сквозной прогон окна через инференс в версионированный mock-получатель"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("fixtures/sample_window_1m.json"),
        help="входной JSON-конверт окна",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help="путь к артефакту модели .joblib",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="файл для сохранения протокола доставки JSON",
    )
    args = parser.parse_args(argv)

    if not args.input.exists():
        print(f"Входной файл {args.input} не найден")
        return 1

    envelope_payload = json.loads(args.input.read_text(encoding="utf-8"))
    validator = WindowValidator()
    service = DirectionInferenceService(model_path=args.model)
    receiver = MockSignalReceiver()
    deliveries = deliver_window_envelope(envelope_payload, validator, service, receiver)

    report = {
        "contract_version": receiver.contract_version,
        "input": args.input.as_posix(),
        "stats": receiver.stats(),
        "deliveries": deliveries,
    }
    encoded = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output is None:
        print(encoded)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
        print(f"Протокол доставки сохранён в {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())