# HTTP-обертка над сервисом инференса (Task 12)
#
# Запуск: uvicorn src.service.app:app --port 8000

from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from pydantic import ValidationError

from src.infer import DirectionInferenceService, run_inference
from src.service.validator import WindowValidator

app = FastAPI(title="MarketScreener direction-state 1m")

# Модель загружаем один раз при старте. Загрузка joblib на каждый запрос заметно медленнее.
service = DirectionInferenceService()
# Один валидатор на процесс: он хранит обработанные ключи, поэтому DUPLICATE работает между запросами.
validator = WindowValidator()


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_version": service.model_version,
        "model_loaded": service.bundle is not None,
    }


@app.post("/predict")
def predict(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        results = run_inference(payload, validator, service)
    except ValidationError as exc:
        # Ошибка схемы конверта: отвечаем 422, как FastAPI для обычных моделей
        raise HTTPException(status_code=422, detail=exc.errors(include_url=False, include_context=False))
    return {"model_version": service.model_version, "results": results}
