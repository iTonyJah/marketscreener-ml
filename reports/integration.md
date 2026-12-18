# Integration Report: Контракт инференса 1m и mock-получатель

## 1. Точка входа и формат конверта (`model-window-64x6-v1`)
Инференс реализован в модуле `src/infer.py` (`DirectionInferenceService` + `run_inference`) поверх валидатора `src/service/validator.py` (`WindowValidator`).

### Ожидаемый входной JSON:
- `contractVersion`: `"model-window-64x6-v1"` (опционально для обратной совместимости; если передан, проверяется строгое совпадение)
- `timeframe`: строго `"1m"`
- `lookbackSteps`: строго `64`
- `featureColumns`: `["rd_value", "open", "high", "low", "close", "volume"]`
- `generatedAt`: время формирования пакета (UTC, мс)
- `items`: список объектов с полями:
  - обязательные: `symbol`, `state`, `windowEndTimestamp`, `features` (`[64][6]`);
  - расширенные поля `model-window-64x6-v1`: `windowStartTimestamp`, `pointsCollected`, `expectedPoints`, `reason`.

> **Время свечей и свежесть (по ответам заказчика от 16.12.2026):** `windowEndTimestamp` — время открытия последней минуты в UTC (мс), её расчётное закрытие наступает через `60 000` мс. Допустимый предел устаревания — `max_staleness_ms = 900 000` мс (15 минут, читается из `configs/config.yaml`). При подключении к live API v1 сырой ответ сохраняется вместе с `received_at_utc` для воспроизводимости.

## 2. Обработка граничных состояний, идемпотентность и отказ без весов
Перед вызовом модели каждое окно проходит каскад проверок (при любом отказе или пропуске сигнал не формируется — `signal: null`):
1. `state == "STALE"` -> статус `STALE`, `signal: null`; любое другое `state != "READY"` -> статус `WARMUP`, `signal: null`.
2. Повторный ключ `(symbol, timeframe, windowEndTimestamp, model_version)` -> статус `DUPLICATE`, `signal: null` (защита от дублирования сигналов).
3. `(generatedAt - windowEndTimestamp) > max_staleness_ms` (`900 000` мс) -> статус `STALE`, `signal: null` (**проверяется независимо от `state == "READY"`**).
4. Нарушение метаданных `model-window-64x6-v1` (`expectedPoints != 64`, `pointsCollected != 64`, шаг между `windowStartTimestamp` и `windowEndTimestamp` не равен `63 * 60 000` мс), размерности `(64, 6)`, наличие `NaN/Inf` или нарушение целостности свечи (`high < max(open, close)`, `low > min(open, close)`, `volume < 0`) -> статус `INVALID`, `signal: null`.
5. Отсутствие файла весов модели (`self.bundle is None`) -> диагностический отказ `status: "ERROR"`, `reason: "MODEL_NOT_LOADED"`, `signal: null` (**фиктивный сигнал `NEUTRAL` не генерируется**).

### Примеры ответов (`src/infer.py`)

**Успешный ответ (`OK`):**
```json
{
  "symbol": "0G",
  "timeframe": "1m",
  "windowEndTimestamp": 1790817180000,
  "model_version": "0.1.0-lgbm-1m",
  "feature_schema_version": "1m-base29-v1",
  "status": "OK",
  "direction_state": 0,
  "direction_label": "NEUTRAL",
  "predicted_turn_state": "NEUTRAL",
  "state_probabilities": {
    "SELL_HOLD": 0.1918,
    "NEUTRAL": 0.3806,
    "BUY_HOLD": 0.4276
  },
  "predicted_turn_event": null,
  "event_probabilities": null,
  "confidence": 0.3806,
  "probabilities": {
    "SELL_HOLD": 0.1918,
    "NEUTRAL": 0.3806,
    "BUY_HOLD": 0.4276
  },
  "price": 0.3032,
  "filter_applied": true
}
```

**Пропуск (`WARMUP`):**
```json
{
  "symbol": "0G",
  "timeframe": "1m",
  "windowEndTimestamp": 1790817180000,
  "model_version": "0.1.0-lgbm-1m",
  "feature_schema_version": "1m-base29-v1",
  "status": "WARMUP",
  "reason": "Upstream state is WARMUP: Not enough history",
  "signal": null
}
```

**Пропуск (`STALE` > 15 мин):**
```json
{
  "symbol": "0G",
  "timeframe": "1m",
  "windowEndTimestamp": 1790817180000,
  "model_version": "0.1.0-lgbm-1m",
  "feature_schema_version": "1m-base29-v1",
  "status": "STALE",
  "reason": "Window timestamp is too old",
  "signal": null
}
```

**Ошибка (`ERROR` — отсутствуют веса модели):**
```json
{
  "symbol": "0G",
  "timeframe": "1m",
  "windowEndTimestamp": 1790817180000,
  "model_version": "unloaded",
  "feature_schema_version": "1m-base29-v1",
  "status": "ERROR",
  "reason": "MODEL_NOT_LOADED",
  "signal": null
}
```

## 3. Проверка совместимости и версионированный mock-получатель
- Эталонная фикстура в формате `model-window-64x6-v1` сохранена в `fixtures/sample_window_1m.json` (перегенерация: `python -m src.data.make_fixtures`), негативные фикстуры (`warmup`, `stale`, `invalid_ohlcv`, `nan`) также лежат в `fixtures/`.
- Версионированный mock-получатель реализован в `src/transport/mock_receiver.py` (`contract_version: "mock-signal-receiver-v1"`). Он принимает поля согласованного контракта (`symbol`, `windowEndTimestamp`, `predicted_turn_event`, `event_probabilities`, `predicted_turn_state`, `state_probabilities`, `model_version`, `feature_schema_version`), гарантирует `signal: null` при `WARMUP`/`STALE`/`INVALID`/`DUPLICATE`/`ERROR` и идемпотентность по ключу `(symbol, timeframe, windowEndTimestamp, model_version, contract_version)`.
- Запуск сквозного прогона через mock-получатель:
```bash
python -m src.transport.mock_receiver --input fixtures/sample_window_1m.json
```
- Автоматическая проверка контракта, идемпотентности, отсутствия утечки будущего, offline/online parity и сквозной доставки выполняется командой `pytest -v` (`tests/test_contract.py`, `tests/test_mock_receiver.py`).

## 4. Reversal-инференс (Бонусная Часть 3)

Точка входа: `python -m src.infer_reversal` или `run_reversal_inference` в `src/infer_reversal.py`. Используется тот же вход `[64][6]` и `WindowValidator` (с порогом устаревания `900 000` мс). Статусы `WARMUP`, `STALE`, `INVALID` и `DUPLICATE` возвращаются без вызова модели и с `event_probabilities: null`.

При `status=OK` возвращаются:
- `event_class`: `-1 / 0 / 1`;
- `event_label`: `TURN_DOWN / NO_TURN / TURN_UP`;
- `event_probabilities`: три вероятности в том же порядке;
- `event_detected`, `event_score`, `price`, `model_version`.

Online/offline parity дополнительных reversal-признаков проверяется в `tests/test_reversal_labels.py`; граничные состояния инференса — в `tests/test_reversal_inference.py`.

## 5. HTTP API и пакетный режим
Сервис инференса доступен в двух режимах. Оба режима используют одну функцию `run_inference`, поэтому контракт в них одинаковый.

### HTTP API (FastAPI)
Запустите сервер:
```bash
uvicorn src.service.app:app --port 8000
```

| Метод | Путь | Назначение |
|---|---|---|
| `GET` | `/health` | версия модели (`model_version`) и признак `model_loaded` |
| `POST` | `/predict` | конверт из раздела 1, ответ `{"model_version": ..., "results": [...]}` |

Сервер загружает модель `artifacts/model_lgbm_1m.joblib` один раз при старте. Валидатор тоже один на процесс, поэтому повторное окно получает статус `DUPLICATE` и в следующих запросах.
Если в конверте нет обязательного поля, сервер отвечает кодом `422`.
Финальные веса хранятся в `artifacts/`; если артефакт отсутствует на диске, `/health` возвращает `model_loaded: false` (`model_version: "unloaded"`), а `POST /predict` возвращает `status: "ERROR"`, `reason: "MODEL_NOT_LOADED"`, `signal: null` без генерации фиктивного сигнала.

### Пакетный режим (CLI)
```bash
python -m src.infer --input fixtures/sample_window_1m.json --output out/result.json
```
Без `--output` скрипт выводит результат в консоль. Тесты обоих режимов находятся в `tests/test_api.py`.