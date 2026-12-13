# Integration Report: Контракт инференса 1m

## 1. Точка входа и формат конверта
Инференс реализован в модуле `src/infer.py` (`DirectionInferenceService` + `run_inference`) поверх валидатора `src/service/validator.py` (`WindowValidator`).

### Ожидаемый входной JSON:
- `timeframe`: строго `"1m"`
- `lookbackSteps`: строго `64`
- `featureColumns`: `["rd_value", "open", "high", "low", "close", "volume"]`
- `generatedAt`: время формирования пакета (UTC, мс)
- `items`: список объектов с полями `symbol`, `state`, `windowEndTimestamp`, `features` (`[64][6]`).

## 2. Обработка граничных состояний и идемпотентность
Перед вызовом модели каждое окно проходит каскад проверок:
1. `state != "READY"` -> возврат статуса `WARMUP`, `signal: null`.
2. Повторный ключ `(symbol, timeframe, windowEndTimestamp, model_version)` -> статус `DUPLICATE`, `signal: null` (защита от дублирования сигналов).
3. `(generatedAt - windowEndTimestamp) > max_staleness_ms` -> статус `STALE`, `signal: null`.
4. Нарушение размерности `(64, 6)`, наличие `NaN/Inf` или логики свечи (`high < max(open, close)`, `low > min(open, close)`, `volume < 0`) -> статус `INVALID`, `signal: null`.

## 3. Проверка совместимости
- Пример реального входного пакета сохранён в `fixtures/sample_window_1m.json`.
- Автоматическая проверка контракта, идемпотентности, отсутствия утечки будущего и идентичности offline/online признаков выполняется командой `pytest` (`tests/test_contract.py`).
