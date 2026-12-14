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

## 4. Reversal-инференс (Бонусная Часть 3)

Точка входа: `python -m src.infer_reversal` или `run_reversal_inference` в `src/infer_reversal.py`. Используется тот же вход `[64][6]` и `WindowValidator`. Статусы `WARMUP`, `STALE`, `INVALID` и `DUPLICATE` возвращаются без вызова модели и с `event_probabilities: null`.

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
| `GET` | `/health` | версия модели и признак `model_loaded` |
| `POST` | `/predict` | конверт из раздела 1, ответ `{"model_version": ..., "results": [...]}` |

Сервер загружает модель один раз при старте. Валидатор тоже один на процесс, поэтому повторное окно получает статус `DUPLICATE` и в следующих запросах.
Если в конверте нет обязательного поля, сервер отвечает кодом `422`.
Если файла `artifacts/model_lgbm_1m.joblib` нет, сервис работает в режиме заглушки (`model_version = 0.1.0-stub`, всегда `NEUTRAL`). Поле `model_loaded` в `/health` показывает этот режим.

### Пакетный режим (CLI)
```bash
python -m src.infer --input fixtures/sample_window_1m.json --output out/result.json
```
Без `--output` скрипт выводит результат в консоль. Тесты обоих режимов находятся в `tests/test_api.py`.
