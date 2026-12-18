# Сценарии для демонстрации контракта инференса.
# Каждый сценарий меняет одно свойство валидного конверта и показывает, какой статус вернет сервис.

import copy
from typing import Callable, Dict, NamedTuple


class Scenario(NamedTuple):
    title: str
    description: str
    expected_status: str
    mutate: Callable[[dict], dict]
    # Для DUPLICATE один и тот же конверт отправляем два раза
    send_twice: bool = False


def _item(payload: dict) -> dict:
    return payload["items"][0]


def _keep(payload: dict) -> dict:
    return payload


def _warmup(payload: dict) -> dict:
    item = _item(payload)
    item["state"] = "WARMUP"
    item["reason"] = "only 20 of 64 bars available"
    item["features"] = item["features"][-20:]
    return payload


def _stale(payload: dict) -> dict:
    # Пакет сформирован через 20 минут после конца окна, а допустимо не больше 15 минут
    payload["generatedAt"] = _item(payload)["windowEndTimestamp"] + 20 * 60_000
    return payload


def _short(payload: dict) -> dict:
    item = _item(payload)
    item["features"] = item["features"][-30:]
    return payload


def _broken_ohlc(payload: dict) -> dict:
    # high ниже close в последней свече: такая свеча невозможна
    last = _item(payload)["features"][-1]
    last[2] = last[4] * 0.99
    return payload


def _nan(payload: dict) -> dict:
    _item(payload)["features"][-1][0] = float("nan")
    return payload


def _bad_timeframe(payload: dict) -> dict:
    payload["timeframe"] = "5m"
    return payload


SCENARIOS: Dict[str, Scenario] = {
    "ready": Scenario("Валидное окно", "64 непрерывных бара, все проверки пройдены", "OK", _keep),
    "duplicate": Scenario("Повтор окна", "Тот же конверт отправлен второй раз", "DUPLICATE", _keep, True),
    "warmup": Scenario("Прогрев", "Источник прислал state=WARMUP и только 20 баров", "WARMUP", _warmup),
    "stale": Scenario("Устаревшее окно", "generatedAt позже конца окна на 20 минут (лимит 15 минут)", "STALE", _stale),
    "short": Scenario("Неполное окно", "В окне 30 строк вместо 64", "INVALID", _short),
    "ohlc": Scenario("Ошибка свечи", "В последней свече high < close", "INVALID", _broken_ohlc),
    "nan": Scenario("Пропуск в данных", "В последней строке rd_value = NaN", "INVALID", _nan),
    "timeframe": Scenario("Чужой таймфрейм", "timeframe = 5m, сервис поддерживает только 1m", "ERROR", _bad_timeframe),
}


def build_payload(base: dict, key: str) -> dict:
    """Возвращает копию конверта с изменением из сценария. Исходный конверт не меняется."""
    return SCENARIOS[key].mutate(copy.deepcopy(base))
