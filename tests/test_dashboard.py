# Проверка, что каждый раздел дашборда открывается без исключений.

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "app" / "dashboard.py")
PAGES = [
    "1. Задача и данные",
    "2. Пайплайн и валидация",
    "3. Результаты 1m",
    "4. Порог уверенности",
    "5. Демо на тестовых днях",
    "6. Контракт инференса",
    "7. Проверка rd_value",
    "8. Старшие таймфреймы",
    "9. Развороты",
]


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception


def test_contract_scenarios_match():
    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    at.sidebar.radio[0].set_value("6. Контракт инференса").run()
    table = at.dataframe[0].value
    assert (table["Совпадает"] == "да").all(), table
