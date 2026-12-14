# Тесты выгрузки демо-набора и сценариев контракта на синтетических данных.

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.demo.export_demo import DEMO_COLUMNS, run as export_run
from src.demo.scenarios import SCENARIOS, build_payload
from src.features.feature_builder import FEATURE_NAMES
from src.infer import DirectionInferenceService, run_inference
from src.service.validator import EXPECTED_COLUMNS, WindowValidator

START_TS = 1_792_800_000_000


def make_day_csv(path: Path, symbol: str, n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    open_ = np.concatenate([[close[0]], close[:-1]])
    pd.DataFrame({
        "timestamp": START_TS + np.arange(n) * 60_000,
        "symbol": symbol,
        "rd_value": rng.normal(0, 1, n).cumsum(),
        "open": open_,
        "high": np.maximum(open_, close) * 1.001,
        "low": np.minimum(open_, close) * 0.999,
        "close": close,
        "volume": rng.uniform(10, 1000, n),
        "signal_barrier": 0,
    }).to_csv(path, index=False)


def make_tiny_model(path: Path) -> None:
    # Маленькая модель на случайных данных: тест проверяет только форму выгрузки, а не качество
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, len(FEATURE_NAMES)))
    y = rng.integers(0, 3, 300)
    model = lgb.LGBMClassifier(n_estimators=5, verbose=-1).fit(X, y)
    joblib.dump({"model": model, "classes": [-1, 0, 1], "model_version": "test"}, path)


def test_export_demo(tmp_path: Path):
    raw = tmp_path / "raw"
    # Один день из train и два тестовых дня. В выгрузку попадают только тестовые.
    for day, seed in (("2026-10-20", 1), ("2026-10-24", 2), ("2026-10-25", 3)):
        (raw / day).mkdir(parents=True)
        make_day_csv(raw / day / "AAA.csv", "AAA", 200, seed)
        make_day_csv(raw / day / "BBB.csv", "BBB", 150, seed + 10)
    model_path = tmp_path / "model.joblib"
    make_tiny_model(model_path)
    out = tmp_path / "demo.csv.gz"

    assert export_run(raw_dir=raw, model_path=model_path, out_path=out, n_symbols=1) == out
    df = pd.read_csv(out)
    assert list(df.columns) == DEMO_COLUMNS
    assert set(df["date"]) == {"2026-10-24", "2026-10-25"}
    # Выбран инструмент с большим числом строк
    assert set(df["symbol"]) == {"AAA"}
    assert set(df["target"]).issubset({-1, 0, 1})
    assert set(df["pred_lgbm"]).issubset({-1, 0, 1})
    np.testing.assert_allclose(df[["p_sell", "p_neutral", "p_buy"]].sum(axis=1), 1.0, atol=1e-3)
    # Первые 63 бара дня не имеют полного окна, последние 10 баров не имеют метки
    assert len(df) == 2 * (200 - 63 - 10)


def test_export_demo_without_model(tmp_path: Path):
    assert export_run(raw_dir=tmp_path, model_path=tmp_path / "none.joblib", out_path=tmp_path / "x.csv.gz") is None


def test_scenarios_give_expected_status():
    base = json.loads(Path("fixtures/sample_window_1m.json").read_text(encoding="utf-8"))
    assert base["featureColumns"] == EXPECTED_COLUMNS
    service = DirectionInferenceService()
    for key, sc in SCENARIOS.items():
        payload = build_payload(base, key)
        validator = WindowValidator()
        result = run_inference(payload, validator, service)
        if sc.send_twice:
            result = run_inference(payload, validator, service)
        assert result[0]["status"] == sc.expected_status, key
    # Сценарии не меняют исходный конверт
    assert len(base["items"][0]["features"]) == 64
    assert base["items"][0]["state"] == "READY"
