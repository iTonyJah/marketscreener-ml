import json
from pathlib import Path

import pandas as pd

from src.service.validator import BAR_MS, CONTRACT_VERSION, EXPECTED_COLUMNS, LOOKBACK_STEPS

RAW_DIR = Path("data/raw/marketscreener")
OUT_PATH = Path("fixtures/sample_window_1m.json")
READ_COLUMNS = ["timestamp", "symbol"] + EXPECTED_COLUMNS


def build_sample_fixture() -> None:
    for csv_path in sorted(RAW_DIR.rglob("*.csv")):
        df = (
            pd.read_csv(csv_path, usecols=READ_COLUMNS, dtype={"symbol": str})
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        if len(df) < LOOKBACK_STEPS + 5:
            continue
        # Ищем непрерывный кусок из 64 баров (diff == 60_000 мс)
        for start in range(10, len(df) - LOOKBACK_STEPS):
            chunk = df.iloc[start : start + LOOKBACK_STEPS]
            if (chunk["timestamp"].iloc[-1] - chunk["timestamp"].iloc[0]) == (LOOKBACK_STEPS - 1) * BAR_MS:
                start_ts = int(chunk["timestamp"].iloc[0])
                end_ts = int(chunk["timestamp"].iloc[-1])
                sym = str(chunk["symbol"].iloc[-1])
                features = chunk[EXPECTED_COLUMNS].to_numpy(dtype=float).tolist()
                payload = {
                    "contractVersion": CONTRACT_VERSION,
                    "timeframe": "1m",
                    "lookbackSteps": LOOKBACK_STEPS,
                    "featureColumns": EXPECTED_COLUMNS,
                    # Номинальное закрытие последней минуты наступает в end_ts + 60_000 мс (+5 с задержки доставки)
                    "generatedAt": end_ts + BAR_MS + 5_000,
                    "items": [
                        {
                            "symbol": sym,
                            "state": "READY",
                            "reason": None,
                            "windowStartTimestamp": start_ts,
                            "windowEndTimestamp": end_ts,
                            "pointsCollected": LOOKBACK_STEPS,
                            "expectedPoints": LOOKBACK_STEPS,
                            "features": features,
                        }
                    ],
                }
                OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
                OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                print(f"Фикстура создана из {csv_path.name} ({sym}) -> {OUT_PATH}")
                return


if __name__ == "__main__":
    build_sample_fixture()