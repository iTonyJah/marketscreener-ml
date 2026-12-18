# Target label generator without signal_barrier (Task 2)

import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

RAW_DIR = Path("data/raw/marketscreener")
CONFIG_PATH = Path("configs/config.yaml")
OUTPUT_DIR = Path("artifacts/labels")
MANIFEST_PATH = Path("manifests/label-definition.json")

BAR_MS = 60_000
ALLOWED_COLS = ["timestamp", "symbol", "close"]


def compute_labels_for_series(
    df: pd.DataFrame,
    horizon_bars: int = 10,
    vol_window: int = 30,
    vol_multiplier: float = 0.8,
    min_return_pct: float = 0.0015,
    stability_ratio: float = 0.5,
    bar_ms: int = BAR_MS,
) -> pd.DataFrame:
    """
    Рассчитывает таргеты direction-state (-1, 0, 1) для одного непрерывного суточного файла.
    Строго не использует signal_barrier и не перешагивает через временные разрывы (> 60_000 мс).
    """
    out = df[ALLOWED_COLS].copy()
    out = out.sort_values("timestamp").reset_index(drop=True)

    # Локальная волатильность 1m доходностей (каузально, только по прошлым и текущему бару)
    ret_1m = out["close"].pct_change()
    rolling_vol = ret_1m.rolling(window=vol_window, min_periods=max(5, vol_window // 2)).std()

    # Адаптивный deadband на горизонте H баров
    vol_threshold = rolling_vol * np.sqrt(horizon_bars) * vol_multiplier
    deadband = np.maximum(min_return_pct, vol_threshold.fillna(min_return_pct))

    # Проверка непрерывности: на всем отрезке [t .. t + H] разница времени должна быть ровно H * 60_000 мс
    ts_future = out["timestamp"].shift(-horizon_bars)
    is_contiguous_future = (ts_future - out["timestamp"]) == (horizon_bars * bar_ms)

    # Итоговая доходность через H баров: (close[t+H] - close[t]) / close[t]
    close_future = out["close"].shift(-horizon_bars)
    fwd_return = (close_future - out["close"]) / out["close"]

    # Проверка устойчивости: средняя доходность на шагах 1..H в том же направлении
    future_closes = np.column_stack([out["close"].shift(-k).to_numpy() for k in range(1, horizon_bars + 1)])
    base_close = out["close"].to_numpy()[:, None]
    mean_path_return = np.mean((future_closes - base_close) / base_close, axis=1)

    label = np.zeros(len(out), dtype=np.float64)
    buy_cond = (fwd_return > deadband) & (mean_path_return > deadband * stability_ratio)
    sell_cond = (fwd_return < -deadband) & (mean_path_return < -deadband * stability_ratio)

    label[buy_cond] = 1
    label[sell_cond] = -1

    # Помечаем как NaN строки, где недостаточно истории для оценки волатильности или нет H непрерывных баров впереди
    valid_mask = is_contiguous_future & rolling_vol.notna()
    label[~valid_mask] = np.nan

    out["date"] = pd.to_datetime(out["timestamp"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    out["fwd_return"] = np.where(valid_mask, fwd_return, np.nan)
    out["deadband"] = deadband
    out["target"] = label
    # Допущение: номинальное закрытие подтверждающего бара (t + horizon_bars) + bar_ms;
    # фактическое время доставки API не моделируется.
    out["label_available_timestamp"] = np.where(
        valid_mask, out["timestamp"] + (horizon_bars + 1) * bar_ms, np.nan
    )
    return out


def build_all_labels() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    lcfg = cfg["labels"]

    csv_files = sorted(RAW_DIR.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"CSV-файлы не найдены в {RAW_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_parts = []
    class_counts = {-1: 0, 0: 0, 1: 0}
    total_valid = 0
    total_dropped = 0

    for csv_path in csv_files:
        # Читаем ТОЛЬКО разрешённые колонки — гарантируем отсутствие доступа к signal_barrier
        # symbol читаем как строку: тикеры из одних цифр pandas иначе превращает в int
        df = pd.read_csv(csv_path, usecols=ALLOWED_COLS, dtype={"symbol": str})
        labeled = compute_labels_for_series(
            df,
            horizon_bars=lcfg["horizon_bars"],
            vol_window=lcfg["vol_window"],
            vol_multiplier=lcfg["vol_multiplier"],
            min_return_pct=lcfg["min_return_pct"],
            stability_ratio=lcfg["stability_ratio"],
        )
        valid = labeled.dropna(subset=["target"]).copy()
        valid["target"] = valid["target"].astype(np.int8)
        valid["label_available_timestamp"] = valid["label_available_timestamp"].astype(np.int64)

        total_valid += len(valid)
        total_dropped += len(labeled) - len(valid)

        vc = valid["target"].value_counts().to_dict()
        for k in (-1, 0, 1):
            class_counts[k] += int(vc.get(k, 0))

        all_parts.append(valid[["timestamp", "date", "symbol", "target", "label_available_timestamp", "fwd_return", "deadband"]])

    full_df = pd.concat(all_parts, ignore_index=True)
    out_parquet = OUTPUT_DIR / "labels_1m.parquet"
    try:
        full_df.to_parquet(out_parquet, index=False)
        saved_file = str(out_parquet.as_posix())
    except ImportError:
        out_csv = OUTPUT_DIR / "labels_1m.csv.gz"
        full_df.to_csv(out_csv, index=False, compression="gzip")
        saved_file = str(out_csv.as_posix())

    dist_pct = {
        str(k): round(v / total_valid * 100, 2) if total_valid else 0.0
        for k, v in class_counts.items()
    }

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "timeframe": cfg.get("timeframe", "1m"),
        "classes": {"-1": "SELL_HOLD", "0": "NEUTRAL", "1": "BUY_HOLD"},
        "parameters": lcfg,
        "leakage_controls": {
            "signal_barrier_used": False,
            "cross_day_stitching": False,
            "cross_gap_stitching": False,
            "label_available_timestamp_formula": "timestamp + (horizon_bars + 1) * bar_ms",
            "label_available_timestamp_assumption": (
                "Расчёт по номинальному закрытию подтверждающего бара (open_ts + bar_ms); "
                "фактическая задержка доставки API не гарантируется."
            ),
        },
        "stats": {
            "valid_labeled_rows": total_valid,
            "dropped_boundary_or_gap_rows": total_dropped,
            "class_counts": {str(k): v for k, v in class_counts.items()},
            "class_distribution_pct": dist_pct,
            "output_artifact": saved_file,
        },
    }

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Разметка завершена! Валидных строк: {total_valid:,}, отброшено (границы/разрывы): {total_dropped:,}")
    print(f"Распределение классов (%): {dist_pct}")
    print(f"Манифест сохранён в {MANIFEST_PATH}")


if __name__ == "__main__":
    build_all_labels()
