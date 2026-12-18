# Выгрузка демо-набора предсказаний на тестовых днях для дашборда
#
# Скрипт нужен, потому что датасет (560 МБ) и модель не хранятся в Git.
# Он сохраняет небольшой файл с предсказаниями, и дашборд работает на любом ноутбуке.
# Запуск (нужны data/ и artifacts/model_lgbm_1m.joblib):
#   python -m src.demo.export_demo --symbols 10

import argparse
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
import pandas as pd
import yaml

from src.evaluate import predict_rule_baseline
from src.features.feature_builder import FEATURE_NAMES, INPUT_COLUMNS, compute_features_for_df
from src.labels.build_labels import ALLOWED_COLS, compute_labels_for_series

RAW_DIR = Path("data/raw/marketscreener")
MODEL_PATH = Path("artifacts/model_lgbm_1m.joblib")
CONFIG_PATH = Path("configs/config.yaml")
OUT_PATH = Path("demo/predictions_test.csv.gz")

DEMO_COLUMNS = [
    "date", "symbol", "timestamp", "close", "rd_value",
    "target", "pred_lgbm", "p_sell", "p_neutral", "p_buy", "pred_rule",
]


def get_test_dates(raw_dir: Path, val_end: str) -> List[str]:
    # Тестовые дни берем по тому же правилу, что и в src/train.py: дата строго больше val_end
    return sorted(p.name for p in raw_dir.iterdir() if p.is_dir() and p.name > val_end)


def pick_symbols(raw_dir: Path, dates: List[str], n: int) -> List[str]:
    """Выбирает n инструментов, которые есть во всех тестовых днях. Размер файла служит оценкой числа строк."""
    sizes = {}
    for day in dates:
        for csv_path in (raw_dir / day).glob("*.csv"):
            sizes.setdefault(csv_path.stem, []).append(csv_path.stat().st_size)
    full = {sym: sum(v) for sym, v in sizes.items() if len(v) == len(dates)}
    return sorted(full, key=lambda s: -full[s])[:n]


def predict_day(raw_df: pd.DataFrame, day: str, bundle: dict, label_params: dict) -> pd.DataFrame:
    """Считает признаки, метки и предсказания для одного суточного файла одного инструмента."""
    raw_df = raw_df.sort_values("timestamp").reset_index(drop=True)
    feats = compute_features_for_df(raw_df)
    labels = compute_labels_for_series(raw_df[ALLOWED_COLS], **label_params)

    merged = pd.concat(
        [feats, raw_df[["close", "rd_value"]], labels[["target"]]],
        axis=1,
    ).dropna(subset=FEATURE_NAMES + ["target"])
    if merged.empty:
        return pd.DataFrame(columns=DEMO_COLUMNS)

    X = merged[FEATURE_NAMES].to_numpy(dtype=np.float32)
    probs = bundle["model"].predict_proba(X)
    classes = np.asarray(bundle["classes"])

    # Дату берем из имени папки, как в src/train.py
    out = merged[["symbol", "timestamp", "close", "rd_value"]].copy()
    out.insert(0, "date", day)
    out["target"] = merged["target"].astype(np.int8)
    out["pred_lgbm"] = classes[np.argmax(probs, axis=1)].astype(np.int8)
    # Порядок столбцов вероятностей совпадает с bundle["classes"] = [-1, 0, 1]
    out["p_sell"] = probs[:, 0].round(4)
    out["p_neutral"] = probs[:, 1].round(4)
    out["p_buy"] = probs[:, 2].round(4)
    out["pred_rule"] = predict_rule_baseline(
        merged["rd_last"].to_numpy(), merged["rd_zscore_30"].to_numpy()
    )
    return out[DEMO_COLUMNS]


def run(
    raw_dir: Path = RAW_DIR,
    model_path: Path = MODEL_PATH,
    config_path: Path = CONFIG_PATH,
    out_path: Path = OUT_PATH,
    n_symbols: int = 10,
    symbols: Optional[List[str]] = None,
) -> Optional[Path]:
    if not model_path.exists():
        print(f"Файл модели {model_path} не найден. Сначала запустите python -m src.train")
        return None
    if not raw_dir.exists():
        print(f"Папка с данными {raw_dir} не найдена. Распакуйте архив в data/")
        return None

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    dates = get_test_dates(raw_dir, cfg["train"]["val_end_date"])
    if not dates:
        print("Тестовые дни не найдены")
        return None

    bundle = joblib.load(model_path)
    symbols = symbols or pick_symbols(raw_dir, dates, n_symbols)
    print(f"Тестовые дни: {', '.join(dates)}")
    print(f"Инструменты: {', '.join(symbols)}")

    parts = []
    for day in dates:
        for sym in symbols:
            csv_path = raw_dir / day / f"{sym}.csv"
            if not csv_path.exists():
                continue
            raw_df = pd.read_csv(csv_path, usecols=["timestamp", "symbol"] + INPUT_COLUMNS, dtype={"symbol": str})
            parts.append(predict_day(raw_df, day, bundle, cfg["labels"]))

    result = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=DEMO_COLUMNS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False, compression="gzip")
    print(f"Сохранено {len(result):,} строк в {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Выгрузка демо-набора предсказаний на тестовых днях")
    parser.add_argument("--symbols", type=int, default=10, help="число инструментов")
    parser.add_argument("--symbol-list", nargs="*", default=None, help="явный список инструментов")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    run(n_symbols=args.symbols, symbols=args.symbol_list, out_path=args.out)
