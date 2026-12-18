import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw/marketscreener")
REPORT_ROOT = Path("reports/reversal-experiments")
RESULT_ROOT = REPORT_ROOT / "results"
TRAIN_END = "2026-10-20"
VAL_END = "2026-10-23"
HISTORY = 61
HORIZONS = (1, 2, 3, 6)


def resample_ohlcv(df: pd.DataFrame, timeframe: int) -> pd.DataFrame:
    columns = ["timestamp", "open", "high", "low", "close", "volume", "rd_value"]
    if df.empty:
        return pd.DataFrame(columns=columns)
    work = df.sort_values("timestamp").reset_index(drop=True)
    ts = work["timestamp"].to_numpy(dtype=np.int64)
    o = work["open"].to_numpy(dtype=np.float64)
    h = work["high"].to_numpy(dtype=np.float64)
    low = work["low"].to_numpy(dtype=np.float64)
    c = work["close"].to_numpy(dtype=np.float64)
    v = work["volume"].to_numpy(dtype=np.float64)
    rd = work["rd_value"].to_numpy(dtype=np.float64)
    tf_ms = timeframe * 60_000
    buckets = ts // tf_ms
    starts = np.flatnonzero(np.r_[True, buckets[1:] != buckets[:-1]])
    ends = np.r_[starts[1:], len(ts)]
    complete = ((ends - starts) == timeframe) & (
        (ts[ends - 1] - ts[starts]) == (timeframe - 1) * 60_000
    )
    starts_c = starts[complete]
    ends_c = ends[complete]
    return pd.DataFrame({
        "timestamp": ts[starts_c] + (timeframe - 1) * 60_000,
        "open": o[starts_c],
        "high": np.maximum.reduceat(h, starts)[complete],
        "low": np.minimum.reduceat(low, starts)[complete],
        "close": c[ends_c - 1],
        "volume": np.add.reduceat(v, starts)[complete],
        "rd_value": rd[ends_c - 1],
    })


OHLCV_READ_COLS = ["timestamp", "open", "high", "low", "close", "volume", "rd_value"]


def iter_ohlcv(timeframe: int = 5):
    for path in sorted(RAW_DIR.rglob("*.csv")):
        df = pd.read_csv(path, usecols=OHLCV_READ_COLS)
        yield path.parent.name, path.stem, resample_ohlcv(df, timeframe)


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    result = 100 - 100 / (1 + rs)
    result = result.mask((avg_loss == 0) & (avg_gain > 0), 100.0)
    return result.mask((avg_loss == 0) & (avg_gain == 0), 50.0)


def build_context(df: pd.DataFrame) -> dict:
    o = df["open"]
    h = df["high"]
    low = df["low"]
    c = df["close"]
    v = df["volume"]
    rd = df["rd_value"]
    previous_close = c.shift(1)
    true_range = pd.concat([
        h - low,
        (h - previous_close).abs(),
        (low - previous_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = true_range.rolling(14).mean()
    typical = (h + low + c) / 3
    volume_sum = v.rolling(20).sum()
    vwap20 = (typical * v).rolling(20).sum() / volume_sum.replace(0, np.nan)
    price_std20 = c.rolling(20).std(ddof=1)
    candle_range = h - low
    return {
        "open": o,
        "high": h,
        "low": low,
        "close": c,
        "volume": v,
        "rd": rd,
        "timestamp": df["timestamp"],
        "range": candle_range,
        "body": (c - o).abs(),
        "upper": h - pd.concat([o, c], axis=1).max(axis=1),
        "lower": pd.concat([o, c], axis=1).min(axis=1) - low,
        "close_pos": (c - low) / candle_range.replace(0, np.nan),
        "atr14": atr14,
        "atr14_previous": atr14.shift(1),
        "range_atr": (h - low) / atr14.shift(1).replace(0, np.nan),
        "volume_ratio20": v / v.shift(1).rolling(20).mean().replace(0, np.nan),
        "rsi14": rsi(c),
        "vwap20": vwap20,
        "vwap_z": (c - vwap20) / price_std20.replace(0, np.nan),
        "ema20": c.ewm(span=20, adjust=False).mean(),
        "ret1": c.pct_change(1),
        "ret3": c.pct_change(3),
        "ret5": c.pct_change(5),
        "ret10": c.pct_change(10),
        "ret20": c.pct_change(20),
        "prior_ret10": previous_close / c.shift(11) - 1,
        "rd_diff3": rd.diff(3),
        "rd_diff5": rd.diff(5),
        "rd_z20": (rd - rd.rolling(20).mean()) / rd.rolling(20).std(ddof=1).replace(0, np.nan),
    }


def split_mask(date: str, split: str) -> bool:
    if split == "train":
        return date <= TRAIN_END
    if split == "validation":
        return TRAIN_END < date <= VAL_END
    if split == "test":
        return date > VAL_END
    return True


class StudyEvaluator:
    def __init__(self, horizons=HORIZONS):
        self.horizons = tuple(horizons)
        self.records = defaultdict(lambda: np.zeros(9, dtype=np.float64))

    def add(self, date: str, df: pd.DataFrame, variants: dict, context: dict | None = None) -> None:
        if len(df) <= HISTORY + 1:
            return
        ctx = context or build_context(df)
        ts = ctx["timestamp"].to_numpy(dtype=np.int64)
        close = ctx["close"].to_numpy(dtype=np.float64)
        prior_ret = ctx["prior_ret10"].to_numpy(dtype=np.float64)
        for variant, directions in variants.items():
            bull_signal = np.asarray(directions[0], dtype=bool)
            bear_signal = np.asarray(directions[1], dtype=bool)
            if bull_signal.shape != (len(df),) or bear_signal.shape != (len(df),):
                raise ValueError(f"Invalid signal shape for {variant}")
            for horizon in self.horizons:
                idx = np.arange(HISTORY, len(df) - horizon)
                if len(idx) == 0:
                    continue
                contiguous = (ts[idx + horizon] - ts[idx - HISTORY]) == (HISTORY + horizon) * 300_000
                forward = close[idx + horizon] / close[idx] - 1
                for kind, trend, direction, signal in (
                    ("bullish", prior_ret[idx] <= -0.001, 1.0, bull_signal[idx]),
                    ("bearish", prior_ret[idx] >= 0.001, -1.0, bear_signal[idx]),
                ):
                    eligible = contiguous & trend & np.isfinite(forward)
                    pattern = eligible & signal
                    baseline = eligible & ~pattern
                    pattern_n = int(pattern.sum())
                    baseline_n = int(baseline.sum())
                    if not pattern_n or not baseline_n:
                        continue
                    signed = direction * forward
                    pattern_success = float((signed[pattern] > 0).sum())
                    pattern_return = float(signed[pattern].sum())
                    pattern_gt5 = float((signed[pattern] > 0.0005).sum())
                    pattern_gt10 = float((signed[pattern] > 0.001).sum())
                    row = self.records[(variant, horizon, kind, date)]
                    row[0] += pattern_n
                    row[1] += pattern_success
                    row[2] += pattern_return
                    row[3] += pattern_n * float((signed[baseline] > 0).mean())
                    row[4] += pattern_n * float(signed[baseline].mean())
                    row[5] += pattern_gt5
                    row[6] += pattern_gt10
                    row[7] += pattern_n * float((signed[baseline] > 0.0005).mean())
                    row[8] += pattern_n * float((signed[baseline] > 0.001).mean())

    def rows(self, variant: str, horizon: int, kind: str, split: str) -> np.ndarray:
        days = sorted({
            date for v, h, k, date in self.records
            if v == variant and h == horizon and k == kind and split_mask(date, split)
        })
        if not days:
            return np.zeros((0, 9))
        return np.stack([self.records[(variant, horizon, kind, day)] for day in days])

    @staticmethod
    def metrics(rows: np.ndarray) -> dict:
        if not len(rows):
            return {"n": 0}
        row = rows.sum(axis=0)
        if row[0] == 0:
            return {"n": 0}
        n = row[0]
        return {
            "n": int(n),
            "reversal_pct": round(100 * row[1] / n, 3),
            "baseline_pct": round(100 * row[3] / n, 3),
            "delta_pp": round(100 * (row[1] - row[3]) / n, 3),
            "gross_bp": round(1e4 * row[2] / n, 4),
            "baseline_bp": round(1e4 * row[4] / n, 4),
            "delta_bp": round(1e4 * (row[2] - row[4]) / n, 4),
            "gt5_pct": round(100 * row[5] / n, 3),
            "baseline_gt5_pct": round(100 * row[7] / n, 3),
            "gt10_pct": round(100 * row[6] / n, 3),
            "baseline_gt10_pct": round(100 * row[8] / n, 3),
        }

    @staticmethod
    def confidence_interval(rows: np.ndarray, value: str, repetitions: int = 3000) -> list | None:
        if len(rows) < 2:
            return None
        rng = np.random.default_rng(20261215)
        sampled = rows[rng.integers(0, len(rows), size=(repetitions, len(rows)))].sum(axis=1)
        n = sampled[:, 0]
        valid = n > 0
        if value == "probability":
            values = 100 * (sampled[:, 1] - sampled[:, 3]) / np.where(valid, n, 1)
        else:
            values = 1e4 * (sampled[:, 2] - sampled[:, 4]) / np.where(valid, n, 1)
        values = values[valid]
        return [round(float(x), 4) for x in np.percentile(values, [2.5, 97.5])]

    def result(self, variants: list[str]) -> dict:
        output = {"protocol": {
            "timeframe": "5m",
            "history_bars": HISTORY,
            "prior_trend_bars": 10,
            "prior_trend_threshold_pct": 0.1,
            "horizons_bars": list(self.horizons),
            "train": f"<= {TRAIN_END}",
            "validation": f"> {TRAIN_END} and <= {VAL_END}",
            "test": f"> {VAL_END}",
        }, "variants": {}}
        for variant in variants:
            variant_result = {}
            for kind in ("bullish", "bearish"):
                kind_result = {"splits": {}, "confidence_intervals_all": {}, "day_consistency": {}}
                for split in ("train", "validation", "test", "all"):
                    kind_result["splits"][split] = {
                        f"h{horizon}": self.metrics(self.rows(variant, horizon, kind, split))
                        for horizon in self.horizons
                    }
                for horizon in self.horizons:
                    rows = self.rows(variant, horizon, kind, "all")
                    kind_result["confidence_intervals_all"][f"h{horizon}"] = {
                        "delta_pp": self.confidence_interval(rows, "probability"),
                        "delta_bp": self.confidence_interval(rows, "return"),
                    }
                for split in ("test", "all"):
                    rows = self.rows(variant, 2, kind, split)
                    if len(rows):
                        n = rows[:, 0]
                        delta_pp = 100 * (rows[:, 1] - rows[:, 3]) / n
                        delta_bp = 1e4 * (rows[:, 2] - rows[:, 4]) / n
                        kind_result["day_consistency"][split] = {
                            "days": len(rows),
                            "positive_delta_pp_days": int((delta_pp > 0).sum()),
                            "positive_delta_bp_days": int((delta_bp > 0).sum()),
                            "median_delta_pp": round(float(np.median(delta_pp)), 3),
                            "median_delta_bp": round(float(np.median(delta_bp)), 4),
                        }
                variant_result[kind] = kind_result
            output["variants"][variant] = variant_result
        return output


def save_results(slug: str, results: dict) -> Path:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    path = RESULT_ROOT / f"{slug}.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def automatic_conclusion(all_metrics: dict, test_metrics: dict) -> str:
    if not all_metrics.get("n") or not test_metrics.get("n"):
        return "Недостаточно сигналов для вывода."
    positive = (
        all_metrics["delta_pp"] > 0 and test_metrics["delta_pp"] > 0
        and all_metrics["gross_bp"] > 0 and test_metrics["gross_bp"] > 0
    )
    negative = (
        all_metrics["delta_pp"] < 0 and test_metrics["delta_pp"] < 0
        and all_metrics["gross_bp"] < 0 and test_metrics["gross_bp"] < 0
    )
    if positive:
        return "Предварительно положительный результат: направление эффекта совпало на всех данных и test. Требуется проверка после издержек и на новом периоде."
    if negative:
        return "Гипотеза не подтверждена: вероятность и доходность в направлении разворота уступают ожидаемым значениям на всех данных и test."
    return "Смешанный результат: вероятность, доходность или отложенная проверка противоречат друг другу. Практический вывод не подтверждён."


def write_event_report(number: int, slug: str, title: str, hypothesis: str, rules: list[str], results: dict) -> Path:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Эксперимент {number}: {title}",
        "",
        "## Гипотеза",
        hypothesis,
        "",
        "## Правила",
        *[f"- {rule}" for rule in rules],
        "",
        "## Протокол",
        "- Полные свечи 5m; 61 бар непрерывной истории; сигнал доступен на закрытии свечи.",
        "- Предшествующий тренд: доходность 10 завершённых баров не менее 0,1% по модулю.",
        "- Бейзлайн: остальные свечи того же инструмента и дня с тем же направлением тренда.",
        "- Train: до 2026-10-20; validation: 2026-10-21..23; test: 2026-10-24..27.",
        "- Доходность в bp указана без комиссий и проскальзывания; 1 bp = 0,01%.",
        "- Полный результат, включая отрицательные метрики: `results/" + slug + ".json`.",
        "",
        "## Основной горизонт: 2 бара (10 минут)",
        "| Вариант | Направление | Сплит | N | Разворот, % | Бейзлайн, % | Δ, п.п. | Доходность, bp | Δ доходности, bp |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for variant, kind_results in results["variants"].items():
        for kind, split_results in kind_results.items():
            for split in ("train", "validation", "test", "all"):
                m = split_results["splits"][split]["h2"]
                if not m.get("n"):
                    continue
                lines.append(
                    f"| `{variant}` | {kind} | {split} | {m['n']} | {m['reversal_pct']} | "
                    f"{m['baseline_pct']} | {m['delta_pp']} | {m['gross_bp']} | {m['delta_bp']} |"
                )
    lines.extend(["", "## Результаты по горизонтам на всех данных", "",
                  "| Вариант | Направление | Горизонт | Δ, п.п. | Доходность, bp | Δ доходности, bp |",
                  "|---|---|---:|---:|---:|---:|"])
    for variant, kind_results in results["variants"].items():
        for kind, split_results in kind_results.items():
            for horizon in HORIZONS:
                m = split_results["splits"]["all"][f"h{horizon}"]
                if m.get("n"):
                    lines.append(f"| `{variant}` | {kind} | {horizon} | {m['delta_pp']} | {m['gross_bp']} | {m['delta_bp']} |")
    lines.extend(["", "## Выводы", ""])
    for variant, kind_results in results["variants"].items():
        for kind, split_results in kind_results.items():
            all_m = split_results["splits"]["all"]["h2"]
            test_m = split_results["splits"]["test"]["h2"]
            lines.append(f"- **`{variant}`, {kind}:** {automatic_conclusion(all_m, test_m)}")
    if slug == "divergence":
        lines.extend([
            "",
            "## Риск пересчёта rd_value",
            "Заказчик подтвердил пересчёт rd_value в v1. Метрики rd_divergence являются offline-результатами и не доказывают онлайн-качество. Сопоставимый 1m-контроль с RD и без RD: reports/reversal.md и reports/reversal-no-rd.md.",
        ])
    lines.extend([
        "",
        "## Ограничения",
        "События могут перекрываться. Метрики не являются equity-бэктестом и не учитывают исполнение. Один месяц данных ограничивает внешнюю валидность; test уже использовался в более раннем исследовании свечных паттернов.",
        "",
    ])
    path = REPORT_ROOT / f"{number:02d}-{slug}.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
