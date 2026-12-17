# Проверка rd_value на утечку будущего (Task 9)
#
# Запуск (нужна папка data/):
#   python -m src.data.check_rd_value
#
# Идея проверки. Если rd_value посчитан только по прошлому, его изменение на минуте t
# не должно зависеть от положения минуты внутри старшего бара. Если же индикатор берет
# значения старшего бара (например, 5m) вместе с его будущим закрытием, то изменение
# rd_value в начале бара связано с доходностью до конца ЭТОГО бара, а с доходностью
# следующего бара не связано.
#
# Используем только даты train и val. Test в проверке не участвует.

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RAW_DIR = Path("data/raw/marketscreener")
CONFIG_PATH = Path("configs/config.yaml")
MANIFEST_PATH = Path("manifests/rd-value-check.json")

BAR_MS = 60_000
CLIP_RD = 2.0
CLIP_RET = 0.02
# Пары (меньший таймфрейм, проверяемый таймфрейм) в минутах. Участок, который уже
# покрыт меньшим баром, исключаем, чтобы утечка с 5m не засчитывалась таймфрейму 15m.
LADDER = [(1, 5), (5, 15), (15, 30), (30, 60), (60, 240)]


def load_minute_grid(path: Path) -> pd.DataFrame:
    """Читает файл и ставит его на полную минутную сетку. Разрывы остаются NaN, их не заполняем."""
    df = pd.read_csv(path, usecols=["timestamp", "rd_value", "close"]).sort_values("timestamp")
    df = df.drop_duplicates("timestamp").set_index("timestamp")
    return df.reindex(np.arange(df.index[0], df.index[-1] + BAR_MS, BAR_MS))


def rd_change_and_returns(grid: pd.DataFrame) -> pd.DataFrame:
    """Для каждой минуты: изменение rd_value и доходности следующих 1..6 минут."""
    ret = grid["close"].pct_change(fill_method=None).clip(-CLIP_RET, CLIP_RET)
    out = pd.DataFrame({"drd": grid["rd_value"].diff().clip(-CLIP_RD, CLIP_RD)})
    out["pos5"] = (grid.index // BAR_MS) % 5
    for k in range(1, 7):
        out[f"f{k}"] = ret.shift(-k)
    return out.dropna()


def bar_start_pairs(grid: pd.DataFrame, small: int, big: int) -> pd.DataFrame:
    """
    Берет первые минуты бара big. Считает доходность от конца меньшего бара до конца big (same_bar)
    и доходность такого же по длине участка сразу после бара (next_bar).
    """
    c = grid["close"]
    length = big - small
    same = c.shift(-(big - 1)) / c.shift(-(small - 1)) - 1
    nxt = c.shift(-(big - 1 + length)) / c.shift(-(big - 1)) - 1
    out = pd.DataFrame({
        "drd": grid["rd_value"].diff().clip(-CLIP_RD, CLIP_RD),
        "same_bar": same,
        "next_bar": nxt,
    })
    return out[(grid.index // BAR_MS) % big == 0].dropna()


def run() -> dict:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    val_end = cfg["train"]["val_end_date"]
    days = sorted(p.name for p in RAW_DIR.iterdir() if p.is_dir() and p.name <= val_end)

    minute_parts = []
    ladder_parts = {pair: [] for pair in LADDER}
    for day in days:
        # Каждый четвертый инструмент: для оценки корреляций этого достаточно
        for path in sorted((RAW_DIR / day).glob("*.csv"))[::4]:
            grid = load_minute_grid(path)
            minute_parts.append(rd_change_and_returns(grid))
            for pair in LADDER:
                ladder_parts[pair].append(bar_start_pairs(grid, *pair))

    minutes = pd.concat(minute_parts, ignore_index=True)
    by_pos = {
        str(pos): {f"t+{k}": round(float(g["drd"].corr(g[f"f{k}"], method="spearman")), 4) for k in range(1, 7)}
        for pos, g in minutes.groupby("pos5")
    }
    ladder = {}
    for (small, big), parts in ladder_parts.items():
        x = pd.concat(parts, ignore_index=True)
        ladder[f"{big}m"] = {
            "rows": int(len(x)),
            "corr_same_bar": round(float(x["drd"].corr(x["same_bar"], method="spearman")), 4),
            "corr_next_bar": round(float(x["drd"].corr(x["next_bar"], method="spearman")), 4),
        }

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dates": f"<= {val_end}",
        "minute_rows": int(len(minutes)),
        "corr_drd_future_return_by_position_in_5m_bar": by_pos,
        "corr_drd_at_bar_start": ladder,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Корреляция изменения rd_value с доходностью будущих минут (строки - позиция в баре 5m):")
    print(pd.DataFrame(by_pos).T.to_string())
    print("Изменение rd_value в начале старшего бара:")
    print(pd.DataFrame(ladder).T.to_string())
    print(f"Манифест: {MANIFEST_PATH}")
    return manifest


if __name__ == "__main__":
    run()
