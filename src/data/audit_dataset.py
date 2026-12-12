import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw/marketscreener")
UPSTREAM_MANIFEST_DIR = Path("data/manifests")
MANIFEST_PATH = Path("manifests/dataset-manifest.json")
REPORT_PATH = Path("reports/data-audit.md")

EXPECTED_COLS = [
    "timestamp", "symbol", "rd_value",
    "open", "high", "low", "close", "volume", "signal_barrier"
]

def run_audit() -> None:
    csv_files = sorted(RAW_DIR.rglob("*.csv"))
    if not csv_files:
        print(f"В папке {RAW_DIR} не найдено CSV-файлов. Проверьте, что архив распакован в data/.")
        return

    total_rows = 0
    total_bytes = 0
    total_gaps = 0
    files_with_gaps = 0
    total_dups = 0
    symbols = set()
    dates = set()
    null_totals = {c: 0 for c in EXPECTED_COLS}
    schema_mismatches = []
    sb_non_null = 0

    for csv_path in csv_files:
        total_bytes += csv_path.stat().st_size
        dates.add(csv_path.parent.name)
        df = pd.read_csv(csv_path)
        n = len(df)
        total_rows += n

        cols = list(df.columns)
        if cols != EXPECTED_COLS:
            schema_mismatches.append({"file": str(csv_path), "columns": cols})

        if "symbol" in df:
            symbols.update(df["symbol"].dropna().unique().tolist())

        for c in EXPECTED_COLS:
            if c in df:
                null_totals[c] += int(df[c].isna().sum())

        if "signal_barrier" in df:
            sb_non_null += int(df["signal_barrier"].notna().sum())

        if {"symbol", "timestamp"}.issubset(cols):
            total_dups += int(df.duplicated(subset=["symbol", "timestamp"]).sum())
            diffs = df["timestamp"].diff().dropna()
            gaps = int((diffs > 60_000).sum())
            if gaps > 0:
                files_with_gaps += 1
                total_gaps += gaps

    sorted_dates = sorted(dates)
    upstream_files = sorted(p.name for p in UPSTREAM_MANIFEST_DIR.glob("*")) if UPSTREAM_MANIFEST_DIR.exists() else []

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(RAW_DIR.as_posix()),
        "upstream_manifests": upstream_files,
        "summary": {
            "total_csv_files": len(csv_files),
            "total_days": len(sorted_dates),
            "date_range": {"first": sorted_dates[0], "last": sorted_dates[-1]},
            "missing_october_dates": ["2026-10-16", "2026-10-28", "2026-10-29", "2026-10-30", "2026-10-31"],
            "unique_symbols": len(symbols),
            "total_rows": total_rows,
            "total_bytes": total_bytes,
            "files_with_time_gaps": files_with_gaps,
            "total_gaps_gt_1m": total_gaps,
            "duplicates_symbol_timestamp": total_dups,
            "schema_mismatches_count": len(schema_mismatches),
            "null_counts": null_totals,
        },
        "signal_barrier_audit": {
            "non_null_rows": sb_non_null,
            "policy": "STRICTLY_EXCLUDED_FROM_FEATURES_LABELS_AND_FILTERS"
        }
    }

    report = f"""# Аудит исходного датасета MarketScreener (октябрь 2026)

Дата проверки (UTC): `{manifest['generated_at_utc']}`

## 1. Сводные характеристики
- **Всего CSV-файлов:** {len(csv_files)} (один файл = один инструмент за сутки)
- **Количество торговых дней:** {len(sorted_dates)} (`{sorted_dates[0]}` — `{sorted_dates[-1]}`)
- **Отсутствующие дни в октябре:** `16, 28, 29, 30, 31 октября` (HTTP 404 при выгрузке заказчика)
- **Уникальных инструментов (`symbol`):** {len(symbols)}
- **Всего строк / объём:** {total_rows:,} строк / {total_bytes:,} байт
- **Файлов с внутренними разрывами (> 1m):** {files_with_gaps} (всего разрывов: {total_gaps})
- **Дубликаты `(symbol, timestamp)`:** {total_dups}
- **Расхождения схемы колонок:** {len(schema_mismatches)}

## 2. Проверка пропусков и служебных полей
- **Пропуски (`NaN`) по колонкам:** `{null_totals}`
- **Колонка `signal_barrier`:** найдено непустых значений — {sb_non_null}. По условиям кейса **строго исключена** из признаков, таргетов, весов и фильтров.
- **Манифесты заказчика в `data/manifests/`:** {', '.join(f'`{f}`' for f in upstream_files)}

## 3. Выводы для пайплайна (Task 2 — Task 6)
1. **Непрерывность окон:** Так как в {files_with_gaps} файлах есть разрывы по времени, при нарезке окон `[64][6]` и расчёте таргетов запрещено перешагивать через разрывы (`diff != 60000 мс`) и склеивать разные дни без проверки непрерывности.
2. **Временной сплит:** Разбиение на `train / val / test` выполняется строго по датам (`YYYY-MM-DD`) с защитным интервалом (`embargo`), чтобы исключить утечку будущего.
"""

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Аудит завершён: {len(csv_files)} файлов, {total_rows} строк. Отчёты сохранены.")

if __name__ == "__main__":
    run_audit()
