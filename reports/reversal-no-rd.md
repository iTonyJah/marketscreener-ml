# Детекция разворота тренда (reversal) на 1m — без rd_*

## 1. Три канонических класса

- `-1` — `TURN_DOWN`: BUY_HOLD → SELL_HOLD;
- `0` — `NO_TURN`;
- `1` — `TURN_UP`: SELL_HOLD → BUY_HOLD.

LightGBM обучается как multiclass на `reversal_direction + 1`. Артефакт и инференс возвращают `event_probabilities` в порядке `TURN_DOWN / NO_TURN / TURN_UP`. Event matching проверяет совпадение направления.

## 2. Разметка

Генератор `src/labels/build_reversal_labels.py` использует deadband `max(0.0015, rolling_std_1m(30) * sqrt(10) * 0.8)` и минимум 5 баров состояния. Метка ставится на экстремум, а `label_available_timestamp` указывает подтверждение.

Неподтверждённый хвост после последнего подтверждённого разворота исключается через `label_valid=False`. Сегмент без подтверждённого разворота исключается полностью и автоматически не становится NO_TURN. `signal_barrier` не читается; разрывы и сутки не склеиваются.

Событий: **478,532**; валидных строк: **7,956,165**; доля: **6.015%**.

## 3. Временной сплит и признаки

Train ≤2026-10-20, validation 2026-10-21..23, test 2026-10-24..27.

| Сплит | Строк | События |
|---|---:|---:|
| Train (35%) | 1,483,579 | 112,316 |
| Validation | 738,113 | 55,231 |
| Test | 992,708 | 76,275 |

Модель: LightGBM multiclass, 29 признаков. RSI14 и SMA20 slope рассчитываются rolling-методами и имеют online/offline parity на окне [64][6].

## 4. Event-based оценка

Предсказание возникает при пересечении порога максимальной turn-вероятности снизу вверх; направление выбирается по большей из TURN_DOWN/TURN_UP. Cooldown 10 баров, допустимый lag 10 баров. Одно предсказание сопоставляется максимум одному событию того же инструмента и направления. Порог **0.2** выбран по validation F1.

| Сплит | События | Предсказания | TP | FP | FN | Precision | Recall | F1 | Lag median / p90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 55231 | 64783 | 16079 | 48704 | 39152 | 0.2482 | 0.2911 | 0.2680 | 2.0 / 9.0 |
| Test | 76275 | 87193 | 21776 | 65417 | 54499 | 0.2497 | 0.2855 | **0.2664** | **2.0 / 9.0** |

Per-bar Macro F1 на test: **0.4648**. Recall по направлениям: TURN_UP=0.2946, TURN_DOWN=0.2763.

Periodic_10 на test: Precision=0.5420, Recall=0.8448, F1=0.6603, lag median/p90=5.0 / 9.0. Этот бейзлайн не имеет направления и служит верхним ориентиром частоты событий.


## 6. Вывод

LightGBM уступил periodic_10 на 0.3939 F1. Преимущество над тривиальным бейзлайном не подтверждено; отрицательный результат сохранён.

Естественная задержка подтверждения на test: mean=6.7426, median=5.0, p90=13.0 баров.

## 7. Важность признаков

- `ret_5`: 3226
- `ret_3`: 2142
- `vol_ratio_10_30`: 2081
- `vol_std_30`: 2045
- `ret_10`: 2020
- `close_pos_in_range_15`: 1975
- `reversal_price_pos20`: 1607
- `reversal_rsi14`: 1411
- `ret_1`: 1295
- `bar_body_pct`: 1033
- `reversal_vwap_z20`: 864
- `ret_15`: 858
- `reversal_sma20_slope5`: 854
- `reversal_range_atr`: 803
- `vol_std_10`: 630

## 8. Риск rd_value

Заказчик подтвердил пересчёт `rd_value` в v1. Метрики с `rd_*` являются offline-исследованием и не доказывают онлайн-качество. Для проверки используется отдельный сопоставимый прогон `python -m src.train_reversal --exclude-rd` без всех `rd_*` и `reversal_rd_*` признаков. Результат: `reports/reversal-no-rd.md`.

## 9. Ограничения и артефакты

Результаты получены на одном месяце и зависят от cooldown и допустимого lag. Исторические бинарные сравнения сохранены в `reports/reversal-catboost.md` и `reports/reversal-model-comparison.md`; они не являются результатами новой трёхклассовой модели.

- Метки: `artifacts/labels/reversal_labels_1m.csv.gz`
- Модель: `artifacts/reversal_lgbm_1m_no_rd.joblib`
- Манифест: `manifests/reversal-model-no-rd-manifest.json`
- Инференс: `src/infer_reversal.py` (`python -m src.infer_reversal`), обработка READY/WARMUP/STALE/INVALID/DUPLICATE через `WindowValidator`
