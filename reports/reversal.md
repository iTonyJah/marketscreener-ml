# Детекция разворота тренда (reversal) на 1m — с rd_*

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

Модель: LightGBM multiclass, 44 признаков. RSI14 и SMA20 slope рассчитываются rolling-методами и имеют online/offline parity на окне [64][6].

## 4. Event-based оценка

Предсказание возникает при пересечении порога максимальной turn-вероятности снизу вверх; направление выбирается по большей из TURN_DOWN/TURN_UP. Cooldown 10 баров, допустимый lag 10 баров. Одно предсказание сопоставляется максимум одному событию того же инструмента и направления. Порог **0.9** выбран по validation F1.

| Сплит | События | Предсказания | TP | FP | FN | Precision | Recall | F1 | Lag median / p90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation | 55231 | 30662 | 12747 | 17915 | 42484 | 0.4157 | 0.2308 | 0.2968 | 0.0 / 0.0 |
| Test | 76275 | 40723 | 17723 | 23000 | 58552 | 0.4352 | 0.2324 | **0.3030** | **0.0 / 0.0** |

Per-bar Macro F1 на test: **0.4848**. Recall по направлениям: TURN_UP=0.2153, TURN_DOWN=0.2495.

Periodic_10 на test: Precision=0.5420, Recall=0.8448, F1=0.6603, lag median/p90=5.0 / 9.0. Этот бейзлайн не имеет направления и служит верхним ориентиром частоты событий.


## 5. Направленный бейзлайн rd_value-дивергенции

| Сплит | Precision | Recall | F1 | Lag median / p90 |
|---|---:|---:|---:|---:|
| Validation | 0.4589 | 0.0913 | 0.1524 | 1.0 / 7.0 |
| Test | 0.4747 | 0.0888 | 0.1496 | 1.0 / 7.0 |

## 6. Вывод

LightGBM уступил periodic_10 на 0.3574 F1. Преимущество над тривиальным бейзлайном не подтверждено; отрицательный результат сохранён.

Естественная задержка подтверждения на test: mean=6.7426, median=5.0, p90=13.0 баров.

## 7. Важность признаков

- `ret_5`: 2746
- `ret_10`: 2173
- `rd_diff_10`: 1691
- `ret_3`: 1569
- `close_pos_in_range_15`: 1369
- `vol_ratio_10_30`: 1274
- `vol_std_30`: 1248
- `reversal_price_pos20`: 1248
- `rd_std_15`: 1229
- `rd_diff_5`: 1012
- `rd_diff_3`: 949
- `ret_1`: 927
- `rd_diff_1`: 883
- `rd_zscore_30`: 834
- `reversal_rsi14`: 796

## 8. Риск rd_value

Заказчик подтвердил пересчёт `rd_value` в v1. Метрики с `rd_*` являются offline-исследованием и не доказывают онлайн-качество. Для проверки используется отдельный сопоставимый прогон `python -m src.train_reversal --exclude-rd` без всех `rd_*` и `reversal_rd_*` признаков. Результат: `reports/reversal-no-rd.md`.

## 9. Ограничения и артефакты

Результаты получены на одном месяце и зависят от cooldown и допустимого lag. Исторические бинарные сравнения сохранены в `reports/reversal-catboost.md` и `reports/reversal-model-comparison.md`; они не являются результатами новой трёхклассовой модели.

- Метки: `artifacts/labels/reversal_labels_1m.csv.gz`
- Модель: `artifacts/reversal_lgbm_1m.joblib`
- Манифест: `manifests/reversal-model-manifest.json`
- Инференс: `src/infer_reversal.py` (`python -m src.infer_reversal`), обработка READY/WARMUP/STALE/INVALID/DUPLICATE через `WindowValidator`

## 10. Сопоставимый прогон без rd_*

Три класса, одинаковый временной сплит и protocol. В no-RD варианте исключены все `rd_*` / `reversal_rd_*`.

| Модель | Признаки | Precision test | Recall test | F1 test | Macro F1 test | Lag median / p90 |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM с RD | 44 | 0.4352 | 0.2324 | 0.3030 | 0.4848 | 0.0 / 0.0 |
| LightGBM без RD | 29 | 0.2497 | 0.2855 | 0.2664 | 0.4648 | 2.0 / 9.0 |

Изменение F1 без RD: **-0.0366**. Это сопоставление характеризует offline-вклад RD и не подтверждает доступность корректного RD онлайн.

Полный результат: `reports/reversal-no-rd.md`; манифест: `manifests/reversal-model-no-rd-manifest.json`.
