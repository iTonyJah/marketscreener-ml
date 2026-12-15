# Сравнение CatBoost с LightGBM для reversal 1m

## Протокол

Использованы те же разметка, 44 признака, train/validation/test, 35% train-подвыборка, cooldown 10 и допустимый lag 10. Порог **0.1** выбран по event F1 на validation. CatBoost: 300 итераций, depth=6, learning_rate=0,03, `auto_class_weights=Balanced`, ранняя остановка 30 итераций.

## Event-based результаты

| Модель | Сплит | События | Предсказания | TP | FP | FN | Precision | Recall | F1 | Lag median / p90 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CatBoost | Validation | 55231 | 66362 | 36081 | 30281 | 19150 | 0.5437 | 0.6533 | 0.5935 | 6.0 / 10.0 |
| CatBoost | Test | 76275 | 89205 | 49577 | 39628 | 26698 | 0.5558 | 0.6500 | **0.5992** | **6.0 / 10.0** |
| LightGBM | Validation | 55231 | 65957 | 35333 | 30624 | 19898 | 0.5357 | 0.6397 | 0.5831 | 6.0 / 10.0 |
| LightGBM | Test | 76275 | 88545 | 48606 | 39939 | 27669 | 0.5489 | 0.6372 | 0.5898 | 6.0 / 10.0 |
| periodic_10 | Test | 76275 | 120745 | 64826 | 55919 | 11449 | 0.5369 | 0.8499 | 0.6581 | 6.0 / 9.0 |

Per-bar CatBoost на test: Precision=0.1331, Recall=0.9916, F1=0.2347.

## Вывод

CatBoost уступил periodic_10 на 0.0589 F1; разница с LightGBM: +0.0094 F1. Преимущество над тривиальным бейзлайном не подтверждено.

## Важность признаков CatBoost

- `ret_1`: 17.6868
- `ret_3`: 15.1785
- `ret_5`: 14.7503
- `bar_body_pct`: 14.3417
- `close_pos_in_range_15`: 10.5805
- `reversal_price_pos20`: 4.0188
- `vol_ratio_10_30`: 3.4733
- `ret_10`: 2.8106
- `reversal_rsi14`: 2.6257
- `reversal_body_pct`: 2.1592
- `rd_zscore_30`: 1.7077
- `rd_diff_10`: 1.4751
- `rd_diff_3`: 1.2298
- `rd_diff_5`: 1.1937
- `vol_std_30`: 1.1419

## Артефакты

- Модель: `artifacts/reversal_catboost_1m.joblib`
- Манифест: `manifests/reversal-catboost-model-manifest.json`
