# Сравнение CatBoost с LightGBM для reversal 1m

## Протокол

Использованы те же разметка, 44 признака, train/validation/test, 35% train-подвыборка, cooldown 10 и допустимый lag 10. Порог **0.1** выбран по event F1 на validation. CatBoost: 300 итераций, depth=6, learning_rate=0,03, `auto_class_weights=Balanced`, ранняя остановка 30 итераций.

## Event-based результаты

| Модель | Сплит | События | Предсказания | TP | FP | FN | Precision | Recall | F1 | Lag median / p90 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CatBoost | Validation | 55231 | 65146 | 35727 | 29419 | 19504 | 0.5484 | 0.6469 | 0.5936 | 6.0 / 10.0 |
| CatBoost | Test | 76275 | 87761 | 49217 | 38544 | 27058 | 0.5608 | 0.6453 | **0.6001** | **6.0 / 10.0** |
| LightGBM | Validation | 55231 | 64707 | 36087 | 28620 | 19144 | 0.5577 | 0.6534 | 0.6018 | 6.0 / 10.0 |
| LightGBM | Test | 76275 | 86979 | 49780 | 37199 | 26495 | 0.5723 | 0.6526 | 0.6098 | 6.0 / 10.0 |
| periodic_10 | Test | 76275 | 118876 | 64434 | 54442 | 11841 | 0.5420 | 0.8448 | 0.6603 | 5.0 / 9.0 |

Per-bar CatBoost на test: Precision=0.1360, Recall=0.9915, F1=0.2392.

## Вывод

CatBoost уступил periodic_10 на 0.0603 F1; разница с LightGBM: -0.0098 F1. Преимущество над тривиальным бейзлайном не подтверждено.

## Важность признаков CatBoost

- `ret_1`: 16.7673
- `ret_3`: 15.7059
- `ret_5`: 15.7020
- `bar_body_pct`: 15.0318
- `close_pos_in_range_15`: 10.2924
- `reversal_price_pos20`: 4.2513
- `vol_ratio_10_30`: 4.0794
- `ret_10`: 3.2195
- `reversal_body_pct`: 2.1837
- `rd_diff_10`: 1.7948
- `rd_zscore_30`: 1.3600
- `rd_diff_3`: 1.2426
- `vol_std_30`: 1.2206
- `rd_diff_5`: 1.1501
- `reversal_range_atr`: 1.1427

## Артефакты

- Модель: `artifacts/reversal_catboost_1m.joblib`
- Манифест: `manifests/reversal-catboost-model-manifest.json`
