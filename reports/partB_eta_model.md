# Part B — Stage 1: Delivery-time (ETA) regression

## Problem framing

- Target: `delivery_time_min` (minutes); supervised regression.
- Primary metric: RMSE in minutes. Baseline predicts the training-set mean for every order.
- Baseline test RMSE: **14.7496 minutes**. Success criterion: final test RMSE must be at least 30% lower than baseline.
## Feature engineering and leakage register

The saved pipeline begins with `FunctionTransformer(build_features, kw_args={...})`. Restaurant frequency counts are computed once from the training rows only; because they use no target, they are safe to freeze for inference.
`prep_time_min` is kept as a restaurant preparation estimate available at order placement; `rider_load` is kept as the current workload indicator available when the estimate is made. Both are imputed inside the fitted training pipeline.

| Excluded column   | Reason                                                       |
|:------------------|:-------------------------------------------------------------|
| order_id          | Identifier only; memorisation risk                           |
| customer_id       | Raw identifier; customer aggregates not joined in this model |
| restaurant_id     | Raw ID excluded; training-only frequency feature retained    |
| delivery_time_min | Target                                                       |
| cancelled         | Outcome not known when ETA is displayed                      |
| refund_issued     | Post-outcome field; unavailable at order time                |
| is_value_outlier  | Audit flag, not an operational predictor                     |

## Linear model and design matrix

- Dense design shape: (9568, 34); rank with intercept: **35**; expected columns including intercept: **35**.
- Largest linear coefficients by absolute magnitude (minutes; one-hot effects are relative to the dropped baseline category):

  - `cat__weather_heavy_rain`: +13.9244 minutes per unit / relative to baseline.
  - `num__distance_km`: +11.1034 minutes per unit / relative to baseline.
  - `cat__weather_rain`: +5.8556 minutes per unit / relative to baseline.

## k-nearest-neighbours cross-validation (5-fold, seed 42)

|       k |   mean_cv_rmse |   std_cv_rmse |
|--------:|---------------:|--------------:|
|  3.0000 |         7.7927 |        0.2016 |
|  5.0000 |         7.4066 |        0.2322 |
|  7.0000 |         7.2677 |        0.2503 |
|  9.0000 |         7.2085 |        0.2452 |
| 11.0000 |         7.1950 |        0.2424 |
| 13.0000 |         7.2028 |        0.2349 |
| 15.0000 |         7.2128 |        0.2412 |
| 17.0000 |         7.2481 |        0.2371 |
| 19.0000 |         7.2620 |        0.2358 |
| 21.0000 |         7.2807 |        0.2366 |
| 23.0000 |         7.2929 |        0.2429 |
| 25.0000 |         7.3217 |        0.2422 |
| 27.0000 |         7.3425 |        0.2435 |
| 29.0000 |         7.3670 |        0.2362 |
| 31.0000 |         7.3898 |        0.2305 |

Best k by mean CV RMSE: **11**.

## Regularisation

- Ridge best parameters: `{'model__alpha': np.float64(2.6826957952797246)}`, CV RMSE=4.7897.
- Lasso best parameters: `{'model__alpha': np.float64(0.0071968567300115215)}`, CV RMSE=4.7862; zero coefficients: **7**.
- Zeroed Lasso features: num__items, num__hour_sin, num__hour_cos, num__price_tier, cat__city_Mumbai, cat__payment_mode_wallet, cat__cuisine_Pizza.
- ElasticNet best parameters: `{'model__alpha': np.float64(0.0071968567300115215), 'model__l1_ratio': 0.8}`, CV RMSE=4.7886.
Lasso can set coefficients exactly to zero through its L1 penalty; Ridge uses an L2 penalty that shrinks coefficients but generally does not make them exactly zero.

### Ridge grid results (8 alpha values)

| Parameters                                          |   Mean CV RMSE |   Fold SD |
|:----------------------------------------------------|---------------:|----------:|
| {'model__alpha': np.float64(2.6826957952797246)}    |        4.78972 |   0.15337 |
| {'model__alpha': np.float64(0.3727593720314938)}    |        4.78975 |   0.15321 |
| {'model__alpha': np.float64(0.0517947467923121)}    |        4.78977 |   0.15319 |
| {'model__alpha': np.float64(0.0071968567300115215)} |        4.78978 |   0.15319 |
| {'model__alpha': np.float64(0.001)}                 |        4.78978 |   0.15318 |
| {'model__alpha': np.float64(19.306977288832496)}    |        4.79507 |   0.15430 |
| {'model__alpha': np.float64(138.9495494373136)}     |        4.92414 |   0.15717 |
| {'model__alpha': np.float64(1000.0)}                |        5.54421 |   0.17418 |

### Lasso grid results (8 alpha values)

| Parameters                                          |   Mean CV RMSE |   Fold SD |
|:----------------------------------------------------|---------------:|----------:|
| {'model__alpha': np.float64(0.0071968567300115215)} |        4.78620 |   0.15441 |
| {'model__alpha': np.float64(0.001)}                 |        4.78883 |   0.15335 |
| {'model__alpha': np.float64(0.0517947467923121)}    |        4.79311 |   0.16095 |
| {'model__alpha': np.float64(0.3727593720314938)}    |        5.26111 |   0.18141 |
| {'model__alpha': np.float64(2.6826957952797246)}    |        7.88392 |   0.21410 |
| {'model__alpha': np.float64(19.306977288832496)}    |       14.55606 |   0.14742 |
| {'model__alpha': np.float64(138.9495494373136)}     |       14.55606 |   0.14742 |
| {'model__alpha': np.float64(1000.0)}                |       14.55606 |   0.14742 |

### ElasticNet grid results (8 alpha values × 3 L1 ratios)

| Parameters                                                                  |   Mean CV RMSE |   Fold SD |
|:----------------------------------------------------------------------------|---------------:|----------:|
| {'model__alpha': np.float64(0.0071968567300115215), 'model__l1_ratio': 0.8} |        4.78860 |   0.15462 |
| {'model__alpha': np.float64(0.001), 'model__l1_ratio': 0.8}                 |        4.78901 |   0.15340 |
| {'model__alpha': np.float64(0.001), 'model__l1_ratio': 0.5}                 |        4.78933 |   0.15346 |
| {'model__alpha': np.float64(0.001), 'model__l1_ratio': 0.2}                 |        4.78977 |   0.15355 |
| {'model__alpha': np.float64(0.0071968567300115215), 'model__l1_ratio': 0.5} |        4.79642 |   0.15484 |
| {'model__alpha': np.float64(0.0071968567300115215), 'model__l1_ratio': 0.2} |        4.80776 |   0.15514 |
| {'model__alpha': np.float64(0.0517947467923121), 'model__l1_ratio': 0.8}    |        4.86548 |   0.16085 |
| {'model__alpha': np.float64(0.0517947467923121), 'model__l1_ratio': 0.5}    |        4.97385 |   0.15957 |
| {'model__alpha': np.float64(0.0517947467923121), 'model__l1_ratio': 0.2}    |        5.06397 |   0.15969 |
| {'model__alpha': np.float64(0.3727593720314938), 'model__l1_ratio': 0.8}    |        5.50653 |   0.18110 |
| {'model__alpha': np.float64(0.3727593720314938), 'model__l1_ratio': 0.5}    |        5.80284 |   0.18577 |
| {'model__alpha': np.float64(0.3727593720314938), 'model__l1_ratio': 0.2}    |        6.07975 |   0.19082 |
| {'model__alpha': np.float64(2.6826957952797246), 'model__l1_ratio': 0.8}    |        8.90458 |   0.20170 |
| {'model__alpha': np.float64(2.6826957952797246), 'model__l1_ratio': 0.5}    |        9.77131 |   0.18610 |
| {'model__alpha': np.float64(2.6826957952797246), 'model__l1_ratio': 0.2}    |       10.24737 |   0.17906 |
| {'model__alpha': np.float64(19.306977288832496), 'model__l1_ratio': 0.2}    |       14.07731 |   0.14955 |
| {'model__alpha': np.float64(19.306977288832496), 'model__l1_ratio': 0.5}    |       14.42940 |   0.14885 |
| {'model__alpha': np.float64(19.306977288832496), 'model__l1_ratio': 0.8}    |       14.55606 |   0.14742 |
| {'model__alpha': np.float64(138.9495494373136), 'model__l1_ratio': 0.2}     |       14.55606 |   0.14742 |
| {'model__alpha': np.float64(138.9495494373136), 'model__l1_ratio': 0.5}     |       14.55606 |   0.14742 |
| {'model__alpha': np.float64(138.9495494373136), 'model__l1_ratio': 0.8}     |       14.55606 |   0.14742 |
| {'model__alpha': np.float64(1000.0), 'model__l1_ratio': 0.2}                |       14.55606 |   0.14742 |
| {'model__alpha': np.float64(1000.0), 'model__l1_ratio': 0.5}                |       14.55606 |   0.14742 |
| {'model__alpha': np.float64(1000.0), 'model__l1_ratio': 0.8}                |       14.55606 |   0.14742 |

## Tree ensembles and importance

- Random forest out-of-bag R²: **0.8675**; ETA validation R²: **0.8674**; test R² (reporting only): **0.8657**.
- XGBoost early-stopping best iteration: **177**; validation RMSE: **4.9067**.
### Random forest impurity importance

| Feature                 |   Importance |
|:------------------------|-------------:|
| num__distance_km        |      0.56149 |
| num__prep_time_min      |      0.13811 |
| cat__distance_band_long |      0.05883 |
| num__distance_x_rain    |      0.05765 |
| num__avg_prep_min       |      0.02575 |

### Random forest permutation importance

| Feature       |   Importance |
|:--------------|-------------:|
| distance_km   |     10.86433 |
| prep_time_min |      3.20120 |
| weather       |      2.53953 |
| rider_load    |      0.79674 |
| order_ts      |      0.77151 |
Impurity importance measures split-based gain and can favour high-cardinality features; permutation importance measures validation-score deterioration when a feature is shuffled, so correlated predictors can share or mask importance.

## Validation, tuning and experiment tracking

- Selected model: **ElasticNet**, selected solely by ETA validation RMSE: `{"ElasticNet": 4.769094671548148, "Lasso": 4.769428493024941, "RandomForest": 5.363348261235416, "Ridge": 4.774330474596904, "XGBoost": 4.906731566245223}`.
- Randomised search sampled 20 configurations; exhaustive Ridge/Lasso/ElasticNet grids were evaluated using training folds.
- `data_version` SHA-256: `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`. Experiment log has 20 rows; test metrics appear only in the single `FINAL` row.

## Final test evaluation and residual analysis

- Final test RMSE: **4.9098 min**; MAE: **3.5417 min**; R²: **0.8892**.
- Improvement over baseline: **66.71%**; 30% criterion: **met**.
- Residual (actual − predicted) mean: **-0.0399 min**; standard deviation: **4.9106 min**.
### RMSE by city

| city      |   RMSE |
|:----------|-------:|
| Bengaluru | 4.7011 |
| Delhi     | 4.6578 |
| Hyderabad | 4.9200 |
| Mumbai    | 4.8094 |
| Pune      | 5.4396 |

### RMSE by distance band (cut points: short ≤3 km; medium >3 to 7 km; long >7 km)

| Distance band    |   Orders |    RMSE |   Residual SD |
|:-----------------|---------:|--------:|--------------:|
| short            |      950 |  3.6061 |        3.6080 |
| medium           |     1021 |  4.1877 |        4.1888 |
| long             |      330 |  5.5696 |        5.5728 |
| distance missing |       91 | 13.7346 |       13.7883 |

The error spread widens with distance: RMSE rises from 3.61 minutes (short) to 4.19 (medium) and 5.57 (long); missing-distance orders are least reliable at 13.73 minutes. Present the ETA as an estimate with an uncertainty range, especially for long-distance and missing-distance orders.

## Limitations

The least reliable city by test RMSE is **Pune**. A typical absolute error is about **3.54 minutes**, while RMSE is **4.91 minutes** and penalises larger misses more heavily. Performance can shift when weather, restaurant operations or rider availability change beyond the synthetic training period. This model uses a short synthetic time window, so it needs live monitoring and periodic retraining before operational use.

## Saved artefact

- File: `models/eta_pipeline.joblib`; size: **3,746 bytes** (limit 25 MB).
- SHA-256: `23c7f60bbc7ce4136e9369fc990272dce6bde149075030c0eab877b24d2d64b5`.
- Five-row test prediction reload assertion passed. Never load a joblib/pickle model file from an untrusted source.
