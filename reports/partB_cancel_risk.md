# Part B — Stage 2: Cancellation-risk classifier

## Framing and class imbalance

`cancelled=1` is the positive class: an order that is cancelled. A missed cancellation (false negative) costs INR 120; a false alarm (false positive) costs INR 15.
- Training counts: complete=8,942; cancelled=626; positive rate=0.0654.
- Test counts: complete=2,235; cancelled=157.
- Never-cancelled dummy accuracy: **0.9344**; no-skill PR-AUC: **0.0654** (the positive rate).
Accuracy can look excellent by predicting the majority class while missing most cancellations, and ROC-AUC can look reassuring because it rewards ranking across many easy negatives. PR-AUC focuses on precision and recall for the rare positive class, so it is the preferred headline metric.

## Leakage audit

- Deliberately leaky logistic regression ROC-AUC on test (with `delivery_time_min` and `refund_issued`): **0.9980**.
- `delivery_time_min` is the outcome being predicted after delivery; `refund_issued` is determined after a cancellation/refund decision. Neither exists at order placement, so both are excluded from every valid cancellation model.
- `prep_time_min` and `rider_load` are retained as estimates/current workload available at order time. IDs, target, post-outcome fields and audit-only flags are excluded.


| Column | Decision | Reason |
|---|---|---|
| `order_id` | Exclude | Direct order identifier; not a causal order-time signal. |
| `customer_id` | Exclude | Identifier; no customer-history feature is joined in this classifier. |
| `restaurant_id` | Exclude as raw ID | Raw identity can memorise; the training-only restaurant frequency feature is retained. |
| `delivery_time_min` | Exclude | Outcome observed after delivery; deliberate leakage demonstration only. |
| `cancelled` | Target | Positive label being predicted. |
| `refund_issued` | Exclude | Post-outcome refund decision; unavailable at order time. |
| `is_value_outlier` | Exclude | Audit-only flag, not an operational predictor. |
| `prep_time_min` | Keep | Preparation estimate is available when the order is placed. |
| `rider_load` | Keep | Current rider workload is an order-time operational signal. |

## Logistic regression at default threshold 0.5

### Default logistic regression

|                  |   Pred complete |   Pred cancelled |
|:-----------------|----------------:|-----------------:|
| Actual complete  |            2228 |                7 |
| Actual cancelled |             143 |               14 |
- P=0.6667, R=0.0892, F1=0.1573; hand calculation P=0.6667, R=0.0892, F1=0.1573; assertions passed.

### Class-weighted logistic regression

|                  |   Pred complete |   Pred cancelled |
|:-----------------|----------------:|-----------------:|
| Actual complete  |            1658 |              577 |
| Actual cancelled |              42 |              115 |
- P=0.1662, R=0.7325, F1=0.2709.

### Five test orders: class label versus probability

|    order_id |   predicted_class_at_0.5 |   predicted_probability |
|------------:|-------------------------:|------------------------:|
| 100376.0000 |                   0.0000 |                  0.0198 |
| 105045.0000 |                   0.0000 |                  0.2109 |
| 105272.0000 |                   0.0000 |                  0.0111 |
| 104708.0000 |                   0.0000 |                  0.0072 |
| 101619.0000 |                   1.0000 |                  0.5407 |
A class label is a thresholded decision; a probability is the model confidence/risk score and can be used to choose a different operating threshold.

## Five-fold stratified model comparison

Same StratifiedKFold splits (5 folds, shuffle=True, random_state=42) are used for every approach. SMOTE is inside an imbalanced-learn pipeline after fold-fitted preprocessing, so only each training fold is oversampled; validation folds and test rows are untouched.

| Approach               |   Precision |   Recall |     F1 |   PR AUC |   ROC AUC |   PR AUC fold SD |
|:-----------------------|------------:|---------:|-------:|---------:|----------:|-----------------:|
| Logistic default       |      0.4928 |   0.0543 | 0.0973 |   0.2619 |    0.7805 |           0.0398 |
| XGBoost weighted       |      0.1758 |   0.5991 | 0.2717 |   0.2575 |    0.7741 |           0.0275 |
| Logistic + SMOTE       |      0.1555 |   0.6870 | 0.2535 |   0.2482 |    0.7746 |           0.0368 |
| Logistic balanced      |      0.1530 |   0.6886 | 0.2503 |   0.2477 |    0.7781 |           0.0332 |
| Random forest balanced |      0.3114 |   0.2205 | 0.2564 |   0.2341 |    0.7639 |           0.0310 |

Chosen by highest mean CV PR-AUC: **Logistic default**. The top two means are within one fold standard deviation, so this is a near-tie; the highest mean PR-AUC still wins.

## Decision tree interpretability and pruning

- Unpruned tree PR-AUC: train=1.0000, test=0.0768; train-test gap=0.9232.
- Pruned tree PR-AUC: train=0.2033, test=0.2041; train-test gap=-0.0008.
- Root Gini: hand=0.122291609574; library=0.122291609574; assertion passed.
### Pruned tree rules (depth ≤ 4)

```text
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__avg_prep_min <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__avg_prep_min >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour_cos >  -1.08
|   |   |   |   |--- class: 0

```

## Threshold selection by expected business cost

- Threshold sweep: 0.05 to 0.95 inclusive, step 0.01, using training out-of-fold probabilities only.
- Selected threshold: **0.10**; minimum OOF cost: **5653.22 INR per 1,000 orders**.

| Test operating point | Threshold | Precision | Recall | Cost INR / 1,000 | Confusion matrix [ [TN, FP], [FN, TP] ] |
|---|---:|---:|---:|---:|---|
| Cost-optimised | 0.10 | 0.2184 | 0.6051 | 5242.47 | [[1895, 340], [62, 95]] |
| Default | 0.50 | 0.6667 | 0.0892 | 7217.81 | [[2228, 7], [143, 14]] |

## SHAP explanation (XGBoost tree explainer)

XGBoost SHAP is reported even if another candidate wins cross-validation; contributions are in raw log-odds space.

| Feature               |   Mean absolute SHAP |
|:----------------------|---------------------:|
| num__rider_load       |              0.46226 |
| num__order_value_inr  |              0.42060 |
| cat__payment_mode_cod |              0.40170 |
| num__distance_km      |              0.38240 |
| num__promo_used       |              0.22495 |

### Three representative test orders

| Order group      |   Base value | Top contributions                                                                      |   Raw margin |   Reconstructed margin | Operations interpretation                                                                                                                                                      |
|:-----------------|-------------:|:---------------------------------------------------------------------------------------|-------------:|-----------------------:|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Highest risk     |      0.06428 | num__distance_km +0.7574; cat__payment_mode_cod +0.6363; num__rider_load +0.4050       |      2.67721 |                2.67721 | Highest risk: strongest signals are num__distance_km, cat__payment_mode_cod, num__rider_load; use this score to prioritise a confirmation check, not to auto-cancel.           |
| Near median risk |      0.06428 | cat__payment_mode_cod +0.7211; num__avg_prep_min -0.6364; num__order_value_inr -0.5695 |     -0.98548 |               -0.98548 | Near median risk: strongest signals are cat__payment_mode_cod, num__avg_prep_min, num__order_value_inr; use this score to prioritise a confirmation check, not to auto-cancel. |
| Lowest risk      |      0.06428 | num__rider_load -1.1228; num__promo_used -0.6282; num__avg_prep_min -0.5849            |     -3.59770 |               -3.59770 | Lowest risk: strongest signals are num__rider_load, num__promo_used, num__avg_prep_min; use this score to prioritise a confirmation check, not to auto-cancel.                 |

For each selected order, base value plus all feature contributions reconstructs the raw XGBoost margin within 1e-4; all three assertions passed.

## Saved model artefacts

- `models/cancel_pipeline.joblib` size: **3,795 bytes** (limit 25 MB).
- `models/cancel_threshold.json` stores threshold 0.10.
- Never load a joblib/pickle model from an untrusted source.
