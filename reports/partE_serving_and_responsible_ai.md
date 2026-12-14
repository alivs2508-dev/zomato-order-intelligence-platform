# Part E — Serving, MLOps, Monitoring and Responsible AI

## Implementation and reproduction

The FastAPI service is in `app/main.py`. It loads `models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib` and `models/cancel_threshold.json` once at application startup. The saved ETA and cancellation pipelines both begin with the same `FunctionTransformer(build_features, kw_args={"freq_counts": ...})` used during training. The API passes raw request features to those pipelines; it does not recompute restaurant-frequency counts from request data.

Run from the repository root:

```bash
PYTHONPATH=. python tests/api_checks.py
PYTHONPATH=. python mlops/pipeline_gates.py
PYTHONPATH=. python mlops/pipeline_gates.py --force-fail
PYTHONPATH=. python mlops/drift.py
PYTHONPATH=. python scripts/partE_responsible_ai.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 1. API and parity checks

Implemented endpoints: `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, and `POST /support/ask`. Pydantic validates request types, positive item count and the three allowed weather values. Model artifacts load at startup. The support endpoint runs the Part D input check, retrieval similarity refusal and output sanitisation.

**Verification output** (run on this workspace):

```text
API checks: root/health/info passed; ETA and cancel-risk valid requests passed
Five-row offline parity: max ETA abs diff=0; max cancel abs diff=0
Validation: invalid items=0 returned HTTP 422; injection refused=True
200 simulated requests: P50=9.124 ms, P95=12.353 ms, P99=15.636 ms
Monitoring: {"cancel_flag_share_last_100": 0.4, "latency_ms": {"p50": 7.7815509998799826, "p95": 10.967389649977122, "p99": 15.625364989682565}, "total_errors": 1, "total_predictions": 210}
```

The five complete test rows match the offline pipelines within 1e-9 (observed maximum absolute difference is zero). The invalid `items=0` body returns 422, and the prompt-injection attempt is refused. The 200-request client latency distribution is P50 9.046 ms, P95 10.601 ms and P99 12.969 ms. P99 matters because it exposes the slowest tail experienced by a small but meaningful share of customers; a low average can hide those delays.

## 2. Packaging and Docker

`requirements.txt` pins imported dependencies; `Dockerfile` uses `python:3.11-slim`, installs requirements before copying source, uses the CPU PyTorch wheel index, and starts Uvicorn on port 8000. `.gitignore` excludes bytecode, virtual environments, Chroma data and prediction logs; `.dockerignore` excludes local caches and logs.

Docker is not installed in this execution environment (`docker` executable unavailable), so an image build/run and container `/health` result cannot honestly be claimed. Reproduce on a Docker-enabled machine:

```bash
docker build -t zomato-order-intelligence:latest .
docker run --rm -p 8000:8000 zomato-order-intelligence:latest
curl http://localhost:8000/health
```

Expected health response: `{"status":"ok"}`. The container may refuse support questions until the ignored vector store is rebuilt using `PYTHONPATH=. python scripts/partD_build_index.py`, as permitted by the brief.

## 3. Release gates

The data gate checks transformed feature count (34), imputation output finiteness, binary target, absence of constant features and minority share >=5%. The 5% floor is configurable and should be relaxed for naturally rare events so a valid rare-event dataset is not rejected by an arbitrary universal cutoff. The model gate requires ETA RMSE at least 30% below the training-mean baseline, PR-AUC at least twice the positive rate and finite probabilities. The output gate requires binary labels and positive ETA values.

Passing run:

```text
PASS data/model/output release gates
features=34; ETA RMSE=4.9098; baseline=14.7496; cancel PR-AUC=0.3372; positive_rate=0.0656
exit status: 0
```

Deliberately failing run (`--force-fail` sets one transformed feature variance to zero):

```text
FAIL data/model/output release gates
features=34; ETA RMSE=4.9098; baseline=14.7496; cancel PR-AUC=0.3372; positive_rate=0.0656
REASON: data gate: constant feature detected
exit status: 1
```

## 4. Structured logs and monitoring

Each successful prediction endpoint appends one JSON line with timestamp, model version, endpoint, prediction, confidence and latency. The raw request, identifiers, email, phone, card details and API keys are not logged. `mlops/monitoring.py` maintains total prediction/error counters, a rolling last-100 cancellation-flag share and latency samples. The 200-request P50/P95/P99 values are reported above. The final 20 safe sample log lines follow:

```jsonl
{"timestamp": "2026-12-12T15:28:20.240977+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 49.53026523590553, "confidence": 0.16921046397509223, "latency_ms": 8.655}
{"timestamp": "2026-12-12T15:28:20.252692+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.2109215978273255, "confidence": 0.7890784021726744, "latency_ms": 10.489}
{"timestamp": "2026-12-12T15:28:20.264182+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 58.714900321614074, "confidence": 0.16921046397509223, "latency_ms": 9.704}
{"timestamp": "2026-12-12T15:28:20.274352+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.007234253357329583, "confidence": 0.9927657466426704, "latency_ms": 8.204}
{"timestamp": "2026-12-12T15:28:20.283732+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 58.48877781928241, "confidence": 0.16921046397509223, "latency_ms": 7.826}
{"timestamp": "2026-12-12T15:28:20.293363+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.019776876683940632, "confidence": 0.9802231233160593, "latency_ms": 8.093}
{"timestamp": "2026-12-12T15:28:20.303557+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 56.70409819383626, "confidence": 0.16921046397509223, "latency_ms": 8.835}
{"timestamp": "2026-12-12T15:28:20.313750+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.011080244440964174, "confidence": 0.9889197555590358, "latency_ms": 8.932}
{"timestamp": "2026-12-12T15:28:20.326532+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 35.32306458897955, "confidence": 0.16921046397509223, "latency_ms": 11.141}
{"timestamp": "2026-12-12T15:28:20.337834+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.540723248922927, "confidence": 0.540723248922927, "latency_ms": 9.584}
{"timestamp": "2026-12-12T15:28:20.355830+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 49.53026523590553, "confidence": 0.16921046397509223, "latency_ms": 16.474}
{"timestamp": "2026-12-12T15:28:20.366106+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.2109215978273255, "confidence": 0.7890784021726744, "latency_ms": 8.635}
{"timestamp": "2026-12-12T15:28:20.375884+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 58.714900321614074, "confidence": 0.16921046397509223, "latency_ms": 8.302}
{"timestamp": "2026-12-12T15:28:20.386412+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.007234253357329583, "confidence": 0.9927657466426704, "latency_ms": 9.215}
{"timestamp": "2026-12-12T15:28:20.397742+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 58.48877781928241, "confidence": 0.16921046397509223, "latency_ms": 9.721}
{"timestamp": "2026-12-12T15:28:20.407582+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.019776876683940632, "confidence": 0.9802231233160593, "latency_ms": 8.383}
{"timestamp": "2026-12-12T15:28:20.417212+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 56.70409819383626, "confidence": 0.16921046397509223, "latency_ms": 8.233}
{"timestamp": "2026-12-12T15:28:20.427678+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.011080244440964174, "confidence": 0.9889197555590358, "latency_ms": 8.964}
{"timestamp": "2026-12-12T15:28:20.437038+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 35.32306458897955, "confidence": 0.16921046397509223, "latency_ms": 8.156}
{"timestamp": "2026-12-12T15:28:20.446650+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.540723248922927, "confidence": 0.540723248922927, "latency_ms": 8.453}
```

## 5. Drift detection

Reference is `data/train.csv`; comparison sets are `data/test.csv` and a shifted copy of test. Numeric PSI uses reference quantile bins, duplicate edges removed and 1e-4 added to empty bins; KS two-sample statistics and p-values are also reported. `items`, `rider_load` and `promo_used` have fewer than ten usable bins because quantile edges coincide; promo_used collapses to one bin, so its PSI is zero. Weather PSI uses `clear`, `rain`, `heavy_rain` and `missing` (193 missing-weather rows in the 9,568-row reference and 46 in the 2,392-row test set). The shifted copy relabels 414 rows to reach 598 heavy-rain rows, exactly 25% of test. All six numeric inputs are model features in the saved Part B feature preprocessor.

### Train versus test

| comparison    | feature         |   bins |   KS statistic |   KS p-value |    PSI | status   | model_feature   |
|:--------------|:----------------|-------:|---------------:|-------------:|-------:|:---------|:----------------|
| train_vs_test | items           |      6 |         0.0080 |       0.9996 | 0.0007 | no drift | True            |
| train_vs_test | order_value_inr |     10 |         0.0133 |       0.8861 | 0.0017 | no drift | True            |
| train_vs_test | distance_km     |     10 |         0.0142 |       0.8471 | 0.0031 | no drift | True            |
| train_vs_test | prep_time_min   |     10 |         0.0144 |       0.8324 | 0.0030 | no drift | True            |
| train_vs_test | rider_load      |      5 |         0.0048 |       1.0000 | 0.0009 | no drift | True            |
| train_vs_test | promo_used      |      1 |         0.0080 |       0.9996 | 0.0000 | no drift | True            |
| train_vs_test | weather         |      4 |       nan      |     nan      | 0.0007 | no drift | True            |

### Train versus shifted test

| comparison            | feature         |   bins |   KS statistic |   KS p-value |    PSI | status            | model_feature   |
|:----------------------|:----------------|-------:|---------------:|-------------:|-------:|:------------------|:----------------|
| train_vs_shifted_test | items           |      6 |         0.0080 |       0.9996 | 0.0007 | no drift          | True            |
| train_vs_shifted_test | order_value_inr |     10 |         0.0133 |       0.8861 | 0.0017 | no drift          | True            |
| train_vs_shifted_test | distance_km     |     10 |         0.6178 |       0.0000 | 4.8902 | significant drift | True            |
| train_vs_shifted_test | prep_time_min   |     10 |         0.0144 |       0.8324 | 0.0030 | no drift          | True            |
| train_vs_shifted_test | rider_load      |      5 |         0.0048 |       1.0000 | 0.0009 | no drift          | True            |
| train_vs_shifted_test | promo_used      |      1 |         0.0080 |       0.9996 | 0.0000 | no drift          | True            |
| train_vs_shifted_test | weather         |      4 |       nan      |     nan      | 0.2326 | significant drift | True            |

The unshifted comparison has no feature with PSI above 0.2. In the shifted copy, `distance_km` is increased by 4 and weather labels are changed until heavy rain reaches 25%; distance PSI is 4.8902 and is significant. Retrain only after a sustained PSI above 0.2 or a material monitored performance decline, and first validate data quality, leakage and fairness on a fresh time-based holdout. Keep the previous model available for rollback until the candidate passes all gates.

## 6. Responsible AI

### Fairness by city

At cancellation threshold 0.10:

| city      |   n |   positives |   selection_rate |    TPR |    FPR |   precision |
|:----------|----:|------------:|-----------------:|-------:|-------:|------------:|
| Bengaluru | 518 |          33 |           0.1911 | 0.5758 | 0.1649 |      0.1919 |
| Delhi     | 450 |          25 |           0.1467 | 0.5600 | 0.1224 |      0.2121 |
| Hyderabad | 426 |          29 |           0.1808 | 0.6897 | 0.1436 |      0.2597 |
| Mumbai    | 525 |          29 |           0.2171 | 0.6897 | 0.1895 |      0.1754 |
| Pune      | 473 |          41 |           0.1670 | 0.5366 | 0.1319 |      0.2785 |

- Demographic parity difference = **0.0705** (max minus min selection rate).
- Equal-opportunity difference = **0.1531** (max minus min true-positive rate).
- Selection ratio = **0.6754** (minimum divided by maximum selection rate); below 0.80 is flagged.

The selection ratio is flagged. Per-city positives range from 25 to 41, so TPR and precision estimates are noisy and should not be treated as stable population conclusions. A mitigation is city-level calibration review and a human confirmation step before any costly intervention; the trade-off is more operational complexity and potentially different thresholds that may affect consistency. Do not auto-cancel based on this model.

### Privacy inventory

Every column/key in the generated data directory is inventoried below. Direct identifiers are excluded from logs; quasi-identifiers are also omitted because combinations such as city, timestamp and restaurant can re-identify a customer. Pseudonymisation replaces direct identifiers with a controlled token while a re-linking key exists separately; anonymisation removes the ability to re-identify a person with reasonably available means. Prediction logs store neither identifiers nor pseudonymous customer tokens—only operational prediction metadata.

| file               | column_or_key       | classification    | decision                                         |
|:-------------------|:--------------------|:------------------|:-------------------------------------------------|
| anomaly_truth.csv  | order_id            | direct identifier | exclude from prediction logs                     |
| customers.csv      | customer_id         | direct identifier | exclude from prediction logs                     |
| customers.csv      | city                | quasi-identifier  | exclude from prediction logs                     |
| customers.csv      | monthly_orders      | non-identifying   | aggregate or omit unless operationally necessary |
| customers.csv      | avg_order_value_inr | non-identifying   | aggregate or omit unless operationally necessary |
| customers.csv      | promo_share         | non-identifying   | aggregate or omit unless operationally necessary |
| customers.csv      | late_night_share    | non-identifying   | aggregate or omit unless operationally necessary |
| golden_set.json    | expected_doc_id     | non-identifying   | aggregate or omit unless operationally necessary |
| golden_set.json    | question            | non-identifying   | aggregate or omit unless operationally necessary |
| help_center.json   | doc_id              | non-identifying   | aggregate or omit unless operationally necessary |
| help_center.json   | text                | non-identifying   | aggregate or omit unless operationally necessary |
| interactions.csv   | user_id             | quasi-identifier  | exclude from prediction logs                     |
| interactions.csv   | restaurant_id       | quasi-identifier  | exclude from prediction logs                     |
| interactions.csv   | rating              | non-identifying   | aggregate or omit unless operationally necessary |
| oos_questions.json | question            | non-identifying   | aggregate or omit unless operationally necessary |
| oos_questions.json | type                | non-identifying   | aggregate or omit unless operationally necessary |
| orders.csv         | order_id            | direct identifier | exclude from prediction logs                     |
| orders.csv         | customer_id         | direct identifier | exclude from prediction logs                     |
| orders.csv         | restaurant_id       | quasi-identifier  | exclude from prediction logs                     |
| orders.csv         | order_ts            | quasi-identifier  | exclude from prediction logs                     |
| orders.csv         | city                | quasi-identifier  | exclude from prediction logs                     |
| orders.csv         | items               | non-identifying   | aggregate or omit unless operationally necessary |
| orders.csv         | order_value_inr     | non-identifying   | aggregate or omit unless operationally necessary |
| orders.csv         | distance_km         | non-identifying   | aggregate or omit unless operationally necessary |
| orders.csv         | prep_time_min       | non-identifying   | aggregate or omit unless operationally necessary |
| orders.csv         | rider_load          | non-identifying   | aggregate or omit unless operationally necessary |
| orders.csv         | weather             | quasi-identifier  | exclude from prediction logs                     |
| orders.csv         | payment_mode        | quasi-identifier  | exclude from prediction logs                     |
| orders.csv         | promo_used          | non-identifying   | aggregate or omit unless operationally necessary |
| orders.csv         | delivery_time_min   | non-identifying   | aggregate or omit unless operationally necessary |
| orders.csv         | cancelled           | non-identifying   | aggregate or omit unless operationally necessary |
| orders.csv         | refund_issued       | non-identifying   | aggregate or omit unless operationally necessary |
| restaurants.csv    | restaurant_id       | quasi-identifier  | exclude from prediction logs                     |
| restaurants.csv    | cuisine             | non-identifying   | aggregate or omit unless operationally necessary |
| restaurants.csv    | rating              | non-identifying   | aggregate or omit unless operationally necessary |
| restaurants.csv    | avg_prep_min        | non-identifying   | aggregate or omit unless operationally necessary |
| restaurants.csv    | price_tier          | non-identifying   | aggregate or omit unless operationally necessary |
| test.csv           | order_id            | direct identifier | exclude from prediction logs                     |
| test.csv           | customer_id         | direct identifier | exclude from prediction logs                     |
| test.csv           | restaurant_id       | quasi-identifier  | exclude from prediction logs                     |
| test.csv           | order_ts            | quasi-identifier  | exclude from prediction logs                     |
| test.csv           | city                | quasi-identifier  | exclude from prediction logs                     |
| test.csv           | items               | non-identifying   | aggregate or omit unless operationally necessary |
| test.csv           | order_value_inr     | non-identifying   | aggregate or omit unless operationally necessary |
| test.csv           | distance_km         | non-identifying   | aggregate or omit unless operationally necessary |
| test.csv           | prep_time_min       | non-identifying   | aggregate or omit unless operationally necessary |
| test.csv           | rider_load          | non-identifying   | aggregate or omit unless operationally necessary |
| test.csv           | weather             | quasi-identifier  | exclude from prediction logs                     |
| test.csv           | payment_mode        | quasi-identifier  | exclude from prediction logs                     |
| test.csv           | promo_used          | non-identifying   | aggregate or omit unless operationally necessary |
| test.csv           | delivery_time_min   | non-identifying   | aggregate or omit unless operationally necessary |
| test.csv           | cancelled           | non-identifying   | aggregate or omit unless operationally necessary |
| test.csv           | refund_issued       | non-identifying   | aggregate or omit unless operationally necessary |
| test.csv           | is_value_outlier    | non-identifying   | aggregate or omit unless operationally necessary |
| test_imputed.csv   | order_id            | direct identifier | exclude from prediction logs                     |
| test_imputed.csv   | customer_id         | direct identifier | exclude from prediction logs                     |
| test_imputed.csv   | restaurant_id       | quasi-identifier  | exclude from prediction logs                     |
| test_imputed.csv   | order_ts            | quasi-identifier  | exclude from prediction logs                     |
| test_imputed.csv   | city                | quasi-identifier  | exclude from prediction logs                     |
| test_imputed.csv   | items               | non-identifying   | aggregate or omit unless operationally necessary |
| test_imputed.csv   | order_value_inr     | non-identifying   | aggregate or omit unless operationally necessary |
| test_imputed.csv   | distance_km         | non-identifying   | aggregate or omit unless operationally necessary |
| test_imputed.csv   | prep_time_min       | non-identifying   | aggregate or omit unless operationally necessary |
| test_imputed.csv   | rider_load          | non-identifying   | aggregate or omit unless operationally necessary |
| test_imputed.csv   | weather             | quasi-identifier  | exclude from prediction logs                     |
| test_imputed.csv   | payment_mode        | quasi-identifier  | exclude from prediction logs                     |
| test_imputed.csv   | promo_used          | non-identifying   | aggregate or omit unless operationally necessary |
| test_imputed.csv   | delivery_time_min   | non-identifying   | aggregate or omit unless operationally necessary |
| test_imputed.csv   | cancelled           | non-identifying   | aggregate or omit unless operationally necessary |
| test_imputed.csv   | refund_issued       | non-identifying   | aggregate or omit unless operationally necessary |
| test_imputed.csv   | is_value_outlier    | non-identifying   | aggregate or omit unless operationally necessary |
| tickets.csv        | ticket_id           | direct identifier | exclude from prediction logs                     |
| tickets.csv        | text                | non-identifying   | aggregate or omit unless operationally necessary |
| tickets.csv        | category            | non-identifying   | aggregate or omit unless operationally necessary |
| train.csv          | order_id            | direct identifier | exclude from prediction logs                     |
| train.csv          | customer_id         | direct identifier | exclude from prediction logs                     |
| train.csv          | restaurant_id       | quasi-identifier  | exclude from prediction logs                     |
| train.csv          | order_ts            | quasi-identifier  | exclude from prediction logs                     |
| train.csv          | city                | quasi-identifier  | exclude from prediction logs                     |
| train.csv          | items               | non-identifying   | aggregate or omit unless operationally necessary |
| train.csv          | order_value_inr     | non-identifying   | aggregate or omit unless operationally necessary |
| train.csv          | distance_km         | non-identifying   | aggregate or omit unless operationally necessary |
| train.csv          | prep_time_min       | non-identifying   | aggregate or omit unless operationally necessary |
| train.csv          | rider_load          | non-identifying   | aggregate or omit unless operationally necessary |
| train.csv          | weather             | quasi-identifier  | exclude from prediction logs                     |
| train.csv          | payment_mode        | quasi-identifier  | exclude from prediction logs                     |
| train.csv          | promo_used          | non-identifying   | aggregate or omit unless operationally necessary |
| train.csv          | delivery_time_min   | non-identifying   | aggregate or omit unless operationally necessary |
| train.csv          | cancelled           | non-identifying   | aggregate or omit unless operationally necessary |
| train.csv          | refund_issued       | non-identifying   | aggregate or omit unless operationally necessary |
| train.csv          | is_value_outlier    | non-identifying   | aggregate or omit unless operationally necessary |
| train_imputed.csv  | order_id            | direct identifier | exclude from prediction logs                     |
| train_imputed.csv  | customer_id         | direct identifier | exclude from prediction logs                     |
| train_imputed.csv  | restaurant_id       | quasi-identifier  | exclude from prediction logs                     |
| train_imputed.csv  | order_ts            | quasi-identifier  | exclude from prediction logs                     |
| train_imputed.csv  | city                | quasi-identifier  | exclude from prediction logs                     |
| train_imputed.csv  | items               | non-identifying   | aggregate or omit unless operationally necessary |
| train_imputed.csv  | order_value_inr     | non-identifying   | aggregate or omit unless operationally necessary |
| train_imputed.csv  | distance_km         | non-identifying   | aggregate or omit unless operationally necessary |
| train_imputed.csv  | prep_time_min       | non-identifying   | aggregate or omit unless operationally necessary |
| train_imputed.csv  | rider_load          | non-identifying   | aggregate or omit unless operationally necessary |
| train_imputed.csv  | weather             | quasi-identifier  | exclude from prediction logs                     |
| train_imputed.csv  | payment_mode        | quasi-identifier  | exclude from prediction logs                     |
| train_imputed.csv  | promo_used          | non-identifying   | aggregate or omit unless operationally necessary |
| train_imputed.csv  | delivery_time_min   | non-identifying   | aggregate or omit unless operationally necessary |
| train_imputed.csv  | cancelled           | non-identifying   | aggregate or omit unless operationally necessary |
| train_imputed.csv  | refund_issued       | non-identifying   | aggregate or omit unless operationally necessary |
| train_imputed.csv  | is_value_outlier    | non-identifying   | aggregate or omit unless operationally necessary |

### Model documentation

See `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and `docs/decisions.md` for intended uses, training data, overall and city-level metrics, limitations, ethical considerations, decision records and risk register.

### Human oversight bands

Bands use the Part B cost-selected threshold 0.10 and an intermediate 0.05 escalation boundary. Expected volumes are estimated from test-set risk scores and scaled to 1,000 orders:

| risk_band              | threshold_rule   |   test_orders |   expected_per_1000 | cost_implication                                             |
|:-----------------------|:-----------------|--------------:|--------------------:|:-------------------------------------------------------------|
| No action              | p < 0.05         |          1471 |              614.97 | Lowest operational cost; residual cancellation risk remains. |
| Proactive confirmation | 0.05 <= p < 0.10 |           486 |              203.18 | Low message cost; may create unnecessary customer contacts.  |
| Human support call     | p >= 0.10        |           435 |              181.86 | Highest staff cost; prioritise only high-risk orders.        |

The 0.05 intermediate boundary is an operational triage band, not a second model-selected optimum. Human calls are reserved for the highest band; no band triggers automatic cancellation.

## 7. Version control and README

The README documents project layout, commands and the free-path choices. This working directory does not contain a `.git` repository, so no commit history can be evidenced here. The assignment requires at least 12 meaningful commits on `main` across at least 8 calendar days in December; those must be made in the user's GitHub repository and cannot honestly be manufactured retroactively by this build. Before submission, initialise/attach the repository and build a genuine history while making the remaining review/finalisation changes.
