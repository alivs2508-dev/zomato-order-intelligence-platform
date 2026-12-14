# Part A — Data foundation and statistical audit

## 1. Cleaning-step log

Missing cells are counted only across `distance_km`, `prep_time_min`, `rider_load` and `weather`.

| Stage | Rows | Missing cells |
|---|---:|---:|
| Raw input | 12,400 | 1,245 |
| Cleaning step 1: remove exact duplicates | 12,000 | 1,200 |
| Cleaning step 2: standardise strings | 12,000 | 1,440 |
| Cleaning step 3: correct data types | 12,000 | 1,440 |
| Cleaning step 4: remove impossible values | 11,960 | 1,437 |
| Outlier flagging (train) | 9,568 | 1,148 |
| Outlier flagging (test) | 2,392 | 289 |
| Imputation (train) | 9,568 | 0 |
| Imputation (test) | 2,392 | 0 |

## 2. Split, outlier flags and imputation

- Cleaned order rows: **11,960**.
- Split: **9,568 train / 2,392 test** (80/20; `random_state=42`; stratified by `cancelled`).
- Training-only order-value IQR: Q1=404.00, Q3=1066.00, IQR=662.00; fences [-589.00, 2059.00].
- Outlier flags: **124 train** and **30 test**. Flagged rows are retained; values are not capped or removed.
- Training-only numeric medians: `{'order_id': 105974.0, 'customer_id': 905.0, 'restaurant_id': 120.0, 'items': 4.0, 'order_value_inr': 712.0, 'distance_km': 3.56, 'prep_time_min': 18.2, 'rider_load': 2.0, 'promo_used': 0.0, 'delivery_time_min': 52.1, 'cancelled': 0.0, 'refund_issued': 0.0, 'is_value_outlier': 0.0}`.
- Training-only weather mode: **clear**.
- Missing cells after imputation: train **0**, test **0**.
- Leakage control: the split is created before EDA, IQR fences and imputation; every reported statistic/test below uses the training split only. The held-out test split is not used for Part A inference.

## 3. Referential merges and pandas summaries

- Left-joined training rows: **9,568**. Restaurant unmatched rows: **0**; customer unmatched rows: **0**.
- Customer city is dropped before merge so the order's city remains the grouping key.

### Mean delivery time, order count and cancellation rate by city and weather

| city      | weather    |   mean_delivery_time_min |   order_count |   cancellation_rate |
|:----------|:-----------|-------------------------:|--------------:|--------------------:|
| Bengaluru | clear      |                  51.6830 |          1332 |              0.0593 |
| Bengaluru | heavy_rain |                  65.6164 |           140 |              0.1643 |
| Bengaluru | rain       |                  57.9879 |           420 |              0.0524 |
| Delhi     | clear      |                  51.3877 |          1304 |              0.0521 |
| Delhi     | heavy_rain |                  64.7141 |           149 |              0.1342 |
| Delhi     | rain       |                  57.2132 |           409 |              0.0465 |
| Hyderabad | clear      |                  51.4180 |          1249 |              0.0568 |
| Hyderabad | heavy_rain |                  65.8387 |           119 |              0.1176 |
| Hyderabad | rain       |                  56.6504 |           365 |              0.0630 |
| Mumbai    | clear      |                  51.4955 |          1502 |              0.0732 |
| Mumbai    | heavy_rain |                  64.6113 |           186 |              0.1344 |
| Mumbai    | rain       |                  58.1499 |           431 |              0.0742 |
| Pune      | clear      |                  51.6214 |          1372 |              0.0510 |
| Pune      | heavy_rain |                  67.6938 |           162 |              0.1605 |
| Pune      | rain       |                  57.2152 |           428 |              0.0561 |

### Percentage of orders with delivery time above 60 minutes by city

| city      |   pct_delivery_over_60 |
|:----------|-----------------------:|
| Bengaluru |                30.2854 |
| Mumbai    |                30.1085 |
| Delhi     |                30.7197 |
| Hyderabad |                29.1979 |
| Pune      |                30.0204 |

## 4. NumPy verification

Boolean masks and array reductions reproduce the pandas summaries without iterating over individual rows.
- Maximum absolute difference for per-city percentage table: **0.000000000000** percentage points.
- Maximum absolute difference for the 5 × 3 city/weather mean matrix: **0.000000000000** minutes.
- Both comparisons pass `np.allclose(..., atol=1e-6)`.

### NumPy 5 × 3 mean-delivery-time matrix (rows=cities, columns=clear/rain/heavy_rain)

|           |   clear |    rain |   heavy_rain |
|:----------|--------:|--------:|-------------:|
| Bengaluru | 51.6830 | 57.9879 |      65.6164 |
| Mumbai    | 51.4955 | 58.1499 |      64.6113 |
| Delhi     | 51.3877 | 57.2132 |      64.7141 |
| Hyderabad | 51.4180 | 56.6504 |      65.8387 |
| Pune      | 51.6214 | 57.2152 |      67.6938 |

## 5. Exploratory analysis (training set only)

### Skewness before and after log1p

| Feature           |   Skewness before log1p |   Skewness after log1p |
|:------------------|------------------------:|-----------------------:|
| delivery_time_min |                  0.7173 |                -0.0730 |
| order_value_inr   |                 10.5778 |                 0.6741 |

Interpretation: a reduction in absolute skewness after `log1p` indicates that the transform makes the right-skewed distribution more symmetric; the transformed feature is not substituted into the raw data files.

### Three numeric features most correlated with delivery time

| Feature | Pearson correlation with delivery_time_min |
|---|---:|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| rider_load | 0.1915 |

### Data-quality audit

| Dimension    | Observed defect                                                                                                                                                                     | Affected-row count (or stated count)                                              | Treatment / step                                                                                    |
|:-------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------|
| Accuracy     | Zero item counts: 25; negative distances: 15.                                                                                                                                       | 40                                                                                | Step 4: remove impossible values                                                                    |
| Completeness | After exact-duplicate removal: 1437 missing cells across the four audited fields, including 239 weather values created from literal 'NA'.                                           | 1437                                                                              | Step 2 converts 'NA'; remaining missing values are imputed using training-only statistics in task 4 |
| Consistency  | Timestamp formats normalised: 9916 year-first and 2484 day-first strings; city spelling/case variants standardised: 1028 rows; INR-prefixed text order values converted: 1254 rows. | Timestamp-format variants: 12400; city variants: 1028; text currency values: 1254 | Steps 2–3: standardise city strings and explicitly parse timestamps/INR values                      |
| Timeliness   | Timestamps outside 1 Jan–30 Apr 2026 after parsing: 0.                                                                                                                              | 0                                                                                 | Step 3 parses timestamps; assertion verifies the required time window                               |

Counts in the consistency row describe the two valid timestamp-format groups; these are format variants, not malformed timestamps. The completeness count reports missing cells in the three numeric fields plus literal `NA` weather entries, so it is a cell count rather than a deduplicated row count.

## 6. Hypothesis tests (training set only)

All tests use significance level α = 0.05. A p-value below 0.05 is treated as evidence against the null hypothesis.

### Test 1 — Delivery time for clear versus rain

- H0: the clear-weather and rain-weather delivery-time distributions have the same location (and, for the t-test, equal means).
- H1: the two weather groups differ.
- Shapiro–Wilk, clear sample (n=500): W=0.965823, p=2.17467e-09.
- Shapiro–Wilk, rain sample (n=500): W=0.982344, p=9.23174e-06.
- Choice: **Mann–Whitney U test**, because at least one sample rejects normality at 0.05.
- Test statistic: 89128.500000; p-value: 3.99596e-15; α=0.05.
- Decision: There is statistically significant evidence that delivery time differs between clear and rainy conditions.

### Test 2 — Delivery time across five cities

- H0: all five cities have the same delivery-time distribution (equal means under ANOVA).
- H1: at least one city differs.
- Test: **Kruskal–Wallis test** (selected consistently with the normality screen in Test 1).
- Test statistic: 2.993592; p-value: 0.558898; α=0.05.
- Decision: No statistically significant city difference was detected; this does not prove the city delivery times are identical.

### Test 3 — Payment mode and cancellation independence

- H0: `payment_mode` and `cancelled` are independent.
- H1: `payment_mode` and `cancelled` are associated.
Observed frequency table:

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

Expected frequency table under H0:

| payment_mode   |        0 |       1 |
|:---------------|---------:|--------:|
| card           | 1810.269 | 126.731 |
| cod            | 1701.858 | 119.142 |
| upi            | 4577.541 | 320.459 |
| wallet         |  852.331 |  59.669 |

- Chi-square statistic: 182.224912; degrees of freedom: 3; p-value: 2.91723e-39; α=0.05.
- Decision: There is evidence of an association between payment mode and cancellation in this training sample.
- A significant association does not prove payment mode causes cancellation: other variables (such as city, order value or customer behaviour) may influence both, and this is observational data.

### Test 4 — 95% confidence interval for mean delivery time

- Sample size n: **9,568**.
- Sample mean x̄: **53.9166 minutes**; sample standard deviation s: **14.5575 minutes**.
- 95% CI = x̄ ± 1.96 × s/√n = **[53.6249, 54.2083] minutes**.
- Correct interpretation: if this sampling procedure were repeated many times, about 95% of the intervals constructed this way would contain the true population mean; this particular interval either contains it or does not.

### Type I and Type II errors for Test 1

- Type I error: conclude that clear and rainy delivery times differ when, in truth, they do not.
- Type II error: fail to detect a real difference in clear and rainy delivery times.

## 7. Assertions and acceptance checks

- [x] No duplicate rows remain; exactly five required cities; items ≥ 1; distances > 0 where present; all timestamps parse and fall in the stated window; order values are numeric.
- [x] Reference cleaning counts match the specified sequence (12,400 → 12,000 → 12,000 → 12,000 → 11,960).
- [x] Train/test split is stratified and precedes all learned statistics; test data is not used to estimate fences, imputers, EDA statistics or hypothesis tests.
- [x] Both merge indicators have no unmatched rows.
- [x] NumPy and pandas summaries agree within 1e-6.
- [x] All four hypothesis tests include hypotheses, statistic, p-value, α and a business-language decision.
