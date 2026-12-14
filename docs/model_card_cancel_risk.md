# Model Card — Cancellation Risk

## Intended use
Prioritise supportive confirmation and human support for orders at elevated cancellation risk. The score must not automatically cancel an order or deny a customer service.

## Training data
Synthetic `data/train.csv` (9,568 rows); test set `data/test.csv` (2,392 rows). Positive class is `cancelled=1`. Leakage review excludes order ID, delivery outcome, refund outcome and audit-only outlier flag. Saved pipeline begins with frozen `build_features`.

## Metrics
Test PR-AUC **0.3372**; test positive rate **0.0656**. The selected threshold is **0.10**, chosen on training out-of-fold predictions using false-negative cost INR 120 and false-positive cost INR 15. Precision **0.2184**, recall **0.6051** at the selected operating point. By city, test cancellation prevalence and flagged share:

| City | Test n | Cancellation prevalence | Flag rate |
|---|---:|---:|---:|
| Bengaluru | 518 | 0.0637 | 0.1911 |
| Delhi | 450 | 0.0556 | 0.1467 |
| Hyderabad | 426 | 0.0681 | 0.1808 |
| Mumbai | 525 | 0.0552 | 0.2171 |
| Pune | 473 | 0.0867 | 0.1670 |

## Limitations
Synthetic data and a single time split limit generalisation. The low precision means many flagged orders will not cancel. City-level positive counts are small; group metrics are noisy. Probabilities may require recalibration as prevalence changes.

## Ethical considerations
A risk flag is a prompt for low-friction assistance, not punitive action. Do not auto-cancel or deprioritise customers. Monitor selection and error rates across cities, offer human review, and retain only the minimum operational data.
