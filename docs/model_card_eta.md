# Model Card — Delivery ETA

## Intended use
Estimate delivery duration for operational planning, customer-facing ETA display and dispatch prioritisation. It is not a guarantee and must be refreshed when operating conditions shift.

## Training data
Synthetic order data from `data/train.csv` (9,568 rows); the held-out `data/test.csv` contains 2,392 rows. The saved pipeline starts with the same frozen `build_features` function used during training.

## Metrics
Overall test RMSE **4.9098 minutes**, MAE **3.54 minutes**, R² **0.8892**; training-mean baseline RMSE **14.7496 minutes**. By city (test):

| City | n | ETA RMSE (minutes) |
|---|---:|---:|
| Bengaluru | 518 | 4.701 |
| Delhi | 450 | 4.658 |
| Hyderabad | 426 | 4.920 |
| Mumbai | 525 | 4.809 |
| Pune | 473 | 5.440 |

## Limitations
All data are synthetic. The model may underperform on new restaurants, unusual weather, special events, missing or inaccurate prep-time estimates, and cities not represented in training. The model does not model uncertainty intervals.

## Ethical considerations
Do not use ETA estimates to penalise individual riders. Monitor errors by city and relevant operational segment; provide a human override for exceptional circumstances and avoid presenting an estimate as a promise.
