# Part C — Customer segmentation, anomaly detection and restaurant recommendation

All calculations are reproducible from the generated CSV files with seed 42. Customer segmentation is unsupervised; anomaly labels are used only for detector evaluation; recommender holdout ratings are not used to fit the evaluation model.

## 1. Customer segmentation

The four behavioural features were standardised with `StandardScaler` before K-Means. Each K-Means run used `n_init=10` and `random_state=42`. The Dunn index is calculated directly from point-to-point Euclidean distances: minimum between-cluster separation divided by maximum within-cluster diameter.

|      K |      WCSS |   Dunn index |
|-------:|----------:|-------------:|
| 2.0000 | 3587.0425 |       0.1740 |
| 3.0000 |  900.6426 |       0.3342 |
| 4.0000 |  811.7905 |       0.0108 |
| 5.0000 |  741.7513 |       0.0138 |
| 6.0000 |  702.1487 |       0.0282 |
| 7.0000 |  667.2131 |       0.0282 |

**Selected K = 3.** The WCSS curve is read for its elbow (the reduction in WCSS begins to flatten after the three-cluster solution), while the Dunn index is used as a separation/compactness cross-check. The three-cluster solution also gives interpretable behavioural groups rather than splitting the synthetic customer profiles into unnecessarily small fragments.

## 2. Segment profiles and PCA

|   segment |   customers |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share | business_segment                 | recommended_action                                                                                     |
|----------:|------------:|-----------------:|----------------------:|--------------:|-------------------:|:---------------------------------|:-------------------------------------------------------------------------------------------------------|
|         0 |         338 |            5.076 |               647.268 |         0.150 |              0.402 | Late-night premium regulars      | Offer reliable late-night availability and a loyalty reward for repeat premium baskets.                |
|         1 |         842 |            3.063 |               280.618 |         0.101 |              0.054 | Occasional convenience customers | Send a low-frequency reminder with dependable nearby restaurant choices.                               |
|         2 |         620 |            9.008 |               421.314 |         0.451 |              0.097 | Frequent promotion-led customers | Use targeted, margin-capped offers and test whether rewards can shift some orders to non-peak periods. |

PCA was fitted to the four standardised behavioural features. Explained-variance ratios:

| Component | Explained variance ratio |
|---|---:|
| PC1 | 0.534105 |
| PC2 | 0.404573 |
| PC3 | 0.033699 |
| PC4 | 0.027622 |

Components required to retain at least 95% variance: **3**.

Two-dimensional PCA coordinates of the K-Means centroids:

|   segment |     PC1 |     PC2 |
|----------:|--------:|--------:|
|    0.0000 |  1.4340 |  2.2305 |
|    1.0000 | -1.5106 |  0.0398 |
|    2.0000 |  1.2697 | -1.2700 |

PCA is a linear projection, so nonlinear structure and interactions between behaviours may not be represented faithfully. The two-dimensional view also discards variance whenever fewer than all four components are retained, so visual proximity should not be treated as proof that customers behave identically.

## 3. Anomaly detection

The evaluation population contains 11,960 cleaned orders and 120 injected anomalies from `anomaly_truth.csv`. Missing numeric detector inputs were median-imputed on the combined cleaned order population, as specified. The IQR fence uses Q1 − 1.5×IQR and Q3 + 1.5×IQR.

| method                  |   flagged |   true_positives |   precision |   recall |     f1 |
|:------------------------|----------:|-----------------:|------------:|---------:|-------:|
| Z-score |z| > 3         |       120 |              120 |      1.0000 |   1.0000 | 1.0000 |
| IQR 1.5×IQR             |       156 |              120 |      0.7692 |   1.0000 | 0.8696 |
| Isolation Forest (0.01) |       120 |              118 |      0.9833 |   0.9833 | 0.9833 |

### Isolation Forest contamination sensitivity

|   contamination |   flagged |   true_positives |   precision |   recall |     f1 |
|----------------:|----------:|-----------------:|------------:|---------:|-------:|
|          0.0050 |   60.0000 |          60.0000 |      1.0000 |   0.5000 | 0.6667 |
|          0.0100 |  120.0000 |         118.0000 |      0.9833 |   0.9833 | 0.9833 |
|          0.0200 |  240.0000 |         120.0000 |      0.5000 |   1.0000 | 0.6667 |

The order-value skewness is **10.4566**, so strong positive skew is present and the distribution is not close to symmetric. Z-scores can fail under this condition, particularly when many extremes inflate the mean and standard deviation and mask one another; however, the injected baskets here are sufficiently separated for the z-score rule to detect all 120 truth-labelled anomalies, so masking is not evident in this evaluation.

**Deployment choice (within 120 words).** For this generated dataset, deploy the z-score rule as the primary alert: it flags exactly 120 orders and identifies all 120 injected anomalies (precision, recall and F1 are all 1.00), outperforming the 0.01 Isolation Forest by two true positives. This result should not be generalised blindly: order-value skewness is very high (10.4566), and z-scores can fail under strong skew or when numerous extreme values inflate the mean and standard deviation and mask one another. Here, despite the skew, the injected baskets are sufficiently extreme for the rule to separate them perfectly. Keep Isolation Forest as a multivariate challenger and revalidate the rule on new data before production use.

## 4. Item-based collaborative filtering

The rating matrix has **2996 users × 80 restaurants**; observed density is 8.2168% and sparsity is **91.7832%**. Ratings were randomly split 80/20 with `random_state=42`. User means and item-item cosine similarities were fitted using training ratings only; unobserved entries in mean-centred item columns are zero.

| Predictor | Test RMSE |
|---|---:|
| Global training mean | 1.175105 |
| Item-based cosine CF | 1.005450 |

**Lower RMSE:** item-based collaborative filtering. With 91.8% matrix sparsity, many user–restaurant pairs are unobserved; item-based CF can still improve on the global mean by borrowing signal from restaurants that a user has rated, but sparse neighbourhoods force some predictions back to the user mean.

Prediction rule: consider only positively similar restaurants already rated by the user in the training data; sort by descending similarity with smaller `restaurant_id` breaking ties; retain at most 10; add the similarity-weighted sum of centred ratings to the user mean, dividing by the sum of absolute similarities. If no positive neighbour exists, use the user mean; if the user has no training ratings, use the global training mean. The final lists below were refitted on all ratings and exclude every restaurant already rated by that user anywhere in `interactions.csv`.

### User 1 — top 5

| Rank | restaurant_id | predicted_rating |
|---:|---:|---:|
| 1 | 71 | 2.469076 |
| 2 | 58 | 2.343936 |
| 3 | 56 | 2.288605 |
| 4 | 46 | 2.282392 |
| 5 | 6 | 2.278685 |

### User 2 — top 5

| Rank | restaurant_id | predicted_rating |
|---:|---:|---:|
| 1 | 42 | 4.781524 |
| 2 | 68 | 4.723649 |
| 3 | 10 | 4.698831 |
| 4 | 8 | 4.680101 |
| 5 | 59 | 4.644614 |

### User 3 — top 5

| Rank | restaurant_id | predicted_rating |
|---:|---:|---:|
| 1 | 1 | 4.000000 |
| 2 | 11 | 4.000000 |
| 3 | 12 | 4.000000 |
| 4 | 13 | 4.000000 |
| 5 | 14 | 4.000000 |

## Reproduction

Run from the repository root:

```bash
PYTHONPATH=. python scripts/partC_customer_intelligence.py
```

The script writes this report to `reports/partC_customer_intelligence.md`.
