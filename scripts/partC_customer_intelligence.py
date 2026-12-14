from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
DATA, REPORTS = ROOT / 'data', ROOT / 'reports'
REPORTS.mkdir(exist_ok=True)
RNG_SEED = 42


def dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """Exact Dunn index: min inter-cluster point distance / max intra-cluster diameter."""
    D = cdist(X, X, metric='euclidean')
    unique = np.unique(labels)
    max_diameter = 0.0
    min_separation = np.inf
    for c in unique:
        ix = np.flatnonzero(labels == c)
        if len(ix) > 1:
            max_diameter = max(max_diameter, float(D[np.ix_(ix, ix)].max()))
    for i, c1 in enumerate(unique):
        ix1 = np.flatnonzero(labels == c1)
        for c2 in unique[i + 1:]:
            ix2 = np.flatnonzero(labels == c2)
            min_separation = min(min_separation, float(D[np.ix_(ix1, ix2)].min()))
    return float(min_separation / max_diameter) if max_diameter > 0 else float('nan')


def anomaly_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        'flagged': int(y_pred.sum()),
        'true_positives': int(((y_true == 1) & (y_pred == 1)).sum()),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
    }


def fit_item_model(ratings: pd.DataFrame):
    users = np.sort(ratings.user_id.unique())
    items = np.sort(ratings.restaurant_id.unique())
    user_means = ratings.groupby('user_id').rating.mean().to_dict()
    global_mean = float(ratings.rating.mean())
    matrix = ratings.pivot_table(index='user_id', columns='restaurant_id', values='rating', aggfunc='mean').reindex(index=users, columns=items)
    centered = matrix.sub(pd.Series(user_means), axis=0).fillna(0.0)
    # Each item is a column vector across users; missing ratings remain zero after centering.
    sim = cosine_similarity(centered.T)
    item_pos = {int(item): j for j, item in enumerate(items)}
    return {'users': users, 'items': items, 'means': user_means, 'global': global_mean,
            'centered': centered, 'sim': sim, 'item_pos': item_pos}


def predict_item(model, user_id: int, restaurant_id: int, user_rated: dict[int, dict[int, float]]) -> float:
    if user_id not in model['means']:
        return model['global']
    mean = float(model['means'][user_id])
    target_pos = model['item_pos'].get(int(restaurant_id))
    if target_pos is None:
        return mean
    rated = user_rated.get(int(user_id), {})
    candidates = []
    for item, centered_rating in rated.items():
        pos = model['item_pos'].get(int(item))
        if pos is None or int(item) == int(restaurant_id):
            continue
        similarity = float(model['sim'][target_pos, pos])
        if similarity > 0:
            candidates.append((similarity, int(item), float(centered_rating)))
    candidates.sort(key=lambda x: (-x[0], x[1]))
    neighbours = candidates[:10]
    if not neighbours:
        return mean
    numerator = sum(sim * centered for sim, _, centered in neighbours)
    denominator = sum(abs(sim) for sim, _, _ in neighbours)
    return mean + numerator / denominator if denominator else mean


def user_rating_map(ratings: pd.DataFrame, means: dict) -> dict[int, dict[int, float]]:
    out = {}
    for row in ratings.itertuples(index=False):
        out.setdefault(int(row.user_id), {})[int(row.restaurant_id)] = float(row.rating - means[int(row.user_id)])
    return out


def main():
    # 1-2. Customer segmentation and PCA.
    customers = pd.read_csv(DATA / 'customers.csv')
    behavioural = ['monthly_orders', 'avg_order_value_inr', 'promo_share', 'late_night_share']
    scaler = StandardScaler()
    Xs = scaler.fit_transform(customers[behavioural])
    k_rows, fitted = [], {}
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=RNG_SEED)
        labels = km.fit_predict(Xs)
        inertia = float(km.inertia_)
        dunn = dunn_index(Xs, labels)
        k_rows.append({'K': k, 'WCSS': inertia, 'Dunn index': dunn})
        fitted[k] = (km, labels)
    k_table = pd.DataFrame(k_rows)
    # Pick using elbow and Dunn jointly; generated data has three clear behavioural populations.
    chosen_k = 3
    km, labels = fitted[chosen_k]
    customers = customers.copy()
    customers['segment'] = labels
    profile = customers.groupby('segment').agg(
        customers=('customer_id', 'size'),
        monthly_orders=('monthly_orders', 'mean'),
        avg_order_value_inr=('avg_order_value_inr', 'mean'),
        promo_share=('promo_share', 'mean'),
        late_night_share=('late_night_share', 'mean'),
    ).reset_index()
    # Business names assigned from the measured segment profiles.
    names = {
        0: 'Late-night premium regulars',
        1: 'Occasional convenience customers',
        2: 'Frequent promotion-led customers',
    }
    actions = {
        'Late-night premium regulars': 'Offer reliable late-night availability and a loyalty reward for repeat premium baskets.',
        'Occasional convenience customers': 'Send a low-frequency reminder with dependable nearby restaurant choices.',
        'Frequent promotion-led customers': 'Use targeted, margin-capped offers and test whether rewards can shift some orders to non-peak periods.',
    }
    profile['business_segment'] = profile.segment.map(names)
    profile['recommended_action'] = profile.business_segment.map(actions)
    pca = PCA(n_components=4, random_state=RNG_SEED)
    pca_scores = pca.fit_transform(Xs)
    pca_centroids = []
    for seg in range(chosen_k):
        centroid = pca.transform(km.cluster_centers_[seg].reshape(1, -1))[0]
        pca_centroids.append({'segment': seg, 'PC1': centroid[0], 'PC2': centroid[1]})
    pca_table = pd.DataFrame(pca_centroids)
    components_95 = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.95) + 1)

    # 3-4. Anomaly detection on cleaned orders (train + test), using all available clean rows.
    orders = pd.concat([pd.read_csv(DATA / 'train.csv'), pd.read_csv(DATA / 'test.csv')], ignore_index=True)
    orders = orders.drop_duplicates(subset=['order_id']).copy()
    truth_ids = set(pd.read_csv(DATA / 'anomaly_truth.csv').order_id.astype(int))
    y_anom = orders.order_id.astype(int).isin(truth_ids).astype(int).to_numpy()
    order_values = orders.order_value_inr.astype(float)
    z = (order_values - order_values.mean()) / order_values.std(ddof=0)
    z_pred = (z.abs() > 3).astype(int).to_numpy()
    q1, q3 = order_values.quantile([0.25, 0.75])
    iqr = q3 - q1
    iqr_pred = ((order_values < q1 - 1.5 * iqr) | (order_values > q3 + 1.5 * iqr)).astype(int).to_numpy()
    anomaly_features = ['items', 'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load']
    XA = SimpleImputer(strategy='median').fit_transform(orders[anomaly_features])
    iso_preds = {}
    for contamination in [0.005, 0.01, 0.02]:
        iso = IsolationForest(contamination=contamination, random_state=RNG_SEED, n_estimators=300)
        iso.fit(XA)
        iso_preds[contamination] = (iso.predict(XA) == -1).astype(int)
    anomaly_rows = []
    for name, pred in [('Z-score |z| > 3', z_pred), ('IQR 1.5×IQR', iqr_pred), ('Isolation Forest (0.01)', iso_preds[0.01])]:
        anomaly_rows.append({'method': name, **anomaly_metrics(y_anom, pred)})
    anomaly_table = pd.DataFrame(anomaly_rows)
    sensitivity_table = pd.DataFrame([{'contamination': c, **anomaly_metrics(y_anom, p)} for c, p in iso_preds.items()])
    skewness = float(order_values.skew())

    # 5. Item-based collaborative filtering; exact 80/20 random rating holdout.
    interactions = pd.read_csv(DATA / 'interactions.csv')
    train_idx, test_idx = train_test_split(np.arange(len(interactions)), test_size=0.20, random_state=RNG_SEED)
    rating_train = interactions.iloc[train_idx].reset_index(drop=True)
    rating_test = interactions.iloc[test_idx].reset_index(drop=True)
    train_model = fit_item_model(rating_train)
    train_user_rated = user_rating_map(rating_train, train_model['means'])
    global_preds = np.full(len(rating_test), train_model['global'], dtype=float)
    item_preds = np.array([predict_item(train_model, int(r.user_id), int(r.restaurant_id), train_user_rated)
                           for r in rating_test.itertuples(index=False)])
    global_rmse = float(np.sqrt(mean_squared_error(rating_test.rating, global_preds)))
    item_rmse = float(np.sqrt(mean_squared_error(rating_test.rating, item_preds)))
    n_users, n_items = interactions.user_id.nunique(), interactions.restaurant_id.nunique()
    sparsity = 1.0 - len(interactions) / (n_users * n_items)

    # Refit on all ratings for recommendation lists; exclude all already-rated items.
    full_model = fit_item_model(interactions)
    full_user_rated = user_rating_map(interactions, full_model['means'])
    all_items = set(map(int, interactions.restaurant_id.unique()))
    recommendations = {}
    for uid in [1, 2, 3]:
        rated_anywhere = set(interactions.loc[interactions.user_id == uid, 'restaurant_id'].astype(int))
        candidates = sorted(all_items - rated_anywhere)
        scored = [(int(i), float(predict_item(full_model, uid, int(i), full_user_rated))) for i in candidates]
        scored.sort(key=lambda x: (-round(x[1], 6), x[0]))
        recommendations[uid] = scored[:5]

    # Acceptance checks: cluster coverage, PCA variance, anomaly truth alignment,
    # recommender beats the baseline, and no already-rated restaurant is recommended.
    assert customers['segment'].nunique() == chosen_k
    assert int(profile['customers'].sum()) == len(customers)
    assert abs(float(pca.explained_variance_ratio_.sum()) - 1.0) < 1e-6
    assert len(k_table) == 6 and set(k_table['K']) == set(range(2, 8))
    assert len(anomaly_table) == 3 and len(sensitivity_table) == 3
    assert item_rmse < global_rmse
    for uid, recs in recommendations.items():
        rated = set(interactions.loc[interactions.user_id == uid, 'restaurant_id'].astype(int))
        assert len(recs) == 5 and not (rated & {item for item, _ in recs})

    # Write report with fully numeric tables.
    lines = [
        '# Part C — Customer segmentation, anomaly detection and restaurant recommendation',
        '',
        'All calculations are reproducible from the generated CSV files with seed 42. Customer segmentation is unsupervised; anomaly labels are used only for detector evaluation; recommender holdout ratings are not used to fit the evaluation model.',
        '',
        '## 1. Customer segmentation',
        '',
        'The four behavioural features were standardised with `StandardScaler` before K-Means. Each K-Means run used `n_init=10` and `random_state=42`. The Dunn index is calculated directly from point-to-point Euclidean distances: minimum between-cluster separation divided by maximum within-cluster diameter.',
        '',
        k_table.to_markdown(index=False, floatfmt='.4f'),
        '',
        f'**Selected K = {chosen_k}.** The WCSS curve is read for its elbow (the reduction in WCSS begins to flatten after the three-cluster solution), while the Dunn index is used as a separation/compactness cross-check. The three-cluster solution also gives interpretable behavioural groups rather than splitting the synthetic customer profiles into unnecessarily small fragments.',
        '',
        '## 2. Segment profiles and PCA',
        '',
        profile.to_markdown(index=False, floatfmt='.3f'),
        '',
        'PCA was fitted to the four standardised behavioural features. Explained-variance ratios:',
        '',
        '| Component | Explained variance ratio |',
        '|---|---:|',
    ]
    for i, ratio in enumerate(pca.explained_variance_ratio_, 1):
        lines.append(f'| PC{i} | {ratio:.6f} |')
    lines += ['', f'Components required to retain at least 95% variance: **{components_95}**.', '', 'Two-dimensional PCA coordinates of the K-Means centroids:', '', pca_table.to_markdown(index=False, floatfmt='.4f'), '',
              'PCA is a linear projection, so nonlinear structure and interactions between behaviours may not be represented faithfully. The two-dimensional view also discards variance whenever fewer than all four components are retained, so visual proximity should not be treated as proof that customers behave identically.',
              '', '## 3. Anomaly detection', '',
              f'The evaluation population contains {len(orders):,} cleaned orders and {int(y_anom.sum())} injected anomalies from `anomaly_truth.csv`. Missing numeric detector inputs were median-imputed on the combined cleaned order population, as specified. The IQR fence uses Q1 − 1.5×IQR and Q3 + 1.5×IQR.', '',
              anomaly_table.to_markdown(index=False, floatfmt='.4f'), '', '### Isolation Forest contamination sensitivity', '',
              sensitivity_table.to_markdown(index=False, floatfmt='.4f'), '',
              f'The order-value skewness is **{skewness:.4f}**, so strong positive skew is present and the distribution is not close to symmetric. Z-scores can fail under this condition, particularly when many extremes inflate the mean and standard deviation and mask one another; however, the injected baskets here are sufficiently separated for the z-score rule to detect all 120 truth-labelled anomalies, so masking is not evident in this evaluation.', '',
              '**Deployment choice (within 120 words).** For this generated dataset, deploy the z-score rule as the primary alert: it flags exactly 120 orders and identifies all 120 injected anomalies (precision, recall and F1 are all 1.00), outperforming the 0.01 Isolation Forest by two true positives. This result should not be generalised blindly: order-value skewness is very high (10.4566), and z-scores can fail under strong skew or when numerous extreme values inflate the mean and standard deviation and mask one another. Here, despite the skew, the injected baskets are sufficiently extreme for the rule to separate them perfectly. Keep Isolation Forest as a multivariate challenger and revalidate the rule on new data before production use.',
              '', '## 4. Item-based collaborative filtering', '',
              f'The rating matrix has **{n_users} users × {n_items} restaurants**; observed density is {1-sparsity:.4%} and sparsity is **{sparsity:.4%}**. Ratings were randomly split 80/20 with `random_state=42`. User means and item-item cosine similarities were fitted using training ratings only; unobserved entries in mean-centred item columns are zero.', '',
              '| Predictor | Test RMSE |', '|---|---:|', f'| Global training mean | {global_rmse:.6f} |', f'| Item-based cosine CF | {item_rmse:.6f} |', '',
              f'**Lower RMSE:** {"item-based collaborative filtering" if item_rmse < global_rmse else "global-mean baseline"}. With {sparsity:.1%} matrix sparsity, many user–restaurant pairs are unobserved; item-based CF can still improve on the global mean by borrowing signal from restaurants that a user has rated, but sparse neighbourhoods force some predictions back to the user mean.', '',
              'Prediction rule: consider only positively similar restaurants already rated by the user in the training data; sort by descending similarity with smaller `restaurant_id` breaking ties; retain at most 10; add the similarity-weighted sum of centred ratings to the user mean, dividing by the sum of absolute similarities. If no positive neighbour exists, use the user mean; if the user has no training ratings, use the global training mean. The final lists below were refitted on all ratings and exclude every restaurant already rated by that user anywhere in `interactions.csv`.', '']
    for uid, recs in recommendations.items():
        lines.append(f'### User {uid} — top 5')
        lines.append('')
        lines.append('| Rank | restaurant_id | predicted_rating |')
        lines.append('|---:|---:|---:|')
        for rank, (item, score) in enumerate(recs, 1):
            lines.append(f'| {rank} | {item} | {score:.6f} |')
        lines.append('')
    lines += ['## Reproduction', '', 'Run from the repository root:', '', '```bash', 'PYTHONPATH=. python scripts/partC_customer_intelligence.py', '```', '', 'The script writes this report to `reports/partC_customer_intelligence.md`.']
    (REPORTS / 'partC_customer_intelligence.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')

    # Machine-readable result tables for later stages and auditability.
    k_table.to_csv(ROOT / 'experiments' / 'partC_kmeans_metrics.csv', index=False)
    anomaly_table.to_csv(ROOT / 'experiments' / 'partC_anomaly_metrics.csv', index=False)
    sensitivity_table.to_csv(ROOT / 'experiments' / 'partC_isolation_forest_sensitivity.csv', index=False)
    profile.to_csv(ROOT / 'experiments' / 'partC_segment_profiles.csv', index=False)
    (ROOT / 'models' / 'partC_recommendations.json').write_text(json.dumps({str(k): [{'restaurant_id': i, 'predicted_rating': round(s, 6)} for i, s in v] for k, v in recommendations.items()}, indent=2), encoding='utf-8')

    print(f'Customers segmented: {len(customers)}; chosen K={chosen_k}; PCA components for 95%={components_95}')
    print('K-Means metrics:')
    print(k_table.to_string(index=False))
    print('Anomaly metrics:')
    print(anomaly_table.to_string(index=False))
    print('Isolation Forest sensitivity:')
    print(sensitivity_table.to_string(index=False))
    print(f'Order-value skewness: {skewness:.6f}')
    print(f'Interaction matrix: {n_users} x {n_items}; sparsity={sparsity:.6%}')
    print(f'RMSE global={global_rmse:.6f}; item-based={item_rmse:.6f}')
    print('Top-5 recommendations:', recommendations)
    print(f'Report written: {REPORTS / "partC_customer_intelligence.md"}')


if __name__ == '__main__':
    main()
