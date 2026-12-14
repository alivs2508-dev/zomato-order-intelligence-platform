"""Leakage-aware, reusable feature engineering for Part B."""
import numpy as np
import pandas as pd


def build_features(df, freq_counts):
    """Join restaurant metadata and create order-time features.

    Frequency counts are frozen from the training split and passed into the
    FunctionTransformer so inference never recomputes them.
    """
    x = df.copy()
    x["order_ts"] = pd.to_datetime(x["order_ts"], errors="coerce")
    x = x.merge(pd.read_csv("data/restaurants.csv"), on="restaurant_id", how="left", validate="many_to_one")
    hour = x["order_ts"].dt.hour
    x["hour"] = hour
    x["is_peak_hour"] = hour.between(19, 21).astype(int)
    x["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    x["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    x["restaurant_order_frequency"] = x["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    x["distance_x_rain"] = x["distance_km"].fillna(0) * x["weather"].isin(["rain", "heavy_rain"]).astype(int)
    x["distance_band"] = pd.cut(x["distance_km"], bins=[-np.inf, 3, 7, np.inf], labels=["short", "medium", "long"]).astype("object")
    # IDs, post-outcome fields, labels and target are deliberately not features.
    return x


NUMERIC_FEATURES = [
    "items", "order_value_inr", "distance_km", "prep_time_min", "rider_load",
    "promo_used", "hour", "is_peak_hour", "hour_sin", "hour_cos",
    "restaurant_order_frequency", "distance_x_rain", "rating", "avg_prep_min", "price_tier"
]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def make_preprocessor(drop_first=True, scale=True):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(numeric_steps)
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first" if drop_first else None, handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES)
    ], remainder="drop")
