"""Data-cleaning helpers for the Zomato Order Intelligence capstone."""
from __future__ import annotations

import re
import pandas as pd

MISSING_AUDIT_COLUMNS = ["distance_km", "prep_time_min", "rider_load", "weather"]


def missing_count(df: pd.DataFrame) -> int:
    """Count missing cells across the four columns specified by the brief."""
    return int(df[MISSING_AUDIT_COLUMNS].isna().sum().sum())


def _parse_order_timestamp(value):
    if pd.isna(value):
        return pd.NaT
    value = str(value).strip()
    if re.match(r"^\d{4}-\d{2}-\d{2} ", value):
        return pd.to_datetime(value, format="%Y-%m-%d %H:%M", errors="coerce")
    return pd.to_datetime(value, format="%d/%m/%Y %H:%M", errors="coerce")


def clean_orders(df: pd.DataFrame, audit_rows: list | None = None) -> pd.DataFrame:
    """Apply the four required cleaning steps in the exact specified order.

    `audit_rows`, when supplied, receives one (step, rows, missing_cells) tuple
    after each step so the caller can write the Markdown audit table.
    """
    out = df.copy()
    log = audit_rows if audit_rows is not None else []

    # Step 1: exact duplicate rows.
    out = out.drop_duplicates(keep="first").copy()
    log.append(("Cleaning step 1: remove exact duplicates", len(out), missing_count(out)))

    # Step 2: standardise strings and convert the literal NA in weather.
    for col in out.select_dtypes(include="object").columns:
        out[col] = out[col].map(lambda x: x.strip() if isinstance(x, str) else x)
    out["city"] = out["city"].astype("string").str.title().str.strip()
    out["city"] = out["city"].replace({"Bangalore": "Bengaluru"})
    out["weather"] = out["weather"].replace("NA", pd.NA)
    log.append(("Cleaning step 2: standardise strings", len(out), missing_count(out)))

    # Step 3: correct types. Parse the two timestamp formats explicitly.
    out["order_value_inr"] = (
        out["order_value_inr"].astype("string")
        .str.replace(r"^INR\s*", "", regex=True)
        .str.replace(",", "", regex=False)
    )
    out["order_value_inr"] = pd.to_numeric(out["order_value_inr"], errors="coerce")
    out["order_ts"] = out["order_ts"].map(_parse_order_timestamp)
    log.append(("Cleaning step 3: correct data types", len(out), missing_count(out)))

    # Step 4: remove impossible item counts and negative distances.
    out = out.loc[(out["items"] != 0) & (out["distance_km"].isna() | (out["distance_km"] >= 0))].copy()
    log.append(("Cleaning step 4: remove impossible values", len(out), missing_count(out)))
    return out.reset_index(drop=True)


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame):
    """Flag value outliers using IQR fences learned from training only."""
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train_out, test_out = train.copy(), test.copy()
    train_out["is_value_outlier"] = ((train_out["order_value_inr"] < lower) | (train_out["order_value_inr"] > upper)).fillna(False).astype(int)
    test_out["is_value_outlier"] = ((test_out["order_value_inr"] < lower) | (test_out["order_value_inr"] > upper)).fillna(False).astype(int)
    return train_out, test_out, {"q1": float(q1), "q3": float(q3), "iqr": float(iqr), "lower": float(lower), "upper": float(upper)}


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame):
    """Impute numeric medians and weather mode from training data only."""
    train_out, test_out = train.copy(), test.copy()
    numeric_cols = train_out.select_dtypes(include="number").columns.tolist()
    medians = train_out[numeric_cols].median()
    for col, value in medians.items():
        train_out[col] = train_out[col].fillna(value)
        test_out[col] = test_out[col].fillna(value)
    weather_mode = train_out["weather"].mode(dropna=True).iloc[0]
    train_out["weather"] = train_out["weather"].fillna(weather_mode)
    test_out["weather"] = test_out["weather"].fillna(weather_mode)
    assert int(train_out.isna().sum().sum()) == 0, "Training imputation left missing values"
    assert int(test_out.isna().sum().sum()) == 0, "Test imputation left missing values"
    return train_out, test_out, {"numeric_medians": medians.to_dict(), "weather_mode": str(weather_mode)}
