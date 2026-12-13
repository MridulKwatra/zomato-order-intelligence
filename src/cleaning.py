import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

MISS_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
NUM_IMPUTE = ["distance_km", "prep_time_min", "rider_load"]


def load_raw(path="data/orders.csv"):
    # keep_default_na=False keeps the text "NA" until cleaning step 2
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _log(log, step, df):
    log.append({"step": step, "rows": len(df),
                "missing_cells": int(df[MISS_COLS].isna().sum().sum())})


def clean_orders(df):
    """Four cleaning steps, in order. Returns (clean_df, log)."""
    log = []
    df = df.copy()
    _log(log, "raw", df)

    # step 1: exact duplicates
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    _log(log, "1. remove duplicates", df)

    # step 2: standardise strings
    for c in ["city", "weather", "payment_mode"]:
        df[c] = df[c].astype("string").str.strip()
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace({"NA": pd.NA})
    _log(log, "2. standardise strings", df)

    # step 3: types
    val = (df["order_value_inr"].astype(str)
           .str.replace("INR", "", regex=False)
           .str.replace(",", "", regex=False).str.strip())
    df["order_value_inr"] = pd.to_numeric(val).astype(float)
    s = df["order_ts"].astype(str).str.strip()
    iso = s.str.match(r"^\d{4}-\d{2}-\d{2} ")
    a = pd.to_datetime(s[iso], format="%Y-%m-%d %H:%M")
    b = pd.to_datetime(s[~iso], format="%d/%m/%Y %H:%M")
    df["order_ts"] = pd.concat([a, b]).sort_index()
    _log(log, "3. correct types", df)

    # step 4: impossible values (NaN distance is kept; only negatives go)
    df = df[(df["items"] > 0) & ~(df["distance_km"] < 0)].reset_index(drop=True)
    _log(log, "4. remove impossible values", df)

    # leave weather as plain object so later code treats it uniformly
    df["city"] = df["city"].astype(object)
    df["weather"] = df["weather"].astype(object).where(df["weather"].notna(), np.nan)
    df["payment_mode"] = df["payment_mode"].astype(object)
    return df, log


def check_clean(df):
    assert not df.duplicated().any(), "duplicates remain"
    assert set(df["city"].unique()) == set(CITIES), df["city"].unique()
    assert (df["items"] >= 1).all()
    assert (df["distance_km"].dropna() > 0).all()
    assert df["order_ts"].notna().all()
    assert df["order_ts"].min() >= pd.Timestamp("2026-01-01 00:00")
    assert df["order_ts"].max() <= pd.Timestamp("2026-04-30 23:59")
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"])


def split_orders(df):
    return train_test_split(df, test_size=0.2, random_state=42, stratify=df["cancelled"])


def flag_outliers(train, test):
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < lo) | (d["order_value_inr"] > hi)).astype(int)
    return train, test, (lo, hi)


def impute_train_test(train, test):
    train, test = train.copy(), test.copy()
    for c in NUM_IMPUTE:
        m = train[c].median()          # training set only
        train[c] = train[c].fillna(m)
        test[c] = test[c].fillna(m)
    mode = train["weather"].mode()[0]  # training set only
    train["weather"] = train["weather"].fillna(mode)
    test["weather"] = test["weather"].fillna(mode)
    assert train[MISS_COLS].isna().sum().sum() == 0
    assert test[MISS_COLS].isna().sum().sum() == 0
    return train, test