"""Shared feature engineering for the ETA and cancellation models (Part B).

build_features is the FIRST step of every saved pipeline, so training and serving
run exactly the same code.
"""
import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

_REST_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "restaurants.csv")
_REST_CACHE = {}

PEAK_HOURS = (19, 21)             # inclusive
DIST_CUTS = (3.0, 6.0)            # short <= 3 km < medium <= 6 km < long

NUM_FEATURES = ["distance_km", "rider_load", "items", "order_value_inr", "promo_used",
                "avg_prep_min", "rating", "price_tier", "hour_sin", "hour_cos", "is_peak",
                "rest_freq", "dist_x_rain", "dist_x_heavy"]
CAT_FEATURES = ["weather", "payment_mode", "city", "cuisine", "dist_band"]


def _restaurants():
    if "df" not in _REST_CACHE:
        _REST_CACHE["df"] = pd.read_csv(_REST_PATH)
    return _REST_CACHE["df"]


def build_features(df, freq_counts):
    """Join restaurants, extract time features, encode hour, frequency-encode the
    restaurant, add interaction and binned features. Returns a new DataFrame."""
    out = df.copy()
    out = out.merge(_restaurants(), on="restaurant_id", how="left")

    ts = pd.to_datetime(out["order_ts"])
    out["hour"] = ts.dt.hour
    out["is_peak"] = ((out["hour"] >= PEAK_HOURS[0]) & (out["hour"] <= PEAK_HOURS[1])).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)

    # counts come from the training set (no target used) and travel inside the pipeline
    out["rest_freq"] = out["restaurant_id"].map(freq_counts).fillna(0).astype(float)

    weather = out["weather"].astype(object)
    out["weather"] = weather
    out["dist_x_rain"] = out["distance_km"] * (weather.isin(["rain", "heavy_rain"])).astype(float)
    out["dist_x_heavy"] = out["distance_km"] * (weather == "heavy_rain").astype(float)

    d = out["distance_km"]
    band = np.select([d.isna(), d <= DIST_CUTS[0], d <= DIST_CUTS[1]],
                     ["unknown", "short", "medium"], default="long")
    out["dist_band"] = band
    for c in ["city", "payment_mode", "cuisine"]:
        out[c] = out[c].astype(object)
    return out


def make_freq_counts(train):
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().items()}


def make_preprocessor(linear):
    """linear=True uses drop='first' one-hot (full-rank design with an intercept)."""
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, NUM_FEATURES), ("cat", cat, CAT_FEATURES)],
                             sparse_threshold=0)


def make_pipeline(model, freq_counts, linear):
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear)),
        ("model", model),
    ])


def eta_val_split(train):
    """The one ETA validation split (80/20, seed 42) used everywhere in Stage 1."""
    return train_test_split(train, test_size=0.2, random_state=42)