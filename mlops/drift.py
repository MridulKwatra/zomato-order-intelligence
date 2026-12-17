"""Drift detection: two-sample Kolmogorov-Smirnov test and Population Stability Index (PSI)."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

import src.features as F

NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def flag(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def _psi(expected_share, actual_share):
    e = np.where(expected_share > 0, expected_share, EPS)         # 1e-4 for empty bins
    a = np.where(actual_share > 0, actual_share, EPS)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(ref, act, n_bins=10):
    """10 bins whose edges are the reference quantiles; duplicate edges are dropped; the outer bins are open-ended so that
    values outside the reference range still count. Returns (psi, number of bins actually used)."""
    ref, act = pd.Series(ref).dropna().to_numpy(float), pd.Series(act).dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    cuts = np.concatenate([[-np.inf], edges[1:-1], [np.inf]])
    e = np.histogram(ref, bins=cuts)[0] / len(ref)
    a = np.histogram(act, bins=cuts)[0] / len(act)
    return _psi(e, a), len(cuts) - 1


def psi_weather(ref, act):
    def shares(s):
        s = s.fillna("missing")
        return np.array([(s == c).mean() for c in WEATHER_CATS])
    return _psi(shares(ref), shares(act))


def make_shifted(test, seed=42, shift_km=4.0, heavy_share=0.25):
    """distance_km + 4, and rows of every other weather value (missing included) relabelled heavy_rain, chosen at random
    (seed 42), until heavy_rain is exactly 25 percent of the rows (rounded to the nearest whole row)."""
    out = test.copy()
    out["distance_km"] = out["distance_km"] + shift_km             # missing distances stay missing
    target = int(round(heavy_share * len(out)))
    have = int((out["weather"] == "heavy_rain").sum())
    pool = out.index[out["weather"].ne("heavy_rain")].to_numpy()   # NaN weather counts as "not heavy_rain"
    pick = np.random.default_rng(seed).choice(pool, size=target - have, replace=False)
    out.loc[pick, "weather"] = "heavy_rain"
    assert int((out["weather"] == "heavy_rain").sum()) == target
    return out, have, target


def drift_table(ref, act):
    rows = []
    for c in NUMERIC:
        psi, bins = psi_numeric(ref[c], act[c])
        ks = ks_2samp(ref[c].dropna(), act[c].dropna())
        in_model = c in F.NUM_FEATURES
        rows.append({"feature": c + ("" if in_model else " (not a model feature)"), "bins used": bins,
                     "KS statistic": float(ks.statistic), "KS p-value": float(ks.pvalue), "PSI": psi, "flag": flag(psi)})
    w = psi_weather(ref["weather"], act["weather"])
    rows.append({"feature": "weather (clear, rain, heavy_rain, missing)", "bins used": 4, "KS statistic": None,
                 "KS p-value": None, "PSI": w, "flag": flag(w)})
    return pd.DataFrame(rows)
