"""Group fairness measures for the cancel-risk flag, by city."""
import numpy as np
import pandas as pd


def group_table(y, flag, groups):
    rows = []
    for g in sorted(pd.unique(groups)):
        m = (groups == g)
        yt, f = y[m], flag[m]
        tp, fp = int(((yt == 1) & (f == 1)).sum()), int(((yt == 0) & (f == 1)).sum())
        pos, neg = int((yt == 1).sum()), int((yt == 0).sum())
        rows.append({"city": g, "orders": int(m.sum()), "positives": pos, "selection rate": f.mean(),
                     "TPR": tp / pos if pos else np.nan, "FPR": fp / neg if neg else np.nan,
                     "precision": tp / (tp + fp) if tp + fp else np.nan})
    return pd.DataFrame(rows)


def fairness_measures(t):
    sel = t["selection rate"]
    return {"demographic parity difference": float(sel.max() - sel.min()),
            "equal opportunity difference": float(t["TPR"].max() - t["TPR"].min()),
            "selection ratio": float(sel.min() / sel.max())}
