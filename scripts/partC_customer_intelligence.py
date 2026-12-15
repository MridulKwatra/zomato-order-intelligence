"""Part C: segmentation, anomaly detection, item-based recommender.
Run: PYTHONPATH=. python scripts/partC_customer_intelligence.py"""
import os

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import skew
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.reporting import md_table, write_report

SEED = 42
np.random.seed(SEED)
os.makedirs("reports", exist_ok=True)
OUT = ["# Part C: customer segmentation, anomaly detection and recommendation\n"]


def section(title, body):
    OUT.append(f"\n## {title}\n\n{body}\n")


# ============================================================ tasks 1-2: segmentation
FEATS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
cust = pd.read_csv("data/customers.csv")
Z = StandardScaler().fit_transform(cust[FEATS])


def dunn(X, labels):
    ks = np.unique(labels)
    diam = max(pdist(X[labels == k]).max() if (labels == k).sum() > 1 else 0.0 for k in ks)
    mind = min(cdist(X[labels == a], X[labels == b]).min()
               for i, a in enumerate(ks) for b in ks[i + 1:])
    return mind / diam


rows, models = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    models[k] = km
    rows.append({"K": k, "WCSS": km.inertia_, "Dunn": dunn(Z, km.labels_)})
ktab = pd.DataFrame(rows)
ktab["WCSS drop vs K-1"] = ktab["WCSS"].shift(1) - ktab["WCSS"]
best_dunn_k = int(ktab.loc[ktab["Dunn"].idxmax(), "K"])
drops = ktab["WCSS drop vs K-1"].to_numpy()
elbow_k = int(ktab["K"].iloc[1 + int(np.argmax(drops[1:-1] / drops[2:]))]) if len(drops) > 3 else 3
# elbow = the K after which the marginal drop falls most sharply (ratio of successive drops)
K = best_dunn_k if best_dunn_k == elbow_k else elbow_k
print("K table:\n", ktab.round(4).to_string(index=False))
print(f"elbow K {elbow_k}, best-Dunn K {best_dunn_k}, chosen K {K}")
section("Task 1: K-Means, WCSS and Dunn index (standardised features, 10 initialisations, seed 42)",
        f"{md_table(ktab.fillna(''))}\n\nElbow (largest sharpening of the WCSS curve): K = **{elbow_k}**. "
        f"Highest Dunn index: K = **{best_dunn_k}**. Chosen K = **{K}**.")

km = models[K]
cust["segment"] = km.labels_
prof = cust.groupby("segment").agg(size=("customer_id", "count"),
                                   **{f: (f, "mean") for f in FEATS}).reset_index()
names, actions = {}, {}
if K == 3:
    hi_orders = prof.loc[prof["monthly_orders"].idxmax(), "segment"]
    hi_value = prof.loc[prof["avg_order_value_inr"].idxmax(), "segment"]
    for s in prof["segment"]:
        if s == hi_orders:
            names[s], actions[s] = "Frequent promo hunters", "Targeted promo codes and a loyalty tier to keep frequency up without discounting every order"
        elif s == hi_value:
            names[s], actions[s] = "Late-night big spenders", "Late-night premium bundles and priority rider allocation after 10 pm"
        else:
            names[s], actions[s] = "Occasional low-value users", "Reactivation nudges and a first-repeat-order incentive"
else:
    for s in prof["segment"]:
        names[s], actions[s] = f"Segment {s}", "(define an action after reading the profile)"
prof.insert(1, "name", prof["segment"].map(names))
prof["action"] = prof["segment"].map(actions)

pca = PCA().fit(Z)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-6
n95 = int(np.argmax(np.cumsum(evr) >= 0.95) + 1)
pca2 = PCA(n_components=2).fit(Z)
cent = pca2.transform(km.cluster_centers_)
pca_tab = pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))], "explained_variance_ratio": evr,
                        "cumulative": np.cumsum(evr)})
cent_tab = pd.DataFrame({"segment": range(K), "name": [names[s] for s in range(K)], "PC1": cent[:, 0], "PC2": cent[:, 1]})
section("Task 2: segment profiles and PCA",
        f"Segment sizes and means of the original (unscaled) features:\n\n{md_table(prof)}\n\n"
        f"PCA on the four standardised features (ratios sum to {evr.sum():.6f}):\n\n{md_table(pca_tab)}\n\n"
        f"Components needed for 95% of the variance: **{n95}**.\n\nCluster centroids in the two-dimensional PCA space:\n\n{md_table(cent_tab)}")
print(prof[["segment", "size"] + FEATS].round(2).to_string(index=False))
print("PCA ratios", np.round(evr, 4), "components for 95%:", n95)

# ============================================================ tasks 3-4: anomalies
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
orders = pd.concat([train, test], ignore_index=True)
truth = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
IF_FEATS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
for c in IF_FEATS:
    orders[c] = orders[c].fillna(orders[c].median())
v = orders["order_value_inr"]
flags = {}
flags["z-score |z| > 3"] = (np.abs((v - v.mean()) / v.std(ddof=0)) > 3).to_numpy()
q1, q3 = v.quantile([0.25, 0.75])
flags["IQR rule (1.5 x IQR)"] = ((v < q1 - 1.5 * (q3 - q1)) | (v > q3 + 1.5 * (q3 - q1))).to_numpy()


def isoforest(c):
    m = IsolationForest(contamination=c, random_state=SEED).fit(orders[IF_FEATS])
    return m.predict(orders[IF_FEATS]) == -1


flags["Isolation forest (0.01)"] = isoforest(0.01)
is_true = orders["order_id"].isin(truth).to_numpy()


def score(name, f):
    tp, n = int((f & is_true).sum()), int(f.sum())
    p, r = tp / n if n else 0.0, tp / is_true.sum()
    return {"method": name, "flagged": n, "true_positives": tp, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0}


atab = pd.DataFrame([score(k, f) for k, f in flags.items()])
ctab = pd.DataFrame([score(f"contamination {c}", isoforest(c)) for c in (0.005, 0.01, 0.02)])
sk = skew(v)
print(atab.round(3).to_string(index=False)); print(ctab.round(3).to_string(index=False)); print("skew of order value:", round(sk, 3))
section("Tasks 3-4: abnormal-basket detection (cleaned orders, train and test together, median imputation)",
        f"{len(orders)} orders, {int(is_true.sum())} labelled anomalies in `anomaly_truth.csv`; skewness of order_value_inr on these "
        f"orders: {sk:.2f}.\n\n{md_table(atab)}\n\nIsolation forest sensitivity:\n\n{md_table(ctab)}")

# ============================================================ task 5: item-based collaborative filtering
inter = pd.read_csv("data/interactions.csv")
U, I = 3000, 80
sparsity = 1 - len(inter) / (U * I)
rng = np.random.default_rng(SEED)
perm = rng.permutation(len(inter))
n_te = int(round(0.2 * len(inter)))
te, tr = inter.iloc[perm[:n_te]].reset_index(drop=True), inter.iloc[perm[n_te:]].reset_index(drop=True)


def fit(df):
    """Mean-centre each user's ratings; item-item cosine similarity of the centred columns (unrated = 0)."""
    R = np.zeros((U, I)); M = np.zeros((U, I), bool)
    R[df.user_id.values - 1, df.restaurant_id.values - 1] = df.rating.values
    M[df.user_id.values - 1, df.restaurant_id.values - 1] = True
    cnt = M.sum(1)
    umean = np.where(cnt > 0, R.sum(1) / np.maximum(cnt, 1), np.nan)
    C = np.where(M, R - np.nan_to_num(umean)[:, None], 0.0)
    norm = np.sqrt((C ** 2).sum(0))
    S = (C.T @ C) / np.outer(norm, norm).clip(min=1e-12)
    S[(norm == 0)[:, None] | (norm == 0)[None, :]] = 0.0
    np.fill_diagonal(S, 0.0)
    return {"C": C, "M": M, "S": S, "umean": umean, "gmean": df.rating.mean()}


def predict(m, u, i):
    """u, i are 0-based. Rule from the brief: <=10 positive-similarity neighbours rated by u."""
    if np.isnan(m["umean"][u]):
        return m["gmean"]
    rated = np.where(m["M"][u])[0]
    sims = m["S"][i, rated]
    ok = sims > 0
    if not ok.any():
        return m["umean"][u]
    cand, s = rated[ok], sims[ok]
    order = np.lexsort((cand, -s))[:10]               # highest similarity, ties to the smaller restaurant_id
    cand, s = cand[order], s[order]
    return m["umean"][u] + (s * m["C"][u, cand]).sum() / np.abs(s).sum()


m_tr = fit(tr)
y = te.rating.values
p_glob = np.full(len(te), m_tr["gmean"])
p_item = np.array([predict(m_tr, u - 1, i - 1) for u, i in zip(te.user_id, te.restaurant_id)])
rmse = lambda p: float(np.sqrt(np.mean((y - p) ** 2)))
r_glob, r_item = rmse(p_glob), rmse(p_item)
print(f"sparsity {sparsity:.4f}; test RMSE global mean {r_glob:.4f}, item-based {r_item:.4f}")

m_all = fit(inter)
lists, listtxt = [], []
for uid in (1, 2, 3):
    u = uid - 1
    unrated = [i for i in range(I) if not m_all["M"][u, i]]
    preds = sorted(((round(float(predict(m_all, u, i)), 6), i + 1) for i in unrated), key=lambda t: (-t[0], t[1]))[:5]
    assert not any(m_all["M"][u, r - 1] for _, r in preds)
    lists.append({"user_id": uid, "ratings_given": int(m_all["M"][u].sum()),
                  "top 5 (restaurant: predicted rating)": ", ".join(f"{r}: {p:.3f}" for p, r in preds)})
    print("user", uid, [r for _, r in preds])
section("Task 5: item-based collaborative filtering",
        f"Interactions: {len(inter)} ratings; matrix {U} x {I}; sparsity **{sparsity:.4f}**. Hold-out: 20% of ratings "
        f"({len(te)}) chosen at random with seed 42; similarities and user means fitted on the {len(tr)} training ratings.\n\n"
        f"Prediction rule: neighbours are the restaurants the user rated in training with positive cosine similarity to the target "
        f"(on mean-centred columns); keep at most 10 with the highest similarity (ties to the smaller restaurant_id); prediction = "
        f"user mean + sum(sim x centred rating) / sum(|sim|); no positive neighbour gives the user mean; no training rating gives "
        f"the global training mean ({m_tr['gmean']:.3f}).\n\n"
        f"| predictor | test RMSE |\n|---|---|\n| global mean | {r_glob:.4f} |\n| item-based | {r_item:.4f} |\n\n"
        f"Top-5 lists after refitting on all {len(inter)} ratings (restaurants the user already rated anywhere are excluded; "
        f"sorted by rating rounded to 6 decimals, ties to the smaller restaurant_id):\n\n{md_table(pd.DataFrame(lists))}")

write_report("reports/partC_customer_intelligence.md", "".join(OUT))
print("report written: reports/partC_customer_intelligence.md")