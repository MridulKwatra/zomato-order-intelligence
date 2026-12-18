"""Part E task 6 (i, ii, iv): fairness by city, privacy classification of every data column, human-oversight bands.
Run: PYTHONPATH=. python scripts/partE_responsible_ai.py"""
import json

import joblib
import numpy as np
import pandas as pd

from mlops.fairness import fairness_measures, group_table
from src.report_sections import update_section
from src.reporting import md_table

REPORT, TITLE = "reports/partE_serving_and_responsible_ai.md", "# Part E: serving, MLOps, monitoring and responsible AI"
COST_FN, COST_FP, CALL_MULTIPLIER = 120, 15, 3          # INR; a human call is ASSUMED to cost 3 messages (replace with the real figure)
test, train = pd.read_csv("data/test.csv"), pd.read_csv("data/train.csv")
cancel = joblib.load("models/cancel_pipeline.joblib")
thr = float(json.load(open("models/cancel_threshold.json"))["threshold"])
p = cancel.predict_proba(test)[:, 1]
y, flag = test["cancelled"].to_numpy(), (p >= thr).astype(int)

# ------------------------------------------------------------------ (i) fairness
ft = group_table(y, flag, test["city"].to_numpy())
fm = fairness_measures(ft)
print(ft.round(4).to_string(index=False)); print({k: round(v, 4) for k, v in fm.items()})
assert len(ft) == 5
fair = f"""## Task 6 (i): fairness by city

Cancel-risk flag at the saved threshold ({thr:.2f}) on the test set ({len(test)} orders; {int(y.sum())} cancellations in total). Selection rate = share of orders flagged; TPR = share of real cancellations that are flagged; FPR = share of non-cancelled orders that are flagged.

{md_table(ft)}

| measure | value |
|---|---|
| demographic parity difference (largest minus smallest selection rate) | {fm['demographic parity difference']:.4f} |
| equal-opportunity difference (largest minus smallest TPR) | {fm['equal opportunity difference']:.4f} |
| selection ratio (smallest selection rate / largest) | {fm['selection ratio']:.3f} ({'flagged: below 0.80' if fm['selection ratio'] < 0.8 else 'not flagged: at or above 0.80'}) |

The number of positives per city ranges from {int(ft['positives'].min())} to {int(ft['positives'].max())}, so every TPR above rests on very few cases and a difference of a few points is well within noise."""
update_section(REPORT, "fairness", fair, TITLE)

# ------------------------------------------------------------------ (ii) privacy classification
D, Q, N = "direct identifier", "quasi-identifier", "non-identifying"
PRIV = {
 "orders.csv": {"order_id": (D, "unique record key: never written to prediction logs"),
                "customer_id": (D, "stable person-level key: drop from logs and model inputs; pseudonymise if a join is unavoidable"),
                "restaurant_id": (N, "identifies a business, not a person: keep"),
                "order_ts": (Q, "exact time plus city can single out an order: keep in the data, coarsen to the hour if shared"),
                "city": (Q, "coarse location: keep, never combined with finer location in shared data"),
                "items": (N, "keep"), "order_value_inr": (Q, "unusual basket values can single out an order: keep, bucket if shared"),
                "distance_km": (Q, "with city and restaurant it narrows down a home location: keep, bucket if shared"),
                "prep_time_min": (N, "keep (not used by the models)"), "rider_load": (N, "keep"), "weather": (N, "keep"),
                "payment_mode": (N, "category only, no card or account details: keep"), "promo_used": (N, "keep"),
                "delivery_time_min": (N, "keep (ETA target)"), "cancelled": (N, "keep (cancel-risk target)"), "refund_issued": (N, "keep")},
 "customers.csv": {"customer_id": (D, "person-level key: drop or pseudonymise in anything shared"),
                   "city": (Q, "coarse location: keep"),
                   "monthly_orders": (Q, "behavioural aggregate: together with the other three it is a fingerprint, so aggregate or bucket before sharing"),
                   "avg_order_value_inr": (Q, "behavioural aggregate: bucket before sharing"),
                   "promo_share": (Q, "behavioural aggregate: bucket before sharing"),
                   "late_night_share": (Q, "reveals daily habits: bucket before sharing")},
 "restaurants.csv": {"restaurant_id": (N, "business key: keep"), "cuisine": (N, "keep"), "rating": (N, "keep"),
                     "avg_prep_min": (N, "keep"), "price_tier": (N, "keep")},
 "interactions.csv": {"user_id": (D, "persistent panel key for a person: pseudonymise or drop in anything shared"),
                      "restaurant_id": (N, "business key: keep"),
                      "rating": (Q, "a rating history is a fingerprint of a person: share only in aggregate")},
 "tickets.csv": {"ticket_id": (D, "record key linking to a customer case: never logged"),
                 "text": (Q, "free text can contain names, phone numbers or order ids: scrub with the output-guard patterns before storing or sharing"),
                 "category": (N, "keep")},
 "anomaly_truth.csv": {"order_id": (D, "unique record key: used only to score detectors, never shared")},
 "help_center.json": {"doc_id": (N, "public policy identifier: keep"), "text": (N, "public policy text: keep")},
 "golden_set.json": {"question": (N, "synthetic test question: keep"), "expected_doc_id": (N, "keep")},
}
rows = []
for f, cols in PRIV.items():
    actual = list(pd.read_csv(f"data/{f}", nrows=0).columns) if f.endswith(".csv") else list(json.load(open(f"data/{f}"))[0].keys())
    assert set(actual) == set(cols), (f, set(actual) ^ set(cols))              # every column / key of every file is classified
    for c in actual:
        rows.append({"file": f, "column / key": c, "class": cols[c][0], "decision and reason": cols[c][1]})
pt = pd.DataFrame(rows)
print(pt["class"].value_counts().to_dict(), "columns classified:", len(pt))
priv = f"""## Task 6 (ii): privacy classification

Every column of the six generated CSV files and every key of the two JSON files ({len(pt)} entries; the run asserts that none is missing). The data are synthetic, so the classification describes how the same columns would be treated in a real deployment. Counts: {', '.join(f'{k}: {v}' for k, v in pt['class'].value_counts().items())}.

{md_table(pt)}"""
update_section(REPORT, "privacy", priv, TITLE)

# ------------------------------------------------------------------ (iv) human oversight bands from the Stage 2 cost sweep
sweep = pd.read_csv("experiments/cancel_threshold_sweep.csv")
n_pos = int(train["cancelled"].sum())
sweep["precision"] = (n_pos - sweep["FN"]) / ((n_pos - sweep["FN"]) + sweep["FP"]).clip(lower=1)
cmin = float(sweep["cost_per_1000"].min())
t_low = thr                      # the cost-optimal threshold from Stage 2 starts the medium band
ok = sweep[sweep["precision"] >= 0.5]
t_high = float(ok["threshold"].min()) if len(ok) else float(sweep.loc[sweep["precision"].idxmax(), "threshold"])
if t_high <= t_low:
    t_high = round(min(0.95, t_low + 0.10), 2)
bands = [("low risk", 0.0, t_low, "no action"), ("medium risk", t_low, t_high, "proactive confirmation message"),
         ("high risk", t_high, 1.01, "human support call")]
cost_of = {"no action": None, "proactive confirmation message": COST_FP, "human support call": COST_FP * CALL_MULTIPLIER}
orows, total = [], 0.0
for name, lo, hi, action in bands:
    m = (p >= lo) & (p < hi)
    n, canc = int(m.sum()), int(y[m].sum())
    cost = COST_FN * canc if action == "no action" else cost_of[action] * (n - canc)
    total += cost
    orows.append({"band": name, "probability range": f"{lo:.2f} to {min(hi, 1.0):.2f}", "action": action,
                  "orders per 1,000": n / len(test) * 1000, "cancellations per 1,000": canc / len(test) * 1000,
                  "cost per 1,000 (INR)": cost / len(test) * 1000})
ot = pd.DataFrame(orows)
single = (COST_FN * int(((y == 1) & (flag == 0)).sum()) + COST_FP * int(((y == 0) & (flag == 1)).sum())) / len(test) * 1000
print(sweep.loc[sweep.threshold.isin([t_low, thr, t_high]), ["threshold", "cost_per_1000", "precision"]].round(3).to_string(index=False))
print(ot.round(2).to_string(index=False)); print(f"three-band policy cost {total / len(test) * 1000:.1f}; single-threshold cost {single:.1f} per 1000")
over = f"""## Task 6 (iv): human oversight policy

Bands come from the Stage 2 cost sweep (`experiments/cancel_threshold_sweep.csv`, training out-of-fold predictions): the lower boundary **{t_low:.2f}** is the cost-optimal threshold chosen in Stage 2 (minimum expected cost {cmin:.1f} INR per 1,000 orders on the out-of-fold sweep), so the medium band flags exactly the orders the single-threshold flag would; the upper boundary **{t_high:.2f}** is the lowest threshold at which at least half of the flagged orders are real cancellations (out-of-fold precision), the point where a human call stops being mostly wasted. Volumes are measured on the test set, per 1,000 orders.

{md_table(ot)}

Cost uses the Stage 2 cost model (a missed cancellation costs INR {COST_FN}; an unnecessary confirmation message costs INR {COST_FP}). A human call is assumed to cost {CALL_MULTIPLIER} times a message (INR {COST_FP * CALL_MULTIPLIER}); this is an assumption to be replaced with the support team's real figure. Expected cost of the three-band policy: **INR {total / len(test) * 1000:.1f} per 1,000 orders**, against INR {single:.1f} for the single-threshold flag at {thr:.2f}. No band is used to refuse or delay an order: the actions only add a message or a call."""
update_section(REPORT, "oversight", over, TITLE)
print("report sections written: fairness, privacy, oversight")
