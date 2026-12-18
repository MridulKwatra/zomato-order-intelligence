"""Part E task 6 (iii): writes docs/model_card_eta.md, docs/model_card_cancel_risk.md and docs/decisions.md from live numbers.
Run once: PYTHONPATH=. python scripts/partE_docs.py   (existing files are kept unless --force is given, so edits are not lost)
Then read each file and put the wording in your own voice."""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, r2_score

from mlops.fairness import fairness_measures, group_table
from src.reporting import md_table

FORCE = "--force" in sys.argv
os.makedirs("docs", exist_ok=True)
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
eta, cancel = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
meta = json.load(open("models/cancel_threshold.json"))
thr = float(meta["threshold"])
rmse = lambda y, p: float(np.sqrt(mean_squared_error(y, p)))


def write(path, text):
    if os.path.exists(path) and not FORCE:
        print(f"kept existing {path} (use --force to overwrite)")
        return
    open(path, "w", encoding="utf-8").write(text)
    print("written", path)


# ---------------------------------------------------------------- ETA card
y, pe = test["delivery_time_min"].to_numpy(), eta.predict(test)
base = rmse(y, np.full(len(y), train["delivery_time_min"].mean()))
band = pd.cut(test["distance_km"], [-np.inf, 3, 6, np.inf], labels=["short (<= 3 km)", "medium (3 to 6 km)", "long (> 6 km)"]).astype(object).fillna("unknown distance")
hour = pd.to_datetime(test["order_ts"]).dt.hour
peak = np.where((hour >= 19) & (hour <= 21), "peak (19:00 to 21:59)", "off-peak")


def seg(col):
    rows = []
    for g in sorted(pd.unique(col)):
        m = np.asarray(col == g)
        rows.append({"segment": g, "orders": int(m.sum()), "RMSE (min)": rmse(y[m], pe[m]), "MAE (min)": float(mean_absolute_error(y[m], pe[m]))})
    return pd.DataFrame(rows)


segs = pd.concat([seg(test["city"].astype(object)), seg(band), seg(test["weather"].astype(object).fillna("missing")), seg(pd.Series(peak))])
est = eta.steps[-1][1]
write("docs/model_card_eta.md", f"""# Model card: delivery-time (ETA) model

**Model.** `{type(est).__name__}` ({', '.join(f'{k}={v}' for k, v in est.get_params().items() if k in ('alpha', 'max_iter'))}) inside a scikit-learn pipeline whose first step is `build_features`; saved as `models/eta_pipeline.joblib`.

## Intended use
Estimate the delivery time in minutes at the moment an order is placed, to show an expected arrival time to the customer and to help plan rider allocation. It must not be used to rate, rank or pay riders or restaurants, and it is not a promise to the customer: it is a point estimate without an interval.

## Training data
`data/train.csv` ({len(train)} cleaned synthetic orders from `data/generate_data.py`, seed 2026), target `delivery_time_min`. Features known at order time: distance, rider load, items, order value, promo use, weather, payment mode, city, time of day, and restaurant attributes (average preparation time, rating, price tier, cuisine, order frequency). `prep_time_min` is excluded because it is not known when the order is placed. Missing distance, rider load and weather are imputed (median and most frequent value) inside the pipeline.

## Metrics (test set, {len(test)} orders)
Baseline (predict the training mean): RMSE {base:.3f} min. Model: RMSE {rmse(y, pe):.3f} min, MAE {mean_absolute_error(y, pe):.3f} min, R-squared {r2_score(y, pe):.4f}; RMSE reduction {1 - rmse(y, pe) / base:.1%} (the release gate requires at least 30 percent).

By segment:

{md_table(segs)}

## Limitations
- The data are synthetic and cover one period; real traffic, events and seasons are not represented, so performance on real data is unknown.
- Error grows with distance (see the distance bands above), so long deliveries are the least reliable.
- One point estimate, no uncertainty interval; the output gate only checks that predictions are positive.
- If a restaurant is unknown the restaurant features are imputed, which makes the estimate less specific.

## Ethical considerations
An ETA shown to customers shapes expectations and complaints; under-estimates cause disappointment, over-estimates may lose orders. The estimate must not become a performance target for riders, who are exposed to weather and traffic they do not control. Error should be checked by city and distance band after every retraining so that no area is systematically given worse estimates.
""")

# ---------------------------------------------------------------- cancel-risk card
yc, pc = test["cancelled"].to_numpy(), cancel.predict_proba(test)[:, 1]
fc = (pc >= thr).astype(int)
tp, fp, fn = int(((yc == 1) & (fc == 1)).sum()), int(((yc == 0) & (fc == 1)).sum()), int(((yc == 1) & (fc == 0)).sum())
cost = (120 * fn + 15 * fp) / len(yc) * 1000
cost_half = (120 * int(((yc == 1) & (pc < 0.5)).sum()) + 15 * int(((yc == 0) & (pc >= 0.5)).sum())) / len(yc) * 1000
city = group_table(yc, fc, test["city"].to_numpy())
pay = group_table(yc, fc, test["payment_mode"].to_numpy()).rename(columns={"city": "payment mode"})
fm = fairness_measures(city)
write("docs/model_card_cancel_risk.md", f"""# Model card: cancellation-risk model

**Model.** {meta.get('model', 'unknown')} in a scikit-learn pipeline whose first step is `build_features`; saved as `models/cancel_pipeline.joblib`, with the decision threshold {thr:.2f} in `models/cancel_threshold.json`. Its probabilities come from a class-weighted model and should be read as a ranking score, not a calibrated probability.

## Intended use
Rank new orders by cancellation risk so that support can send a proactive confirmation message or, for the highest-risk orders, place a human call (bands in the Part E report). It must not be used to refuse, delay or penalise an order or a customer, or to treat cities or payment modes differently.

## Training data
`data/train.csv` ({len(train)} synthetic orders, seed 2026), target `cancelled` (positive rate {train['cancelled'].mean():.2%}). Same order-time features as the ETA model; `prep_time_min` is excluded because it is not known at order time and `refund_issued` is excluded because it is only known after the outcome.

## Metrics (test set, {len(test)} orders, {int(yc.sum())} cancellations)
PR-AUC {average_precision_score(yc, pc):.4f} (positive rate {yc.mean():.4f}; the release gate requires at least twice that). At threshold {thr:.2f}: precision {tp / max(tp + fp, 1):.3f}, recall {tp / max(tp + fn, 1):.3f}; expected cost INR {cost:.1f} per 1,000 orders (a missed cancellation INR 120, an unnecessary confirmation INR 15), against INR {cost_half:.1f} at the default threshold 0.5.

By city (selection rate = share flagged):

{md_table(city)}

Fairness measures by city: demographic parity difference {fm['demographic parity difference']:.4f}, equal-opportunity difference {fm['equal opportunity difference']:.4f}, selection ratio {fm['selection ratio']:.3f}.

By payment mode:

{md_table(pay)}

## Limitations
- Precision is low (about one flag in five is a real cancellation), so most confirmation messages are sent to customers who would not have cancelled; this is accepted because a missed cancellation costs eight times more.
- Each segment contains few cancellations, so the segment figures are noisy and small differences between cities should not be read as bias or as fairness.
- The data are synthetic; behaviour on real orders is unknown. The threshold was chosen on training out-of-fold predictions and must be re-derived after retraining.

## Ethical considerations
The flag changes how much attention a customer gets, so it must trigger only helpful actions (a message or a call). Monitor the selection rate and true-positive rate by city on every release, keep a human in the loop for the call band, and do not store customer identifiers in prediction logs.
""")

# ---------------------------------------------------------------- decisions and risk register
write("docs/decisions.md", f"""# Decision records and risk register

## DR-1: leave prep_time_min out of both models
- **Context.** The preparation time is only known after the restaurant has started the order, but both models predict at order time. A model that used it would look better offline and fail in production.
- **Decision.** Exclude `prep_time_min`; use the restaurant's average preparation time instead. The API does not accept the field.
- **Consequence.** Slightly lower offline accuracy, but the offline numbers are honest. The column is still monitored for drift and marked "not a model feature".

## DR-2: choose the cancel-risk threshold by business cost
- **Context.** Only about {train['cancelled'].mean():.1%} of orders are cancelled, so accuracy is meaningless and a missed cancellation (INR 120) costs eight times an unnecessary confirmation (INR 15).
- **Decision.** Pick the threshold with the lowest expected cost on training out-of-fold predictions ({thr:.2f}), never on the test set.
- **Consequence.** On the test set the cost is INR {cost:.1f} per 1,000 orders against INR {cost_half:.1f} at 0.5. The price is low precision, which the oversight bands manage.

## DR-3: build_features is the first step of every saved pipeline
- **Context.** Training-serving skew happens when serving code re-implements the feature logic.
- **Decision.** Both pipelines start with `FunctionTransformer(build_features, kw_args={{"freq_counts": ...}})`, so the API calls the same function and the training restaurant counts travel inside the pipeline. The service asserts this at start-up.
- **Consequence.** API and offline predictions are identical (difference 0.0 in `tests/api_checks.py`). Any change to feature code requires re-saving both pipelines.

## DR-4: support assistant defaults to retrieval with guardrails and a stub generator
- **Context.** The local 0.5B model sometimes wrote answers that reversed a policy (Part D), and its security classifier flagged nothing.
- **Decision.** The API uses the hybrid-plus-re-rank retriever, the similarity threshold 0.30, the keyword and heuristic injection guards and the output guard; the generator is the stub (quotes the best passage) unless `USE_LOCAL_MODEL=1`.
- **Consequence.** Answers are policy text, so they cannot invent amounts, but they are less conversational; out-of-scope questions that share vocabulary with the policies can still get an answer.

## DR-5: prediction logs hold no identifiers
- **Context.** Monitoring needs the model version, prediction, confidence and latency, not who placed the order.
- **Decision.** Log lines contain only those fields; request bodies, customer and order ids and question text are never written.
- **Consequence.** Logs cannot be joined back to customers (no debugging by customer), which is accepted in return for not holding personal data.

## Risk register

| risk | likelihood | impact | mitigation |
|---|---|---|---|
| Input drift (for example longer distances, more heavy rain) degrades both models | medium | high | PSI and KS monitoring with the retraining rule; release gates before every deployment |
| Low precision causes message fatigue for customers | high | medium | human-oversight bands; review the cost assumptions; re-tune the threshold after retraining |
| Small samples hide differences between cities | medium | medium | report positives per city; re-run the fairness table on more data before any decision |
| Support assistant gives a wrong or manipulated answer | high | high | retrieval-only answers, similarity threshold, input and output guards, human escalation; use a larger model before enabling generation |
| Personal data in free text or logs | low | high | output guard masks emails, phones and card numbers; no identifiers in logs |
| Training-serving skew after a code change | low | high | `build_features` inside the pipeline; API-versus-offline equality test in the release checks |
""")
