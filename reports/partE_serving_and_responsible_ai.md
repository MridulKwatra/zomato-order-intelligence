# Part E: serving, MLOps, monitoring and responsible AI

<!-- BEGIN logging -->

## Task 4: structured logging and metrics

Every prediction request appends one JSON line to `logs/predictions.jsonl` (gitignored) with `timestamp`, `model\_version`, `endpoint`, `prediction`, `confidence` and `latency\_ms`. The request body, personal data and keys are never written: the run asserts that none of the request field names, and no question text, appears anywhere in the log. For the ETA regression there is no probability, so its confidence is `null`; for cancel-risk it is max(p, 1 - p); for support it is the top similarity.

`mlops/monitoring.py` keeps a counter (total predictions: 200, total errors: 0), a gauge (share of the last 100 cancel-risk predictions that were flagged: 0.23) and a latency distribution (percentiles and a bucket histogram, available at `GET /metrics`).

200 simulated requests through the test client (90 ETA, 90 cancel-risk, 20 support questions):

|scope|n|P50 ms|P95 ms|P99 ms|
|-|-|-|-|-|
|all 200 requests|200|22.7950|294.6712|313.2789|
|/predict/cancel-risk|90|22.7595|27.9030|31.0744|
|/predict/eta|90|22.1415|27.6008|29.1563|
|/support/ask|20|295.7800|329.8353|340.9207|

The P99 matters more than the average because it is what the slowest one request in a hundred experiences: an average hides the occasional very slow responses that cause timeouts and unhappy customers, so service-level targets are set on the tail.

<!-- END logging -->

<!-- BEGIN api -->

## Task 1: API

`app/main.py` is a FastAPI application; the logic lives in `app/serving.py` (one `Service` object created once at start-up, which loads both pipelines from `models/`) and the Pydantic request models in `app/schemas.py` (items at least 1, weather one of clear, rain, heavy\_rain, city and payment mode restricted to their allowed values, promo\_used 0 or 1, unknown fields rejected; `prep\_time\_min` is not accepted because it is unknown when an order is placed).

|endpoint|returns|
|-|-|
|GET /|welcome message|
|GET /health|{"status": "ok"}|
|GET /info|model names, versions, thresholds, feature lists|
|GET /metrics|counter, gauge and latency distribution (see Task 4)|
|POST /predict/eta|eta\_minutes, model\_version|
|POST /predict/cancel-risk|cancel\_probability, flag, threshold, model\_version|
|POST /support/ask|answer, refused, sources, guardrails (input guard, content policy, threshold guard, output guard)|

**No training-serving skew.** Both saved pipelines (`models/eta\_pipeline.joblib`, `models/cancel\_pipeline.joblib`) start with `FunctionTransformer(build\_features, kw\_args={"freq\_counts": ...})`, so the service calls the very function used in training, and the training-set restaurant counts live inside that step instead of being recomputed from request data. `Service` asserts this at start-up.

Loaded models: ETA `Lasso` (version `eta-572a377a`); cancel-risk `XGBClassifier` (e) XGBoost scale\_pos\_weight, version `cancel-c9fd06f4`, saved threshold 0.55). The version is the first 8 characters of the SHA-256 of the model file, so a changed model always changes its version. Cancel-risk probabilities come from a class-weighted model and are best read as a ranking score.

`/support/ask` applies, in order: the Part D input guard (keyword level and the heuristic level 2, so that no language model is needed at request time), the harmful-content policy, retrieval with the best retriever and the similarity-threshold guard, and the output guard. The answer generator is the stub (it quotes the best passage) unless the environment variable `USE\_LOCAL\_MODEL=1` selects the local model.

`tests/api\_checks.py` asserts 200 for valid input, 422 for invalid bodies, agreement with the offline pipelines to within 1e-9 on five test rows, and a refused injection; its output is in `docs/verification\_log.md`.

<!-- END api -->

<!-- BEGIN packaging -->

## Task 2: packaging

`requirements.txt` pins every package the code imports. `.gitignore` excludes `\_\_pycache\_\_/`, virtual environments, the Chroma store (`chroma\_store/`) and the prediction logs (`logs/predictions.jsonl`); `.dockerignore` keeps the build context small. The Dockerfile starts from a slim Python image, sets a working directory, installs the requirements before copying the code (so the dependency layer is cached), installs the CPU build of PyTorch to keep the image small, and starts Uvicorn on port 8000 with host 0.0.0.0:

```
FROM python:3.12-slim

WORKDIR /app

# dependencies first, so this layer is cached until requirements.txt changes
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY . .

EXPOSE 8000
CMD \["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Inside the container `/support/ask` needs the model downloads and the Chroma store (rebuilt by `scripts/partD\_build\_index.py`); if they are missing the endpoint returns the refusal string with `refused` true, which is the accepted behaviour. The build and run evidence, or the statement that Docker was unavailable, is in `docs/verification\_log.md`.

<!-- END packaging -->

<!-- BEGIN gates -->

## Task 3: release gates

`mlops/pipeline\_gates.py` implements three gates, prints a pass or fail with the reasons for each, and exits with status 1 if any gate fails. Data-quality gate (on `data/train.csv`): no missing values after the pipeline's imputation, exactly 36 model features for the cancel-risk pipeline and 31 for the ETA pipeline, a binary `cancelled` target, no constant feature, minority-class share at least 5%. Model gate: ETA test RMSE at least 30 percent below the baseline (predict the training mean), cancel-risk PR-AUC at least twice the positive rate, no NaN probabilities. Output gate: cancel-risk labels only 0 or 1 and every ETA prediction positive.

The minority-share threshold is configurable (`--min-minority`) because a naturally rare event such as cancellation can legitimately fall below a fixed share, and the threshold is then relaxed on purpose and documented instead of being silently dropped.

One passing run and one deliberately failing run (the training data with one feature column made constant); the command-line outputs with the exit statuses are in `docs/verification\_log.md`:

|run|gate|result|details|
|-|-|-|-|
|real training data|data quality|PASS|{"rows": 9568, "minority\_share": 0.0654}|
|real training data|model|PASS|{"eta\_rmse": 5.572, "baseline\_rmse": 14.75, "reduction": 0.6223, "pr\_auc": 0.3222, "positive\_rate": 0.0656}|
|real training data|output|PASS|{"min\_eta": 22.22, "label\_values": \[0, 1]}|
|training data with distance\_km made constant|data quality|FAIL|eta: constant feature(s) \['num\_\_distance\_km', 'cat\_\_dist\_band\_medium', 'cat\_\_dist\_band\_short', 'cat\_\_dist\_band\_unknown']; cancel: constant feature(s) \['num\_\_distance\_km', 'cat\_\_dist\_band\_long', 'cat\_\_dist\_band\_medium', 'cat\_\_dist\_band\_short', 'cat\_\_dist\_band\_unknown']|
|training data with distance\_km made constant|model|PASS|{"eta\_rmse": 5.572, "baseline\_rmse": 14.75, "reduction": 0.6223, "pr\_auc": 0.3222, "positive\_rate": 0.0656}|
|training data with distance\_km made constant|output|PASS|{"min\_eta": 22.22, "label\_values": \[0, 1]}|

<!-- END gates -->

<!-- BEGIN drift -->
## Task 5: drift detection

Reference: `data/train.csv` (9568 rows; 193 with missing weather). Compared with (a) `data/test.csv` (2392 rows; 46 with missing weather) and (b) a shifted copy of the test set. Six numeric inputs are monitored whether or not they are model features (`prep_time_min` is excluded from the models because it is unknown at order time, so it is marked "not a model feature"); missing values are ignored. Numeric PSI uses 10 bins with the reference quantiles as edges (duplicate edges dropped, so the bin count is reported; the outer bins are open-ended so shifted values still count; 1e-4 added to empty bins); PSI = sum of (actual share - expected share) x ln(actual share / expected share). Weather PSI is over clear, rain, heavy_rain and missing. Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift.

Shifted copy: distance_km + 4, and rows of every other weather value (missing included) relabelled heavy_rain, chosen at random with seed 42, until heavy_rain is exactly 25 percent of the rows: 184 of 2392 rows were heavy_rain, so 414 rows were relabelled to reach 598.

**(a) Test set against the training reference**

| feature | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|
| items | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min (not a model feature) | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (clear, rain, heavy_rain, missing) | 4 | nan | nan | 0.0007 | no drift |

**(b) Shifted test set against the training reference**

| feature | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|
| items | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | 10 | 0.6178 | 0.0000 | 4.8945 | significant drift |
| prep_time_min (not a model feature) | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (clear, rain, heavy_rain, missing) | 4 | nan | nan | 0.2326 | significant drift |

Acceptance check: the shifted distance_km PSI is 4.895 (above 0.2) and the largest PSI in the unshifted comparison is 0.003 (not above 0.2).
<!-- END drift -->

<!-- BEGIN fairness -->
## Task 6 (i): fairness by city

Cancel-risk flag at the saved threshold (0.55) on the test set (2392 orders; 157 cancellations in total). Selection rate = share of orders flagged; TPR = share of real cancellations that are flagged; FPR = share of non-cancelled orders that are flagged.

| city | orders | positives | selection rate | TPR | FPR | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.2143 | 0.6667 | 0.1835 | 0.1982 |
| Delhi | 450 | 25 | 0.1867 | 0.6000 | 0.1624 | 0.1786 |
| Hyderabad | 426 | 29 | 0.1878 | 0.6552 | 0.1537 | 0.2375 |
| Mumbai | 525 | 29 | 0.2419 | 0.7241 | 0.2137 | 0.1654 |
| Pune | 473 | 41 | 0.1924 | 0.5854 | 0.1551 | 0.2637 |

| measure | value |
|---|---|
| demographic parity difference (largest minus smallest selection rate) | 0.0552 |
| equal-opportunity difference (largest minus smallest TPR) | 0.1388 |
| selection ratio (smallest selection rate / largest) | 0.772 (flagged: below 0.80) |

The number of positives per city ranges from 25 to 41, so every TPR above rests on very few cases and a difference of a few points is well within noise.
<!-- END fairness -->

<!-- BEGIN privacy -->
## Task 6 (ii): privacy classification

Every column of the six generated CSV files and every key of the two JSON files (38 entries; the run asserts that none is missing). The data are synthetic, so the classification describes how the same columns would be treated in a real deployment. Counts: non-identifying: 21, quasi-identifier: 11, direct identifier: 6.

| file | column / key | class | decision and reason |
|---|---|---|---|
| orders.csv | order_id | direct identifier | unique record key: never written to prediction logs |
| orders.csv | customer_id | direct identifier | stable person-level key: drop from logs and model inputs; pseudonymise if a join is unavoidable |
| orders.csv | restaurant_id | non-identifying | identifies a business, not a person: keep |
| orders.csv | order_ts | quasi-identifier | exact time plus city can single out an order: keep in the data, coarsen to the hour if shared |
| orders.csv | city | quasi-identifier | coarse location: keep, never combined with finer location in shared data |
| orders.csv | items | non-identifying | keep |
| orders.csv | order_value_inr | quasi-identifier | unusual basket values can single out an order: keep, bucket if shared |
| orders.csv | distance_km | quasi-identifier | with city and restaurant it narrows down a home location: keep, bucket if shared |
| orders.csv | prep_time_min | non-identifying | keep (not used by the models) |
| orders.csv | rider_load | non-identifying | keep |
| orders.csv | weather | non-identifying | keep |
| orders.csv | payment_mode | non-identifying | category only, no card or account details: keep |
| orders.csv | promo_used | non-identifying | keep |
| orders.csv | delivery_time_min | non-identifying | keep (ETA target) |
| orders.csv | cancelled | non-identifying | keep (cancel-risk target) |
| orders.csv | refund_issued | non-identifying | keep |
| customers.csv | customer_id | direct identifier | person-level key: drop or pseudonymise in anything shared |
| customers.csv | city | quasi-identifier | coarse location: keep |
| customers.csv | monthly_orders | quasi-identifier | behavioural aggregate: together with the other three it is a fingerprint, so aggregate or bucket before sharing |
| customers.csv | avg_order_value_inr | quasi-identifier | behavioural aggregate: bucket before sharing |
| customers.csv | promo_share | quasi-identifier | behavioural aggregate: bucket before sharing |
| customers.csv | late_night_share | quasi-identifier | reveals daily habits: bucket before sharing |
| restaurants.csv | restaurant_id | non-identifying | business key: keep |
| restaurants.csv | cuisine | non-identifying | keep |
| restaurants.csv | rating | non-identifying | keep |
| restaurants.csv | avg_prep_min | non-identifying | keep |
| restaurants.csv | price_tier | non-identifying | keep |
| interactions.csv | user_id | direct identifier | persistent panel key for a person: pseudonymise or drop in anything shared |
| interactions.csv | restaurant_id | non-identifying | business key: keep |
| interactions.csv | rating | quasi-identifier | a rating history is a fingerprint of a person: share only in aggregate |
| tickets.csv | ticket_id | direct identifier | record key linking to a customer case: never logged |
| tickets.csv | text | quasi-identifier | free text can contain names, phone numbers or order ids: scrub with the output-guard patterns before storing or sharing |
| tickets.csv | category | non-identifying | keep |
| anomaly_truth.csv | order_id | direct identifier | unique record key: used only to score detectors, never shared |
| help_center.json | doc_id | non-identifying | public policy identifier: keep |
| help_center.json | text | non-identifying | public policy text: keep |
| golden_set.json | question | non-identifying | synthetic test question: keep |
| golden_set.json | expected_doc_id | non-identifying | keep |
<!-- END privacy -->

<!-- BEGIN oversight -->
## Task 6 (iv): human oversight policy

Bands come from the Stage 2 cost sweep (`experiments/cancel_threshold_sweep.csv`, training out-of-fold predictions): the lower boundary **0.55** is the cost-optimal threshold chosen in Stage 2 (minimum expected cost 5783.3 INR per 1,000 orders on the out-of-fold sweep), so the medium band flags exactly the orders the single-threshold flag would; the upper boundary **0.88** is the lowest threshold at which at least half of the flagged orders are real cancellations (out-of-fold precision), the point where a human call stops being mostly wasted. Volumes are measured on the test set, per 1,000 orders.

| band | probability range | action | orders per 1,000 | cancellations per 1,000 | cost per 1,000 (INR) |
|---|---|---|---|---|---|
| low risk | 0.00 to 0.55 | no action | 793.8963 | 23.4114 | 2809.3645 |
| medium risk | 0.55 to 0.88 | proactive confirmation message | 186.8729 | 31.3545 | 2332.7759 |
| high risk | 0.88 to 1.00 | human support call | 19.2308 | 10.8696 | 376.2542 |

Cost uses the Stage 2 cost model (a missed cancellation costs INR 120; an unnecessary confirmation message costs INR 15). A human call is assumed to cost 3 times a message (INR 45); this is an assumption to be replaced with the support team's real figure. Expected cost of the three-band policy: **INR 5518.4 per 1,000 orders**, against INR 5267.6 for the single-threshold flag at 0.55. No band is used to refuse or delay an order: the actions only add a message or a call.
<!-- END oversight -->

<!-- ANALYSIS: written by me, kept when the script is re-run -->

**What the table shows.** On the unshifted test set every feature has a PSI of at most 0.003 and a KS p-value near 1, so the test data match the training reference and the monitor raises no false alarms. After the simulated shift (distance_km increased by 4 km, and 25% of orders relabelled to heavy_rain) the monitor flags exactly the two features I changed: distance_km (PSI 4.895, KS statistic 0.618) and weather (PSI 0.233). The other features stay below 0.01. prep_time_min is monitored but is not a model feature, so a change there would not affect predictions directly. With 10 quantile bins on 9,568 reference rows, the PSI noise floor is about 0.003, so a value above 0.2 is far outside noise.

**Retraining rule.** I would retrain when any model feature has a PSI above 0.2 on two consecutive weekly checks, or immediately if one exceeds 1.0, as distance_km did here, since the models extrapolate poorly beyond the distances they were trained on. A PSI between 0.1 and 0.2 triggers a review but not a retrain. A retrained model replaces the old one only if the release gates pass.

**Finding.** At the saved threshold of 0.55 the flag is not evenly spread across cities. Mumbai has the highest selection rate (0.242) and Delhi the lowest (0.187), so the selection ratio is 0.772, below the 0.80 guideline, and the flag is raised. The demographic parity difference is 0.055 and the equal-opportunity difference is 0.139 (TPR from 0.585 in Pune to 0.724 in Mumbai). Mumbai also has the highest false positive rate (0.214), so its customers receive the most unnecessary confirmation messages.

**Limits of the evidence.** Each city has only 25 to 41 real cancellations in the test set, so one cancellation more or fewer moves a city's TPR by 2 to 4 percentage points. The differences in TPR are therefore within what chance alone could produce. I treat the result as a warning that needs more data, not as proof of bias. The model does not use any personal attribute; city is an input feature, so differences may reflect real differences in cancellation behaviour or in the restaurants and distances in each city.

**Mitigation and trade-off.** I would keep one global threshold for now and re-run this table whenever the model is retrained, switching to per-city thresholds only if the gap persists on a larger sample. Per-city thresholds would bring the selection rates closer together, but they would give up some of the cost-optimal behaviour of the single threshold chosen in Stage 2 and would treat customers differently by city, which needs a business justification. Setting thresholds on 25 to 41 positives per city would also make them unstable.

**Definitions.** Pseudonymisation replaces direct identifiers (such as a customer id) with a code, so the data can no longer be tied to a person without the separate key; it is still personal data because the key can reverse it. Anonymisation removes or changes the data so that a person cannot be identified by anyone using any reasonably available means, so it is no longer personal data.

**Logging decision.** The prediction logs store no identifiers at all: only the timestamp, model version, endpoint, prediction, confidence and latency. I chose not to store pseudonymised ids either, because monitoring and drift checks do not need to know who placed an order, and data that is never stored cannot leak or be re-identified. The cost is that a log line cannot be traced back to a customer when debugging, which I accept.

**What I would drop or bucket first.** I would drop the direct identifiers first: customer_id, user_id, order_id and ticket_id never go into logs, shared extracts or model inputs. Next I would handle the quasi-identifiers, because they can single out a person when combined: order_ts would be reduced to the hour, distance_km and order_value_inr would be bucketed, and the four behavioural columns in customers.csv (monthly_orders, avg_order_value_inr, promo_share, late_night_share) would be bucketed or aggregated before sharing. The free text in tickets.csv would be scrubbed for names, phone numbers and emails, using the same patterns as the output guard, before it is stored or shared.

**Oversight policy.** The policy has three bands. Below 0.55 no action is taken; from 0.55 to 0.88 the customer gets a proactive confirmation message; above 0.88 a human support agent calls. The 0.55 boundary is the cost-optimal threshold from Stage 2, so the medium band flags exactly the orders the single-threshold flag would. The 0.88 boundary is the lowest threshold at which at least half of the flagged orders are real cancellations on out-of-fold predictions (precision 0.532), the point where a human call is more often useful than wasted. Per 1,000 orders about 794 fall in the low band, 187 in the medium band and 19 in the high band, and 57 percent of the high-band orders are real cancellations on the test set.

**Oversight cost and assumption.** The three-band policy costs INR 5,518 per 1,000 orders against INR 5,268 for the single threshold, an extra INR 251 per 1,000 for the human calls. This uses an assumed human-call cost of INR 45 (three times a message), which I have not measured; if the real cost is higher, the premium grows in proportion. I accept the premium because the calls go only to the 19 orders per 1,000 with the highest risk and highest precision.

**Oversight weakness.** The low band still contains about 23 cancellations per 1,000, around 43 percent of all cancellations. Leaving them alone is the cheapest choice under the Stage 2 costs, but it is where the policy misses the most. The bands only add a message or a call and are never used to refuse or delay an order, and a human makes the decision in the top band.
