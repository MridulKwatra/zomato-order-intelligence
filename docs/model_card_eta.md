# Model card: delivery-time (ETA) model

**Model.** `Lasso` (alpha=0.016681005372000592, max_iter=50000) inside a scikit-learn pipeline whose first step is `build_features`; saved as `models/eta_pipeline.joblib`.

## Intended use
Estimate the delivery time in minutes at the moment an order is placed, to show an expected arrival time to the customer and to help plan rider allocation. It must not be used to rate, rank or pay riders or restaurants, and it is not a promise to the customer: it is a point estimate without an interval.

## Training data
`data/train.csv` (9568 cleaned synthetic orders from `data/generate_data.py`, seed 2026), target `delivery_time_min`. Features known at order time: distance, rider load, items, order value, promo use, weather, payment mode, city, time of day, and restaurant attributes (average preparation time, rating, price tier, cuisine, order frequency). `prep_time_min` is excluded because it is not known when the order is placed. Missing distance, rider load and weather are imputed (median and most frequent value) inside the pipeline.

## Metrics (test set, 2392 orders)
Baseline (predict the training mean): RMSE 14.750 min. Model: RMSE 5.572 min, MAE 4.153 min, R-squared 0.8573; RMSE reduction 62.2% (the release gate requires at least 30 percent).

By segment:

| segment | orders | RMSE (min) | MAE (min) |
|---|---|---|---|
| Bengaluru | 518 | 5.3225 | 4.1229 |
| Delhi | 450 | 5.4243 | 4.0180 |
| Hyderabad | 426 | 5.4222 | 3.8782 |
| Mumbai | 525 | 5.4144 | 4.0930 |
| Pune | 473 | 6.2408 | 4.6278 |
| long (> 6 km) | 485 | 5.9324 | 4.7029 |
| medium (3 to 6 km) | 866 | 4.9450 | 3.9158 |
| short (<= 3 km) | 950 | 4.3515 | 3.4883 |
| unknown distance | 91 | 14.0714 | 10.4149 |
| clear | 1670 | 5.6056 | 4.1087 |
| heavy_rain | 184 | 5.0732 | 4.0597 |
| missing | 46 | 6.4688 | 5.0527 |
| rain | 492 | 5.5426 | 4.2537 |
| off-peak | 1448 | 5.4706 | 4.1015 |
| peak (19:00 to 21:59) | 944 | 5.7228 | 4.2317 |

## Limitations
- The data are synthetic and cover one period; real traffic, events and seasons are not represented, so performance on real data is unknown.
- Error grows with distance (see the distance bands above), so long deliveries are the least reliable.
- One point estimate, no uncertainty interval; the output gate only checks that predictions are positive.
- If a restaurant is unknown the restaurant features are imputed, which makes the estimate less specific.

## Ethical considerations
An ETA shown to customers shapes expectations and complaints; under-estimates cause disappointment, over-estimates may lose orders. The estimate must not become a performance target for riders, who are exposed to weather and traffic they do not control. Error should be checked by city and distance band after every retraining so that no area is systematically given worse estimates.
