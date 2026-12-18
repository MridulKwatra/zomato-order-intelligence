# Model card: cancellation-risk model

**Model.** e) XGBoost scale_pos_weight in a scikit-learn pipeline whose first step is `build_features`; saved as `models/cancel_pipeline.joblib`, with the decision threshold 0.55 in `models/cancel_threshold.json`. Its probabilities come from a class-weighted model and should be read as a ranking score, not a calibrated probability.

## Intended use
Rank new orders by cancellation risk so that support can send a proactive confirmation message or, for the highest-risk orders, place a human call (bands in the Part E report). It must not be used to refuse, delay or penalise an order or a customer, or to treat cities or payment modes differently.

## Training data
`data/train.csv` (9568 synthetic orders, seed 2026), target `cancelled` (positive rate 6.54%). Same order-time features as the ETA model; `prep_time_min` is excluded because it is not known at order time and `refund_issued` is excluded because it is only known after the outcome.

## Metrics (test set, 2392 orders, 157 cancellations)
PR-AUC 0.3222 (positive rate 0.0656; the release gate requires at least twice that). At threshold 0.55: precision 0.205, recall 0.643; expected cost INR 5267.6 per 1,000 orders (a missed cancellation INR 120, an unnecessary confirmation INR 15), against INR 5643.8 at the default threshold 0.5.

By city (selection rate = share flagged):

| city | orders | positives | selection rate | TPR | FPR | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.2143 | 0.6667 | 0.1835 | 0.1982 |
| Delhi | 450 | 25 | 0.1867 | 0.6000 | 0.1624 | 0.1786 |
| Hyderabad | 426 | 29 | 0.1878 | 0.6552 | 0.1537 | 0.2375 |
| Mumbai | 525 | 29 | 0.2419 | 0.7241 | 0.2137 | 0.1654 |
| Pune | 473 | 41 | 0.1924 | 0.5854 | 0.1551 | 0.2637 |

Fairness measures by city: demographic parity difference 0.0552, equal-opportunity difference 0.1388, selection ratio 0.772.

By payment mode:

| payment mode | orders | positives | selection rate | TPR | FPR | precision |
|---|---|---|---|---|---|---|
| card | 466 | 23 | 0.1674 | 0.6522 | 0.1422 | 0.1923 |
| cod | 482 | 63 | 0.4813 | 0.8413 | 0.4272 | 0.2284 |
| upi | 1227 | 62 | 0.1361 | 0.4839 | 0.1176 | 0.1796 |
| wallet | 217 | 9 | 0.0737 | 0.3333 | 0.0625 | 0.1875 |

## Limitations
- Precision is low (about one flag in five is a real cancellation), so most confirmation messages are sent to customers who would not have cancelled; this is accepted because a missed cancellation costs eight times more.
- Each segment contains few cancellations, so the segment figures are noisy and small differences between cities should not be read as bias or as fairness.
- The data are synthetic; behaviour on real orders is unknown. The threshold was chosen on training out-of-fold predictions and must be re-derived after retraining.

## Ethical considerations
The flag changes how much attention a customer gets, so it must trigger only helpful actions (a message or a call). Monitor the selection rate and true-positive rate by city on every release, keep a human in the loop for the call band, and do not store customer identifiers in prediction logs.
