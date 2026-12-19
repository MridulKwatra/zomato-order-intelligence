# Part B, Stage 2: cancellation-risk classifier

## Task 9: framing and imbalance diagnostics

Positive class: `cancelled = 1` (the order is cancelled). Business costs: a missed cancellation (false negative) costs INR 120; an unnecessary confirmation call (false positive) costs INR 15.

| set | orders | not cancelled (0) | cancelled (1) | positive rate |
|---|---|---|---|---|
| train | 9568 | 8942 | 626 | 0.0654 |
| test | 2392 | 2235 | 157 | 0.0656 |

Accuracy of a "never cancelled" dummy classifier on the test set: **0.9344**. Precision-recall AUC of a no-skill classifier (equal to the positive rate): **0.0656** (test), 0.0654 (train).

## Task 10: leakage audit with evidence

A plain logistic regression trained with `refund_issued` and `delivery_time_min` added to the usual features reaches a test ROC-AUC of **0.9976** (reporting figure only). That is far too good to be true: those columns are not available when the cancellation risk is needed. They are removed, and the leak-free feature set (the Stage 1 set, built by `build_features`) is used for everything below.

Additions to the leakage register (the Stage 1 exclusions still apply):

| column | decision | reason |
|---|---|---|
| refund_issued | excluded | recorded after the order outcome; it equals 1 for every cancelled order |
| delivery_time_min | excluded | known only after delivery; it is an outcome, not an order-time input |
| prep_time_min | excluded | same decision as Stage 1: realised kitchen time is not known at order time; the restaurant's typical prep time (avg_prep_min) is used |
| rider_load | kept | same decision as Stage 1: visible in the dispatch system when the order is placed |

## Task 11: logistic regression at the default 0.5 threshold (test set)

| model | threshold | TN | FP | FN | TP | precision | recall | f1 |
|---|---|---|---|---|---|---|---|---|
| LogReg default | 0.5000 | 2227 | 8 | 143 | 14 | 0.6364 | 0.0892 | 0.1564 |
| LogReg class weights | 0.5000 | 1652 | 583 | 44 | 113 | 0.1624 | 0.7197 | 0.2649 |

Precision, recall and F1 were also computed by hand from the confusion-matrix cells and match the library values (asserted). Class predictions versus predicted probabilities for the five test orders with the highest predicted risk of the default model:

| order_id | actual | predicted class (0.5) | predicted probability |
|---|---|---|---|
| 108498 | 1 | 1 | 0.8391 |
| 106784 | 1 | 1 | 0.7570 |
| 107570 | 1 | 1 | 0.7465 |
| 108013 | 1 | 1 | 0.7182 |
| 105510 | 1 | 1 | 0.6655 |

## Task 12: five approaches compared by stratified 5-fold cross-validation (training set)

Folds: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, identical for every approach. Oversampling structure: `imblearn.pipeline.Pipeline` with steps ['features', 'prep', 'smote', 'model']; SMOTE sits after the preprocessing and resamples only the training part of each fold, never the validation fold or the test set. XGBoost `scale_pos_weight` = 14.28 (negatives / positives).

| approach | precision | recall | f1 | pr_auc | pr_auc_fold_std | roc_auc |
|---|---|---|---|---|---|---|
| a) LogReg default | 0.5350 | 0.0559 | 0.1009 | 0.2620 | 0.0350 | 0.7777 |
| b) LogReg class weights | 0.1503 | 0.6790 | 0.2460 | 0.2516 | 0.0308 | 0.7753 |
| c) LogReg + SMOTE | 0.1509 | 0.6774 | 0.2467 | 0.2517 | 0.0327 | 0.7731 |
| d) RandomForest class weights | 0.3679 | 0.1854 | 0.2464 | 0.2458 | 0.0381 | 0.7685 |
| e) XGBoost scale_pos_weight | 0.1732 | 0.6103 | 0.2697 | 0.2640 | 0.0334 | 0.7718 |

Best by mean cross-validated PR-AUC: **e) XGBoost scale_pos_weight**. Gap to the runner-up: 0.0019; fold standard deviation of the best: 0.0334; near-tie (gap below one fold standard deviation): **True**.

## Task 13: interpretable tree and pruning

| tree | depth | train PR-AUC | test PR-AUC | train-test gap |
|---|---|---|---|---|
| unpruned (no depth limit) | 24 | 1.0000 | 0.0845 | 0.9155 |
| pruned (max_depth 4, min_samples_leaf 50) | 4 | 0.2033 | 0.2071 | -0.0038 |

Root Gini impurity by hand (1 minus the sum of squared class proportions) = 0.122292; it equals the library's root impurity to within 1e-9 (asserted).

Rules of the pruned tree (depth at most 4):

```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__distance_km <= 2.19
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_km >  2.19
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour_cos >  -1.08
|   |   |   |   |--- class: 0
```

## Task 14: threshold chosen by business cost

Sweep of thresholds 0.05 to 0.95 (step 0.01) on the **training out-of-fold** probabilities of e) XGBoost scale_pos_weight; expected cost = (120 x FN + 15 x FP) / orders x 1000. Every fifth threshold is shown (the full sweep is `experiments/cancel_threshold_sweep.csv`):

| threshold | FP | FN | cost_per_1000 |
|---|---|---|---|
| 0.0500 | 8352 | 6 | 13168.8963 |
| 0.1000 | 7259 | 29 | 11743.8336 |
| 0.1500 | 6172 | 49 | 10290.5518 |
| 0.2000 | 5212 | 75 | 9111.6221 |
| 0.2500 | 4381 | 100 | 8122.3871 |
| 0.3000 | 3695 | 127 | 7385.5560 |
| 0.3500 | 3111 | 158 | 6858.8002 |
| 0.4000 | 2617 | 187 | 6448.0560 |
| 0.4500 | 2199 | 216 | 6156.4590 |
| 0.5000 | 1821 | 244 | 5915.0293 |
| 0.5500 | 1473 | 277 | 5783.3403 |
| 0.6000 | 1152 | 323 | 5857.0234 |
| 0.6500 | 891 | 357 | 5874.2684 |
| 0.7000 | 642 | 390 | 5897.7843 |
| 0.7500 | 419 | 428 | 6024.7701 |
| 0.8000 | 252 | 484 | 6465.3010 |
| 0.8500 | 107 | 539 | 6927.7801 |
| 0.9000 | 32 | 586 | 7399.6656 |
| 0.9500 | 2 | 622 | 7804.1388 |

Chosen threshold (lowest out-of-fold cost, ties to the lower threshold): **0.55** (out-of-fold cost INR 5783.3 per 1000 orders). Saved in `models/cancel_threshold.json`.

Test set at the chosen threshold and at 0.5 (INR per 1000 orders in `cost_per_1000`):

| model | threshold | TN | FP | FN | TP | precision | recall | pr_auc | cost_per_1000 |
|---|---|---|---|---|---|---|---|---|---|
| e) XGBoost scale_pos_weight @ chosen threshold | 0.5500 | 1843 | 392 | 56 | 101 | 0.2049 | 0.6433 | 0.3222 | 5267.5585 |
| e) XGBoost scale_pos_weight @ 0.5 | 0.5000 | 1767 | 468 | 54 | 103 | 0.1804 | 0.6561 | 0.3222 | 5643.8127 |

Reference policies on the test set:

| policy | test cost per 1000 orders (INR) |
|---|---|
| flag nothing | 7876.2542 |
| flag everything | 14015.4682 |

## Task 15: explanation with SHAP (XGBoost, tree explainer, test set)

Global importance, five features with the highest mean absolute SHAP value:

| feature | mean_abs_shap |
|---|---|
| num__rider_load | 0.5050 |
| num__order_value_inr | 0.4666 |
| num__distance_km | 0.4642 |
| cat__payment_mode_cod | 0.4336 |
| num__promo_used | 0.2476 |

Three test orders. For each, base value + sum of the SHAP values equals the raw log-odds margin `predict(X, output_margin=True)` to within 1e-4 (asserted):

| order | order_id | base_value | raw_margin | probability | top 3 contributions |
|---|---|---|---|---|---|
| highest predicted risk | 107570 | 0.1191 | 3.5142 | 0.9711 | num__distance_km (+0.923); num__dist_x_heavy (+0.723); cat__payment_mode_cod (+0.598) |
| near the median | 106285 | 0.1191 | -1.0379 | 0.2616 | num__rider_load (-1.244); cat__payment_mode_cod (+0.881); num__promo_used (-0.428) |
| lowest predicted risk | 100533 | 0.1191 | -4.7878 | 0.0083 | num__order_value_inr (-1.596); num__rider_load (-1.000); num__rating (-0.844) |

- Order 107570 (highest predicted risk): the model gives it a 97.1% cancellation score (XGBoost, with positives up-weighted, so read it as a ranking score); it is pushed up mainly by distance_km, dist_x_heavy, payment_mode_cod and pulled down by nothing in the top three.
- Order 106285 (near the median): the model gives it a 26.2% cancellation score (XGBoost, with positives up-weighted, so read it as a ranking score); it is pushed up mainly by payment_mode_cod and pulled down by rider_load, promo_used.
- Order 100533 (lowest predicted risk): the model gives it a 0.8% cancellation score (XGBoost, with positives up-weighted, so read it as a ranking score); it is pushed up mainly by nothing in the top three and pulled down by order_value_inr, rider_load, rating.

## Task 16: saved artefact

`models/cancel_pipeline.joblib` (e) XGBoost scale_pos_weight): 0.07 MB, SHA-256 `c9fd06f475c2001754983341f5052ca67231a0d747660c4fde7696a819063470`; first pipeline step `features` (`build_features` through `FunctionTransformer`). Reloaded and checked on five test rows. Threshold file: `models/cancel_threshold.json`.

<!-- ANALYSIS: written by me, kept when the script is re-run -->

**Why accuracy is the wrong measure (Task 9).** Only 6.5 percent of orders are cancelled, so a classifier that never predicts a cancellation is 93.4 percent accurate on the test set while catching nothing. The no-skill PR-AUC equals the positive rate (0.0656), which is the number every model has to beat.

**Leakage (Task 10).** Adding refund_issued and delivery_time_min to a plain logistic regression raised the test ROC-AUC to 0.9976. That is too good to be real: refund_issued equals 1 for every cancelled order and both columns are only known after the outcome, so I excluded them. prep_time_min stays excluded for the same reason as in Stage 1, and rider_load stays because dispatch can see it when the order is placed.

**Threshold and imbalance (Tasks 11 and 12).** At 0.5 the plain logistic regression has precision 0.636 but finds only 14 of 157 cancellations (recall 0.089). Class weights lift recall to 0.720 and find 113, at the price of 583 false alarms (precision 0.162). In cross-validation the five approaches are within 0.0182 PR-AUC of each other (0.2458 to 0.2640), and XGBoost is ahead of the runner-up by only 0.0019, far less than one fold standard deviation (0.0334). I chose XGBoost because it has the highest mean PR-AUC and the best F1, but the data do not separate it from logistic regression. SMOTE gave no gain over class weights (0.2517 against 0.2516), so I would use the simpler class-weight approach unless a larger sample showed otherwise.

**Tree and overfitting (Task 13).** The unpruned tree reaches depth 24 and a training PR-AUC of 1.000 but only 0.0845 on the test set, so it memorised the training data. Pruning to depth 4 with at least 50 orders per leaf gives 0.203 on training and 0.207 on the test set (no gap). It splits on distance, cash on delivery, rider load and order value, the same factors the SHAP ranking highlights. Every leaf of the pruned tree predicts "not cancelled" at the default 0.5, so it is useful for reading the rules, not for flagging orders.

**Business-cost threshold (Task 14).** A missed cancellation costs INR 120 and an unnecessary confirmation INR 15, so the cheapest threshold is 0.55 (out-of-fold cost INR 5,783 per 1,000 orders), not 0.5. On the test set it costs INR 5,268 per 1,000 against 5,644 at 0.5, 7,876 if nothing is flagged and 14,015 if everything is flagged, a saving of about 33 percent against flagging nothing. The cost curve is flat between 0.50 and 0.70 (5,783 to 5,898), so the exact choice matters less than moving away from 0.5 and from the extremes. At 0.55 precision is 0.205 and recall 0.643: about one flag in five is a real cancellation, which is acceptable only because a miss costs eight times more.

**Explanation (Task 15).** The largest average SHAP effects come from rider_load (0.505), order_value_inr (0.466), distance_km (0.464), payment_mode_cod (0.434) and promo_used (0.248). The highest-risk order is pushed up by distance, a long distance in heavy rain and cash payment; the lowest-risk order is pulled down by a large basket value and a low rider load. SHAP explains what the model uses, not what causes cancellations, and the data are synthetic.

**Limits.** The test set holds only 157 cancellations, so precision and recall carry visible noise, and the PR-AUC of 0.322 is about five times the no-skill level, a useful ranking but not a precise predictor.
