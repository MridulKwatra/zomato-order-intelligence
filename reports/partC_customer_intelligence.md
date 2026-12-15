# Part C: customer segmentation, anomaly detection and recommendation

## Task 1: K-Means, WCSS and Dunn index (standardised features, 10 initialisations, seed 42)

| K | WCSS | Dunn | WCSS drop vs K-1 |
|---|---|---|---|
| 2 | 3587.0425 | 0.1740 |  |
| 3 | 900.6426 | 0.3342 | 2686.3999 |
| 4 | 811.7905 | 0.0108 | 88.8521 |
| 5 | 741.7513 | 0.0138 | 70.0392 |
| 6 | 702.1487 | 0.0282 | 39.6027 |
| 7 | 667.2131 | 0.0282 | 34.9356 |

Elbow (largest sharpening of the WCSS curve): K = **3**. Highest Dunn index: K = **3**. Chosen K = **3**.

## Task 2: segment profiles and PCA

Segment sizes and means of the original (unscaled) features:

| segment | name | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | action |
|---|---|---|---|---|---|---|---|
| 0 | Late-night big spenders | 338 | 5.0760 | 647.2679 | 0.1501 | 0.4016 | Late-night premium bundles and priority rider allocation after 10 pm |
| 1 | Occasional low-value users | 842 | 3.0630 | 280.6185 | 0.1008 | 0.0545 | Reactivation nudges and a first-repeat-order incentive |
| 2 | Frequent promo hunters | 620 | 9.0079 | 421.3138 | 0.4508 | 0.0974 | Targeted promo codes and a loyalty tier to keep frequency up without discounting every order |

PCA on the four standardised features (ratios sum to 1.000000):

| component | explained_variance_ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

Components needed for 95% of the variance: **3**.

Cluster centroids in the two-dimensional PCA space:

| segment | name | PC1 | PC2 |
|---|---|---|---|
| 0 | Late-night big spenders | 1.4340 | 2.2305 |
| 1 | Occasional low-value users | -1.5106 | 0.0398 |
| 2 | Frequent promo hunters | 1.2697 | -1.2700 |

## Tasks 3-4: abnormal-basket detection (cleaned orders, train and test together, median imputation)

11960 orders, 120 labelled anomalies in `anomaly_truth.csv`; skewness of order_value_inr on these orders: 10.46.

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| z-score |z| > 3 | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule (1.5 x IQR) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation forest (0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

Isolation forest sensitivity:

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| contamination 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| contamination 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

## Task 5: item-based collaborative filtering

Interactions: 19694 ratings; matrix 3000 x 80; sparsity **0.9179**. Hold-out: 20% of ratings (3939) chosen at random with seed 42; similarities and user means fitted on the 15755 training ratings.

Prediction rule: neighbours are the restaurants the user rated in training with positive cosine similarity to the target (on mean-centred columns); keep at most 10 with the highest similarity (ties to the smaller restaurant_id); prediction = user mean + sum(sim x centred rating) / sum(|sim|); no positive neighbour gives the user mean; no training rating gives the global training mean (2.932).

| predictor | test RMSE |
|---|---|
| global mean | 1.1759 |
| item-based | 0.9958 |

Top-5 lists after refitting on all 19694 ratings (restaurants the user already rated anywhere are excluded; sorted by rating rounded to 6 decimals, ties to the smaller restaurant_id):

| user_id | ratings_given | top 5 (restaurant: predicted rating) |
|---|---|---|
| 1 | 7 | 71: 2.469, 58: 2.344, 56: 2.289, 46: 2.282, 6: 2.279 |
| 2 | 6 | 42: 4.782, 68: 4.724, 10: 4.699, 8: 4.680, 59: 4.645 |
| 3 | 3 | 1: 4.000, 11: 4.000, 12: 4.000, 13: 4.000, 14: 4.000 |

<!-- ANALYSIS: written by me, kept when the script is re-run -->

Segments: The elbow and the Dunn index both choose K = 3 (Dunn 0.334, against 0.011 to 0.028 for K = 4 to 7). The three segments are:

842 occasional low-value customers (3.1 orders a month, INR 281 average order, 5% late-night orders)
620 frequent promo hunters (9.0 orders a month, 45% of orders with a promo)
338 late-night big spenders (INR 647 average order, 40% of orders late at night)

The actions I would take are reactivation nudges and a first-repeat-order incentive for the first group, targeted promo codes and a loyalty tier for the second, and late-night premium bundles with priority riders for the third.

PCA: The first two components explain 93.9% of the variance (53.4% and 40.5%), and three components reach 97.2%, so 95% needs 3 components. The four features are close to two-dimensional, and the 2D plot of the centroids is a fair picture of the segments.

Anomalies: The z-score rule (|z| > 3) flagged exactly the 120 injected baskets (precision and recall 1.0). The IQR rule found all 120 too but flagged 156 orders (precision 0.769), because order value is heavily right-skewed (skewness 10.46), so many normal large orders fall outside the quartile fences. The isolation forest at contamination 0.01 caught 117 of 120 (precision and recall 0.975). Contamination 0.005 flags only 60 orders (recall 0.5), and 0.02 flags 240 (precision 0.5), so 0.01 matches the true anomaly rate.

Recommender: The rating matrix is 91.8% empty. Item-based collaborative filtering reaches a test RMSE of 0.996, against 1.176 for always predicting the global mean, an improvement of about 15%.

Deployment paragraph (about 105 words): I would deploy the isolation forest at contamination 0.01 together with a simple z-score rule on order value, and send flagged orders to a human review queue instead of blocking them. On this data the z-score rule alone found all 120 injected baskets, but those are extreme values, and the mean and standard deviation are pulled by the heavy skew. The isolation forest also looks at distance, items, prep time and rider load, so it can catch unusual combinations, and it found 117 of 120 with precision 0.975. Contamination 0.005 would miss half the cases and 0.02 would double the review workload, so 0.01 is the best balance.Segments: Both the elbow and the Dunn index point to K = 3 (Dunn 0.334, against about 0.01–0.03 for K = 4 to 7). The three segments are 842 occasional low-value customers (3 orders a month, INR 281 average), 620 frequent promo hunters (9 orders a month, 45% of orders with a promo) and 338 late-night big spenders (INR 647 average, 40% of orders late at night). Suggested actions: reactivation nudges for the first group, targeted promo codes and a loyalty tier for the second, and late-night premium bundles for the third.

PCA: The first two components explain 94.9% of the variance and three components reach 95%, so the four features are close to two-dimensional.

Anomalies: The z-score rule matched all 120 true anomalies (precision and recall 1.0). The IQR rule found all of them too but also flagged 36 extra orders (precision 0.769), because order value is strongly skewed (skewness 10.46). Isolation forest at 0.01 caught 117 of 120. Contamination 0.005 finds only half of them (recall 0.5) and 0.02 doubles the flags (precision 0.5).

Recommender: The matrix is 91.8% empty. Item-based filtering improves RMSE from 1.176 (global mean) to 0.996.
