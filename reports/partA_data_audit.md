# Part A: data audit

## Cleaning log

| step | rows | missing_cells |
|---|---|---|
| raw | 12400 | 1245 |
| 1. remove duplicates | 12000 | 1200 |
| 2. standardise strings | 12000 | 1440 |
| 3. correct types | 12000 | 1440 |
| 4. remove impossible values | 11960 | 1437 |
| 5. split + outlier flag (train only) | 9568 | 1148 |
| 6. imputation (train medians/mode) | 9568 | 0 |

## Outlier flags and imputation (training-set statistics only)

Cleaned row count: 11960. The split (9568 train, 2392 test, stratified on cancelled, seed 42) was made before any statistic was computed.

IQR fences for order_value_inr, learned on the training set only: lower -589.0, upper 2059.0.

| set | rows flagged is_value_outlier |
|---|---|
| train | 124 |
| test | 30 |

Flagged rows are kept, not removed or capped. Imputation values from the training set: medians {'distance_km': 3.56, 'prep_time_min': 18.2, 'rider_load': 2.0}, weather mode "clear". After imputation both sets have zero missing values. The test files were never used to compute a fence, median, mode, skewness or test statistic.

## Task 5: merge and group tables

Merge check: no row is left_only in either indicator.

| city | weather | mean_delivery | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

## Task 6: NumPy check

Maximum absolute difference to the pandas tables: percentage 0.00e+00, 5x3 matrix 1.42e-14 (both below 1e-6).

| city | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.6830 | 57.9880 | 65.6160 |
| Delhi | 51.3880 | 57.2130 | 64.7140 |
| Hyderabad | 51.4180 | 56.6500 | 65.8390 |
| Mumbai | 51.4950 | 58.1500 | 64.6110 |
| Pune | 51.6210 | 57.2150 | 67.6940 |

## Task 7: exploratory analysis (training set)

| variable | skew_raw | skew_log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

Top three features correlated with delivery_time_min:

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

Data-quality table:

| dimension | defect | rows_affected | fixed_by |
|---|---|---|---|
| accuracy | items = 0 or distance_km < 0 | 40 | step 4 |
| completeness | empty distance/prep/load cells plus text NA in weather | 1440 | step 2 (NA to missing); imputed later |
| consistency | day-first dates, city spelling or case, value stored as text | 4408 | steps 2 and 3 |
| timeliness | timestamp outside 2026-01-01 to 2026-04-30 | 0 | none needed |

## Task 8: hypothesis tests (imputed training set)

Shapiro-Wilk on 500-row samples: clear W=0.9658 (p=2.175e-09), rain W=0.9823 (p=9.232e-06). Both normal: False. The group comparisons use all clear and rain rows; the samples are for normality only.

| test | H0 | H1 | statistic | p_value | alpha | decision |
|---|---|---|---|---|---|---|
| Mann-Whitney U (clear vs rain) | mean delivery time is equal for clear and rain | mean delivery time differs | 5216525.000 | 3.270e-65 | 0.0500 | Reject H0: there is evidence that rain changes delivery time. |
| Kruskal-Wallis (five cities) | delivery time is the same in all five cities | at least one city differs | 2.994 | 5.589e-01 | 0.0500 | Fail to reject H0: no evidence that cities differ in delivery time. |
| Chi-square independence (payment_mode x cancelled) | payment_mode and cancelled are independent | they are associated | 182.225 (dof 3) | 2.917e-39 | 0.0500 | Reject H0: there is evidence that cancellation depends on payment mode. |

Observed frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.3000 | 126.7000 |
| cod | 1701.9000 | 119.1000 |
| upi | 4577.5000 | 320.5000 |
| wallet | 852.3000 | 59.7000 |

95% CI of mean delivery time: 53.917 +/- 0.292 = [53.625, 54.208] (n=9568, s=14.557).

