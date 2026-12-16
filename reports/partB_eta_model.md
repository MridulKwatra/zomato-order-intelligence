# Part B, Stage 1: delivery-time (ETA) regression

## Task 1: problem framing

Target: `delivery\\\\\\\_time\\\\\\\_min` (minutes). Problem type: supervised regression. Success metric: RMSE in minutes (also MAE and R-squared). Baseline: predict the training-set mean (53.917 min) for every order. Baseline test RMSE (reporting figure only): **14.750** min. Success criterion: the final model must reduce test RMSE by at least 30 percent, i.e. reach a test RMSE of at most **10.325** min.

## Task 2: leakage register and feature design

Features come from `src/features.py` (`build\\\\\\\_features` is the first step of every pipeline via `FunctionTransformer(build\\\\\\\_features, kw\\\\\\\_args={"freq\\\\\\\_counts": freq\\\\\\\_counts})`). The restaurant frequency counts use no target and are computed once on the whole training set; they then travel inside the pickled pipeline.

|column|decision|reason|
|-|-|-|
|order\_id|excluded|identifier; carries no information about delivery time|
|customer\_id|excluded|identifier; customer attributes are not part of the ETA feature set|
|restaurant\_id|replaced|used only to join restaurant attributes and for frequency encoding|
|order\_ts|transformed|replaced by hour, peak flag and sine/cosine of the hour|
|delivery\_time\_min|excluded (target)|this is the quantity being predicted|
|cancelled|excluded|order outcome, not known when the estimate is shown|
|refund\_issued|excluded|recorded after the order outcome|
|is\_value\_outlier|excluded|Part A flag derived from order\_value\_inr; adds nothing beyond it|
|prep\_time\_min|excluded|the realised kitchen time is only measured after the kitchen has finished, so it is not known when the estimate is shown; the restaurant's typical prep time (avg\_prep\_min) is used instead|
|rider\_load|kept|orders already assigned to the rider are visible in the dispatch system when the customer checks out, so it is known at the moment the estimate is shown|

Numeric features: distance\_km, rider\_load, items, order\_value\_inr, promo\_used, avg\_prep\_min, rating, price\_tier, hour\_sin, hour\_cos, is\_peak, rest\_freq, dist\_x\_rain, dist\_x\_heavy.

Categorical features: weather, payment\_mode, city, cuisine, dist\_band.

## Task 3: linear regression and k-nearest neighbours

Linear design matrix check: rank 32 for 32 columns (intercept included), so it has full column rank.

Three largest linear coefficients (features are standardised, the last column converts them to minutes):

|feature|standardised\_coef|meaning|
|-|-|-|
|cat\_\_weather\_heavy\_rain|13.9858|+13.99 min vs baseline 'clear' for weather = heavy\_rain|
|num\_\_distance\_km|11.0083|+4.060 min per +1 unit of distance\_km|
|cat\_\_weather\_rain|5.7950|+5.80 min vs baseline 'clear' for weather = rain|

Mean 5-fold CV RMSE for each k:

|k|mean\_cv\_rmse|
|-|-|
|3|7.8940|
|5|7.4474|
|7|7.2872|
|9|7.1909|
|11|7.1640|
|13|7.1581|
|15|7.1513|
|17|7.1515|
|19|7.1661|
|21|7.1945|
|23|7.2067|
|25|7.2282|
|27|7.2477|
|29|7.2716|
|31|7.2978|

Chosen k = 15.

## Task 4: regularisation (grid search over log-spaced penalties)

|model|best\_params|cv\_rmse|n\_grid\_points|
|-|-|-|-|
|Ridge|{"alpha": 0.46415888336127775}|5.4108|10|
|Lasso|{"alpha": 0.016681005372000592}|5.4082|10|
|ElasticNet|{"alpha": 0.004641588833612782, "l1\_ratio": 0.95}|5.4088|40|

Ridge grid:

|alpha|mean\_cv\_rmse|
|-|-|
|0.0010|5.4108|
|0.0046|5.4108|
|0.0215|5.4108|
|0.1000|5.4108|
|0.4642|5.4108|
|2.1544|5.4108|
|10.0000|5.4120|
|46.4159|5.4327|
|215.4435|5.5728|
|1000.0000|5.9309|

Lasso grid:

|alpha|mean\_cv\_rmse|
|-|-|
|0.0001|5.4108|
|0.0004|5.4106|
|0.0013|5.4101|
|0.0046|5.4086|
|0.0167|5.4082|
|0.0599|5.4320|
|0.2154|5.6468|
|0.7743|6.1726|
|2.7826|8.3422|
|10.0000|13.5031|

Lasso sets **11** coefficients exactly to zero at its chosen penalty: num\_\_items, num\_\_rating, num\_\_hour\_sin, num\_\_rest\_freq, cat\_\_payment\_mode\_cod, cat\_\_payment\_mode\_wallet, cat\_\_city\_Delhi, cat\_\_city\_Mumbai, cat\_\_city\_Pune, cat\_\_cuisine\_North Indian, cat\_\_cuisine\_Pizza.

## Task 5: tree ensembles

Random forest (200 trees, min\_samples\_leaf 10) fitted on the 80% part of the training set:

|measure|value|
|-|-|
|out-of-bag R2 (fit on the 80% part)|0.8364|
|R2 on the 20% ETA validation split|0.8340|
|R2 on the test set (reporting figure only)|0.8299|

Top five features, impurity-based importance:

|feature|impurity\_importance|
|-|-|
|num\_\_distance\_km|0.6927|
|num\_\_avg\_prep\_min|0.1292|
|num\_\_dist\_x\_rain|0.0567|
|num\_\_rider\_load|0.0277|
|num\_\_is\_peak|0.0244|

Top five features, permutation importance on the ETA validation split:

|feature|permutation\_importance|
|-|-|
|num\_\_distance\_km|1.0266|
|num\_\_avg\_prep\_min|0.2022|
|num\_\_dist\_x\_rain|0.0668|
|num\_\_is\_peak|0.0425|
|num\_\_rider\_load|0.0409|

XGBoost with early stopping on the same validation split (patience 30): best iteration **157**, validation RMSE 5.5024.

## Task 6: validation protocol, tuning and experiment tracking

Protocol: 5-fold CV (shuffled, seed 42) on the training set for every run; one 80/20 ETA validation split (seed 42) for every val\_rmse; the test set is used once, for the single chosen model. Exhaustive grid search: Ridge, Lasso, ElasticNet, kNN. Randomised search (20 configurations): XGBoost. `data\\\\\\\_version` (SHA-256 of data/train.csv): `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`. The log has 28 rows.

Twelve best runs by CV RMSE:

|run\_id|model|cv\_rmse\_mean|cv\_rmse\_std|val\_rmse|
|-|-|-|-|-|
|lasso\_01|Lasso|5.4082|0.1714|5.4052|
|elasticnet\_01|ElasticNet|5.4088|0.1702|5.4125|
|ridge\_01|Ridge|5.4108|0.1695|5.4172|
|lin\_01|LinearRegression|5.4108|0.1693|5.4175|
|xgb\_es\_01|XGBRegressor|5.5406|0.1744|5.5024|
|xgb\_rs\_20|XGBRegressor|5.5962|0.1820|5.5468|
|xgb\_rs\_06|XGBRegressor|5.5979|0.1938|5.5610|
|xgb\_rs\_10|XGBRegressor|5.6031|0.1735|5.5727|
|xgb\_rs\_13|XGBRegressor|5.6219|0.1932|5.5729|
|xgb\_rs\_07|XGBRegressor|5.6383|0.1848|5.5913|
|xgb\_rs\_04|XGBRegressor|5.6496|0.1924|5.6355|
|xgb\_rs\_17|XGBRegressor|5.6982|0.1816|5.7196|

Chosen model: `lasso\\\\\\\_01` (Lasso), params {"alpha": 0.016681005372000592}.

FINAL test RMSE **5.572**, MAE 4.153, R2 0.8573. Baseline RMSE 14.750; reduction **62.2%**; target of 30% MET.

## Task 7: residual and segment analysis (test set)

Residual (actual minus predicted): mean 0.010 min, standard deviation 5.572 min. Orders with missing distance\_km in the test set: 91.

By city:

|city|orders|rmse|residual\_std|
|-|-|-|-|
|Bengaluru|518|5.3225|5.3276|
|Delhi|450|5.4243|5.4273|
|Hyderabad|426|5.4222|5.4285|
|Mumbai|525|5.4144|5.4161|
|Pune|473|6.2408|6.2400|

By distance band (cut points 3 km and 6 km; the 'distance missing' row is outside the bands):

|distance\_band|orders|rmse|residual\_std|
|-|-|-|-|
|distance missing|91|14.0714|14.1449|
|long (> 6 km)|485|5.9324|5.9384|
|medium (3-6 km)|866|4.9450|4.9469|
|short (<= 3 km)|950|4.3515|4.3527|

Residual spread widens with distance across short, medium and long: **True**.

## Task 8: saved artefact

`models/eta\\\\\\\_pipeline.joblib`: 0.00 MB, SHA-256 `572a377a12e78a5b9ba7a875ef9d89a410f4338f99dd9f56fca0ca09f7512c36`. Reloaded and used to predict the first five test rows: \[49.86, 58.85, 57.46, 37.57, 58.16]. Warning: a joblib/pickle file can run arbitrary code when loaded, so a model file must never be loaded from an untrusted source.



<!-- ANALYSIS: written by me, kept when the script is re-run -->



\## My analysis


**Why impurity and permutation importance can disagree.** Impurity importance measures how much each feature reduced error inside the trees while they were being built on the training data. It can favour features with many possible split points, and it shares credit between correlated features (here distance\_km and dist\_x\_rain). Permutation importance shuffles one feature on held-out data and measures how much the error rises, so it reflects what the model needs at prediction time, but correlated features can still hide each other because the model leans on the unshuffled copy. By impurity, distance\_km dominates (about 0.69 of the total), followed by avg\_prep\_min (0.13), dist\_x\_rain (0.06), rider\_load (0.03) and is\_peak (0.02). \[Compare with your permutation top five from the Task 5 table: which features appear in both lists, and which differ?]

**Out-of-bag R-squared versus validation R-squared.** The random forest's out-of-bag R-squared was 0.836, its R-squared on the 20% validation split was 0.834 and on the test set 0.830. All three are within about 0.006 of each other. The out-of-bag score is honest because every tree is scored on rows it did not see, so a close match with the validation split means the forest is not overfitting, and the validation split is a fair stand-in for new orders. \[Add one sentence comparing the forest with the Lasso: the Lasso reached a lower RMSE than every XGBoost run in the Task 6 table, so check that and say whether the tree models added anything.]

**What the error pattern means for presenting the estimate.** On the test set the residual standard deviation grows with distance: 4.35 minutes for short orders (up to 3 km), 4.95 for medium (3 to 6 km) and 5.94 for long orders (over 6 km). Longer trips have more things that can go wrong, so the app should not show one exact time. It should show a range whose width grows with distance, for example a narrow window for short orders and a wider one for long orders. Orders with a missing distance had an RMSE of about 14.07 minutes, which is almost as bad as the baseline of 14.75. When distance is missing, the pipeline fills in the training median (3.56 km), and distance is the strongest driver of delivery time, so the model is effectively guessing. For those orders the app should show a wide range or ask for the address again, and the missing distance should be fixed upstream. By city, Pune had the highest RMSE (about 6.2 against 5.3 to 5.4 elsewhere). The data were generated with no city effect, so this is most likely chance with only 473 test orders, and not a real difference.

**Limitations.** The model is least reliable for orders with a missing distance and for long-distance orders, and the data are synthetic and cover only January to April, so real traffic, riders and restaurant behaviour are not represented. The final test RMSE of about 5.6 minutes is mostly random noise that the available features cannot explain, so the estimate should be described as a typical figure and not a guarantee.



\### Why Lasso can zero coefficients and Ridge cannot

Lasso adds a penalty on the sum of the absolute coefficient values, and Ridge adds a penalty

on the sum of their squares. The absolute-value penalty has a sharp corner at zero, so when a

feature adds almost nothing, the cheapest solution is to set its coefficient to exactly zero.

The squared penalty is smooth and its slope shrinks as a coefficient gets small, so Ridge

makes coefficients smaller but never exactly zero. At its chosen penalty, Lasso set \[11]

coefficients to zero, for example \[items, rating, rest\_freq and several city, cuisine and

payment dummies]. This agrees with how the data behave: delivery time here is driven by

distance, weather, rider load, peak hour and the restaurant's typical prep time. A zeroed dummy

means that category is no different from its baseline category, not that it does not exist.

Ridge and Lasso reached almost the same CV RMSE (\[5.41] and \[5.41]), so the extra features

were not hurting prediction, only adding noise.



\### Why impurity and permutation importance can disagree

Impurity importance counts how much each feature reduces error inside the trees as they were

built on the training data. It can favour features with many possible split points, and it

splits credit between correlated features (here distance\_km and dist\_x\_rain). Permutation

importance shuffles one feature on held-out data and measures how much the error rises, so it

reflects what the model needs at prediction time, but correlated features can still hide each

other because the model can lean on the unshuffled copy. Distance was the top feature by

impurity (\[0.69] of the total). \[Describe how your permutation top five compares: which

features appear in both lists and which differ.]



\### Out-of-bag R-squared versus validation R-squared

The out-of-bag R-squared was \[0.836] and the R-squared on the 20% validation split was

\[0.834], with \[0.830] on the test set. The three figures are within about 0.006 of each other.

The out-of-bag score is an honest estimate, because each tree is scored on rows it did not

see, so a close match means the forest is not overfitting. The settings min\_samples\_leaf = 10

and 200 trees help keep it stable.



\### What the error pattern by distance means for presentation

On the test set the residual standard deviation grew from \[4.35] min for short orders (up to

3 km) to \[4.95] min for medium and \[5.94] min for long orders, so the spread of errors widens

with distance. That makes sense because longer trips have more things that can go wrong. So

the app should not show a single exact time. It should show a range whose width grows with

distance, for example a narrow window for short orders and a wider one for long orders, so the

customer's trust is not lost on the orders where the model is least certain. The

"distance missing" orders had an RMSE of \[14.07] min, which is about as bad as the baseline

(\[14.75] min). When distance is missing, my pipeline fills in the training median (3.56 km),

and distance is the strongest driver of delivery time, so the model is effectively guessing.

For those orders the app should not show a precise ETA. The better fix is to repair the missing

distance upstream, for example by calculating it from the addresses, and to show a wide range

or a generic message until that happens.



\### Limitations

The model is least reliable for orders with a missing distance, and its errors also grow on

long-distance orders, and the data are synthetic and cover only January to April, so real

traffic, riders and restaurant behaviour are not represented. The \[final model] reaches a test

RMSE of about \[5.6] min, and the remaining error is mostly random noise that the available

features cannot explain, so the estimate should be described as a typical figure and not a

guarantee.

