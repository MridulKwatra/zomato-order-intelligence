# Part B, Stage 2: cancellation-risk classifier

## Task 9: framing and imbalance diagnostics

Positive class: `cancelled = 1` (the order is cancelled). Business costs: a missed cancellation (false negative) costs INR 120; an unnecessary confirmation call (false positive) costs INR 15.

|set|orders|not cancelled (0)|cancelled (1)|positive rate|
|-|-|-|-|-|
|train|9568|8942|626|0.0654|
|test|2392|2235|157|0.0656|

Accuracy of a "never cancelled" dummy classifier on the test set: **0.9344**. Precision-recall AUC of a no-skill classifier (equal to the positive rate): **0.0656** (test), 0.0654 (train).

## Task 10: leakage audit with evidence

A plain logistic regression trained with `refund\_issued` and `delivery\_time\_min` added to the usual features reaches a test ROC-AUC of **0.9976** (reporting figure only). That is far too good to be true: those columns are not available when the cancellation risk is needed. They are removed, and the leak-free feature set (the Stage 1 set, built by `build\_features`) is used for everything below.

Additions to the leakage register (the Stage 1 exclusions still apply):

|column|decision|reason|
|-|-|-|
|refund\_issued|excluded|recorded after the order outcome; it equals 1 for every cancelled order|
|delivery\_time\_min|excluded|known only after delivery; it is an outcome, not an order-time input|
|prep\_time\_min|excluded|same decision as Stage 1: realised kitchen time is not known at order time; the restaurant's typical prep time (avg\_prep\_min) is used|
|rider\_load|kept|same decision as Stage 1: visible in the dispatch system when the order is placed|

## Task 11: logistic regression at the default 0.5 threshold (test set)

|model|threshold|TN|FP|FN|TP|precision|recall|f1|
|-|-|-|-|-|-|-|-|-|
|LogReg default|0.5000|2227|8|143|14|0.6364|0.0892|0.1564|
|LogReg class weights|0.5000|1652|583|44|113|0.1624|0.7197|0.2649|

Precision, recall and F1 were also computed by hand from the confusion-matrix cells and match the library values (asserted). Class predictions versus predicted probabilities for the five test orders with the highest predicted risk of the default model:

|order\_id|actual|predicted class (0.5)|predicted probability|
|-|-|-|-|
|108498|1|1|0.8391|
|106784|1|1|0.7570|
|107570|1|1|0.7465|
|108013|1|1|0.7182|
|105510|1|1|0.6655|

## Task 12: five approaches compared by stratified 5-fold cross-validation (training set)

Folds: `StratifiedKFold(n\_splits=5, shuffle=True, random\_state=42)`, identical for every approach. Oversampling structure: `imblearn.pipeline.Pipeline` with steps \['features', 'prep', 'smote', 'model']; SMOTE sits after the preprocessing and resamples only the training part of each fold, never the validation fold or the test set. XGBoost `scale\_pos\_weight` = 14.28 (negatives / positives).

|approach|precision|recall|f1|pr\_auc|pr\_auc\_fold\_std|roc\_auc|
|-|-|-|-|-|-|-|
|a) LogReg default|0.5350|0.0559|0.1009|0.2620|0.0350|0.7777|
|b) LogReg class weights|0.1503|0.6790|0.2460|0.2516|0.0308|0.7753|
|c) LogReg + SMOTE|0.1509|0.6774|0.2467|0.2517|0.0327|0.7731|
|d) RandomForest class weights|0.3679|0.1854|0.2464|0.2458|0.0381|0.7685|
|e) XGBoost scale\_pos\_weight|0.1732|0.6103|0.2697|0.2640|0.0334|0.7718|

Best by mean cross-validated PR-AUC: **e) XGBoost scale\_pos\_weight**. Gap to the runner-up: 0.0019; fold standard deviation of the best: 0.0334; near-tie (gap below one fold standard deviation): **True**.

## Task 13: interpretable tree and pruning

|tree|depth|train PR-AUC|test PR-AUC|train-test gap|
|-|-|-|-|-|
|unpruned (no depth limit)|24|1.0000|0.0845|0.9155|
|pruned (max\_depth 4, min\_samples\_leaf 50)|4|0.2033|0.2071|-0.0038|

Root Gini impurity by hand (1 minus the sum of squared class proportions) = 0.122292; it equals the library's root impurity to within 1e-9 (asserted).

Rules of the pruned tree (depth at most 4):

```
|--- num\_\_distance\_km <= 1.52
|   |--- cat\_\_payment\_mode\_cod <= 0.50
|   |   |--- num\_\_order\_value\_inr <= 0.02
|   |   |   |--- num\_\_rider\_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num\_\_rider\_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num\_\_order\_value\_inr >  0.02
|   |   |   |--- num\_\_rider\_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num\_\_rider\_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat\_\_payment\_mode\_cod >  0.50
|   |   |--- num\_\_rider\_load <= 1.78
|   |   |   |--- num\_\_order\_value\_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num\_\_order\_value\_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num\_\_rider\_load >  1.78
|   |   |   |--- class: 0
|--- num\_\_distance\_km >  1.52
|   |--- num\_\_rider\_load <= 0.36
|   |   |--- cat\_\_payment\_mode\_cod <= 0.50
|   |   |   |--- num\_\_order\_value\_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num\_\_order\_value\_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat\_\_payment\_mode\_cod >  0.50
|   |   |   |--- class: 0
|   |--- num\_\_rider\_load >  0.36
|   |   |--- num\_\_order\_value\_inr <= -0.16
|   |   |   |--- num\_\_distance\_km <= 2.19
|   |   |   |   |--- class: 0
|   |   |   |--- num\_\_distance\_km >  2.19
|   |   |   |   |--- class: 0
|   |   |--- num\_\_order\_value\_inr >  -0.16
|   |   |   |--- num\_\_hour\_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- num\_\_hour\_cos >  -1.08
|   |   |   |   |--- class: 0
```

## Task 14: threshold chosen by business cost

Sweep of thresholds 0.05 to 0.95 (step 0.01) on the **training out-of-fold** probabilities of e) XGBoost scale\_pos\_weight; expected cost = (120 x FN + 15 x FP) / orders x 1000. Every fifth threshold is shown (the full sweep is `experiments/cancel\_threshold\_sweep.csv`):

|threshold|FP|FN|cost\_per\_1000|
|-|-|-|-|
|0.0500|8352|6|13168.8963|
|0.1000|7259|29|11743.8336|
|0.1500|6172|49|10290.5518|
|0.2000|5212|75|9111.6221|
|0.2500|4381|100|8122.3871|
|0.3000|3695|127|7385.5560|
|0.3500|3111|158|6858.8002|
|0.4000|2617|187|6448.0560|
|0.4500|2199|216|6156.4590|
|0.5000|1821|244|5915.0293|
|0.5500|1473|277|5783.3403|
|0.6000|1152|323|5857.0234|
|0.6500|891|357|5874.2684|
|0.7000|642|390|5897.7843|
|0.7500|419|428|6024.7701|
|0.8000|252|484|6465.3010|
|0.8500|107|539|6927.7801|
|0.9000|32|586|7399.6656|
|0.9500|2|622|7804.1388|

Chosen threshold (lowest out-of-fold cost, ties to the lower threshold): **0.55** (out-of-fold cost INR 5783.3 per 1000 orders). Saved in `models/cancel\_threshold.json`.

Test set at the chosen threshold and at 0.5 (INR per 1000 orders in `cost\_per\_1000`):

|model|threshold|TN|FP|FN|TP|precision|recall|pr\_auc|cost\_per\_1000|
|-|-|-|-|-|-|-|-|-|-|
|e) XGBoost scale\_pos\_weight @ chosen threshold|0.5500|1843|392|56|101|0.2049|0.6433|0.3222|5267.5585|
|e) XGBoost scale\_pos\_weight @ 0.5|0.5000|1767|468|54|103|0.1804|0.6561|0.3222|5643.8127|

Reference policies on the test set:

|policy|test cost per 1000 orders (INR)|
|-|-|
|flag nothing|7876.2542|
|flag everything|14015.4682|

## Task 15: explanation with SHAP (XGBoost, tree explainer, test set)

Global importance, five features with the highest mean absolute SHAP value:

|feature|mean\_abs\_shap|
|-|-|
|num\_\_rider\_load|0.5050|
|num\_\_order\_value\_inr|0.4666|
|num\_\_distance\_km|0.4642|
|cat\_\_payment\_mode\_cod|0.4336|
|num\_\_promo\_used|0.2476|

Three test orders. For each, base value + sum of the SHAP values equals the raw log-odds margin `predict(X, output\_margin=True)` to within 1e-4 (asserted):

|order|order\_id|base\_value|raw\_margin|probability|top 3 contributions|
|-|-|-|-|-|-|
|highest predicted risk|107570|0.1191|3.5142|0.9711|num\_\_distance\_km (+0.923); num\_\_dist\_x\_heavy (+0.723); cat\_\_payment\_mode\_cod (+0.598)|
|near the median|106285|0.1191|-1.0379|0.2616|num\_\_rider\_load (-1.244); cat\_\_payment\_mode\_cod (+0.881); num\_\_promo\_used (-0.428)|
|lowest predicted risk|100533|0.1191|-4.7878|0.0083|num\_\_order\_value\_inr (-1.596); num\_\_rider\_load (-1.000); num\_\_rating (-0.844)|

* Order 107570 (highest predicted risk): the model gives it a 97.1% cancellation score (XGBoost, with positives up-weighted, so read it as a ranking score); it is pushed up mainly by distance\_km, dist\_x\_heavy, payment\_mode\_cod and pulled down by nothing in the top three.
* Order 106285 (near the median): the model gives it a 26.2% cancellation score (XGBoost, with positives up-weighted, so read it as a ranking score); it is pushed up mainly by payment\_mode\_cod and pulled down by rider\_load, promo\_used.
* Order 100533 (lowest predicted risk): the model gives it a 0.8% cancellation score (XGBoost, with positives up-weighted, so read it as a ranking score); it is pushed up mainly by nothing in the top three and pulled down by order\_value\_inr, rider\_load, rating.

## Task 16: saved artefact

`models/cancel\_pipeline.joblib` (e) XGBoost scale\_pos\_weight): 0.07 MB, SHA-256 `c9fd06f475c2001754983341f5052ca67231a0d747660c4fde7696a819063470`; first pipeline step `features` (`build\_features` through `FunctionTransformer`). Reloaded and checked on five test rows. Threshold file: `models/cancel\_threshold.json`.

<!-- ANALYSIS: written by me, kept when the script is re-run -->

**My analysis**

**Why accuracy and ROC-AUC are poor headline metrics here.** About 6.5% of orders are cancelled, so a model that never flags anything is 93.4% accurate while catching no cancellations, and accuracy hides that. ROC-AUC can look reassuring (\[0.78]) because the huge number of non-cancelled orders keeps the false positive rate low even when most flags are wrong. PR-AUC looks only at the positive class, so it shows how well the model finds cancellations without wasting calls. The no-skill value is the positive rate (\[0.066]), and my models reach about \[0.26] in cross-validation and \[0.32] on the test set.

**Why the leakage columns are unavailable.** refund\_issued is recorded after the outcome and is 1 for every cancelled order, and delivery\_time\_min exists only after delivery. With them, the test ROC-AUC was \[0.998], which is a warning sign, not a good result. At the moment we need the risk, neither exists.

**The five approaches and the near-tie.** By the stated rule (highest mean cross-validated PR-AUC) the winner is XGBoost with scale\_pos\_weight (\[0.264]). The gap to the runner-up is \[0.002], far smaller than the fold standard deviation of \[0.033], so the approaches are statistically indistinguishable. I chose XGBoost because the rule says so, but the plain logistic regression is almost as good and easier to explain. The default logistic regression had decent PR-AUC but flagged almost nothing at 0.5 (recall about \[0.06]), which shows that ranking quality and the 0.5 cut-off are separate questions. Resampling and class weights changed recall and precision at 0.5, but did not improve ranking.

**Pruning.** The unpruned tree fits the training data almost perfectly and its test PR-AUC is much lower, so it overfits. The pruned tree (depth 4, at least 50 per leaf) has a \[train-test gap of X], so limiting growth trades a little training fit for stability. \[Describe what the first splits in the printed rules show.]

**Why the best threshold is not 0.5.** A missed cancellation costs INR 120 and a needless confirmation call costs INR 15, so missing one is eight times worse. That pushes the cost-optimal rule toward flagging more orders than a 0.5 cut-off. The model was trained with positives up-weighted, so its probabilities are inflated, and the optimal threshold on the training out-of-fold predictions was \[0.55]. On the test set, this gives a cost of INR \[5,268] per 1,000 orders against \[5,644] at 0.5 and \[7,876] for flagging nothing.

**SHAP.** \[Read the three order sentences in the report and rewrite them in your own words. The global top five show which features drive cancellations, and you can check that they match the generating logic: distance, rider load, heavy rain, cash on delivery and order value.]

