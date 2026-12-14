"""Part B, Stage 2: cancellation-risk classifier. Run: PYTHONPATH=. python scripts/partB_cancel.py"""
import hashlib
import json
import os

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import build_features, make_freq_counts, make_pipeline, make_preprocessor
from src.reporting import md_table, write_report

SEED = 42
np.random.seed(SEED)
for d in ["reports", "models", "experiments"]:
    os.makedirs(d, exist_ok=True)

COST_FN, COST_FP = 120, 15            # INR: missed cancellation / unnecessary confirmation call
TARGET = "cancelled"
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train, y_test = train[TARGET].to_numpy(), test[TARGET].to_numpy()
freq = make_freq_counts(train)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)   # same folds for every approach
OUT = ["# Part B, Stage 2: cancellation-risk classifier\n"]


def section(title, body):
    OUT.append(f"\n## {title}\n\n{body}\n")


def cells(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return int(tn), int(fp), int(fn), int(tp)


def cost_per_1000(fn, fp, n):
    return (COST_FN * fn + COST_FP * fp) / n * 1000


def metric_row(name, y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = cells(y, pred)
    return {"model": name, "threshold": thr, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "pr_auc": average_precision_score(y, proba), "roc_auc": roc_auc_score(y, proba),
            "cost_per_1000": cost_per_1000(fn, fp, len(y))}


# ------------------------------------------------------------------ task 9: framing and imbalance
pos_tr, pos_te = int(y_train.sum()), int(y_test.sum())
rate_tr, rate_te = pos_tr / len(y_train), pos_te / len(y_test)
dummy = DummyClassifier(strategy="most_frequent").fit(train, y_train)
dummy_acc = float((dummy.predict(test) == y_test).mean())
counts = pd.DataFrame([("train", len(y_train), len(y_train) - pos_tr, pos_tr, rate_tr),
                       ("test", len(y_test), len(y_test) - pos_te, pos_te, rate_te)],
                      columns=["set", "orders", "not cancelled (0)", "cancelled (1)", "positive rate"])
section("Task 9: framing and imbalance diagnostics",
        f"Positive class: `cancelled = 1` (the order is cancelled). Business costs: a missed cancellation "
        f"(false negative) costs INR {COST_FN}; an unnecessary confirmation call (false positive) costs INR {COST_FP}.\n\n"
        f"{md_table(counts)}\n\nAccuracy of a \"never cancelled\" dummy classifier on the test set: **{dummy_acc:.4f}**. "
        f"Precision-recall AUC of a no-skill classifier (equal to the positive rate): **{rate_te:.4f}** (test), "
        f"{rate_tr:.4f} (train).")
print(f"positive rate train {rate_tr:.4f} test {rate_te:.4f}; dummy accuracy {dummy_acc:.4f}")

# ------------------------------------------------------------------ task 10: leakage audit with evidence
feat_only = make_pipeline(LogisticRegression(), freq, True)[:-1].fit(train, y_train)
LEAK = ["refund_issued", "delivery_time_min"]
sc = StandardScaler().fit(train[LEAK])


def leak_matrix(df):
    return np.column_stack([feat_only.transform(df), sc.transform(df[LEAK])])


leak_lr = LogisticRegression(max_iter=2000).fit(leak_matrix(train), y_train)
leak_auc = roc_auc_score(y_test, leak_lr.predict_proba(leak_matrix(test))[:, 1])
leak_new = pd.DataFrame([
    ("refund_issued", "excluded", "recorded after the order outcome; it equals 1 for every cancelled order"),
    ("delivery_time_min", "excluded", "known only after delivery; it is an outcome, not an order-time input"),
    ("prep_time_min", "excluded", "same decision as Stage 1: realised kitchen time is not known at order time; "
                                  "the restaurant's typical prep time (avg_prep_min) is used"),
    ("rider_load", "kept", "same decision as Stage 1: visible in the dispatch system when the order is placed"),
], columns=["column", "decision", "reason"])
section("Task 10: leakage audit with evidence",
        f"A plain logistic regression trained with `refund_issued` and `delivery_time_min` added to the usual "
        f"features reaches a test ROC-AUC of **{leak_auc:.4f}** (reporting figure only). That is far too good to be "
        f"true: those columns are not available when the cancellation risk is needed. They are removed, and the "
        f"leak-free feature set (the Stage 1 set, built by `build_features`) is used for everything below.\n\n"
        f"Additions to the leakage register (the Stage 1 exclusions still apply):\n\n{md_table(leak_new)}")
print(f"leak demo test ROC-AUC {leak_auc:.4f}")

# ------------------------------------------------------------------ task 11: logistic regression at 0.5
lr_def = make_pipeline(LogisticRegression(max_iter=2000), freq, True).fit(train, y_train)
lr_bal = make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), freq, True).fit(train, y_train)
p_def, p_bal = lr_def.predict_proba(test)[:, 1], lr_bal.predict_proba(test)[:, 1]
rows11 = [metric_row("LogReg default", y_test, p_def), metric_row("LogReg class weights", y_test, p_bal)]
for r, p in zip(rows11, [p_def, p_bal]):                      # hand check against the library
    tn, fp, fn, tp = r["TN"], r["FP"], r["FN"], r["TP"]
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    pred = (p >= 0.5).astype(int)
    assert np.isclose(prec, precision_score(y_test, pred, zero_division=0))
    assert np.isclose(rec, recall_score(y_test, pred, zero_division=0))
    assert np.isclose(f1, f1_score(y_test, pred, zero_division=0))
print("hand-computed precision, recall and F1 equal the library values")
top5 = np.argsort(-p_def)[:5]
five = pd.DataFrame({"order_id": test["order_id"].to_numpy()[top5], "actual": y_test[top5],
                     "predicted class (0.5)": (p_def[top5] >= 0.5).astype(int),
                     "predicted probability": p_def[top5]})
section("Task 11: logistic regression at the default 0.5 threshold (test set)",
        f"{md_table(pd.DataFrame(rows11)[['model', 'threshold', 'TN', 'FP', 'FN', 'TP', 'precision', 'recall', 'f1']])}\n\n"
        f"Precision, recall and F1 were also computed by hand from the confusion-matrix cells and match the "
        f"library values (asserted). Class predictions versus predicted probabilities for the five test orders with "
        f"the highest predicted risk of the default model:\n\n{md_table(five)}")

# ------------------------------------------------------------------ task 12: five approaches, resampling inside folds
neg_pos = float((y_train == 0).sum() / (y_train == 1).sum())
smote_pipe = ImbPipeline([
    ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq})),
    ("prep", make_preprocessor(True)),
    ("smote", SMOTE(random_state=SEED)),              # runs ONLY when fitting a training fold
    ("model", LogisticRegression(max_iter=2000))])
approaches = {
    "a) LogReg default": make_pipeline(LogisticRegression(max_iter=2000), freq, True),
    "b) LogReg class weights": make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), freq, True),
    "c) LogReg + SMOTE": smote_pipe,
    "d) RandomForest class weights": make_pipeline(RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED), freq, False),
    "e) XGBoost scale_pos_weight": make_pipeline(XGBClassifier(
        scale_pos_weight=neg_pos, n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
        colsample_bytree=0.8, random_state=SEED, n_jobs=2, eval_metric="logloss"), freq, False)}
scoring = {"precision": make_scorer(precision_score, zero_division=0), "recall": "recall",
           "f1": make_scorer(f1_score, zero_division=0), "pr_auc": "average_precision", "roc_auc": "roc_auc"}
cv_rows = []
for name, pipe in approaches.items():
    r = cross_validate(pipe, train, y_train, cv=skf, scoring=scoring, n_jobs=1, error_score="raise")
    cv_rows.append({"approach": name, "precision": r["test_precision"].mean(), "recall": r["test_recall"].mean(),
                    "f1": r["test_f1"].mean(), "pr_auc": r["test_pr_auc"].mean(),
                    "pr_auc_fold_std": r["test_pr_auc"].std(), "roc_auc": r["test_roc_auc"].mean()})
    print(f"CV {name}: PR-AUC {cv_rows[-1]['pr_auc']:.4f} +/- {cv_rows[-1]['pr_auc_fold_std']:.4f}")
cv_df = pd.DataFrame(cv_rows)
ranked = cv_df.sort_values("pr_auc", ascending=False).reset_index(drop=True)
best_name = ranked.loc[0, "approach"]
gap = ranked.loc[0, "pr_auc"] - ranked.loc[1, "pr_auc"]
near_tie = gap < ranked.loc[0, "pr_auc_fold_std"]
best_pipe = approaches[best_name]
section("Task 12: five approaches compared by stratified 5-fold cross-validation (training set)",
        f"Folds: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, identical for every approach. "
        f"Oversampling structure: `imblearn.pipeline.Pipeline` with steps "
        f"{[n for n, _ in smote_pipe.steps]}; SMOTE sits after the preprocessing and resamples only the training "
        f"part of each fold, never the validation fold or the test set. XGBoost `scale_pos_weight` = "
        f"{neg_pos:.2f} (negatives / positives).\n\n{md_table(cv_df)}\n\n"
        f"Best by mean cross-validated PR-AUC: **{best_name}**. Gap to the runner-up: {gap:.4f}; fold standard "
        f"deviation of the best: {ranked.loc[0, 'pr_auc_fold_std']:.4f}; near-tie (gap below one fold standard "
        f"deviation): **{near_tie}**.")
print(f"best approach: {best_name}; gap {gap:.4f}; near tie: {near_tie}")

# ------------------------------------------------------------------ task 13: decision tree and pruning
tree_full = make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED), freq, False).fit(train, y_train)
tree_pr = make_pipeline(DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=50,
                                               random_state=SEED), freq, False).fit(train, y_train)


def pr(pipe, df, y):
    return average_precision_score(y, pipe.predict_proba(df)[:, 1])


tree_tab = pd.DataFrame([
    ("unpruned (no depth limit)", tree_full.named_steps["model"].get_depth(), pr(tree_full, train, y_train), pr(tree_full, test, y_test)),
    ("pruned (max_depth 4, min_samples_leaf 50)", tree_pr.named_steps["model"].get_depth(), pr(tree_pr, train, y_train), pr(tree_pr, test, y_test))],
    columns=["tree", "depth", "train PR-AUC", "test PR-AUC"])
tree_tab["train-test gap"] = tree_tab["train PR-AUC"] - tree_tab["test PR-AUC"]
p1 = y_train.mean()
gini_hand = 1 - p1 ** 2 - (1 - p1) ** 2
for t in (tree_full, tree_pr):
    assert abs(gini_hand - t.named_steps["model"].tree_.impurity[0]) < 1e-9
print(f"root Gini by hand {gini_hand:.6f} equals the library value")
tnames = list(tree_pr.named_steps["prep"].get_feature_names_out())
rules = export_text(tree_pr.named_steps["model"], feature_names=tnames, max_depth=4)
section("Task 13: interpretable tree and pruning",
        f"{md_table(tree_tab)}\n\nRoot Gini impurity by hand (1 minus the sum of squared class proportions) = "
        f"{gini_hand:.6f}; it equals the library's root impurity to within 1e-9 (asserted).\n\n"
        f"Rules of the pruned tree (depth at most 4):\n\n```\n{rules}```")

# ------------------------------------------------------------------ task 14: threshold chosen by business cost
oof = cross_val_predict(clone(best_pipe), train, y_train, cv=skf, method="predict_proba")[:, 1]
grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
sweep = []
for t in grid:
    tn, fp, fn, tp = cells(y_train, (oof >= t).astype(int))
    sweep.append({"threshold": t, "FP": fp, "FN": fn, "cost_per_1000": cost_per_1000(fn, fp, len(y_train))})
sweep_df = pd.DataFrame(sweep)
sweep_df.to_csv("experiments/cancel_threshold_sweep.csv", index=False)
best_thr = float(sweep_df.loc[sweep_df["cost_per_1000"].idxmin(), "threshold"])   # first minimum = lowest threshold
oof_cost = float(sweep_df["cost_per_1000"].min())
final_pipe = clone(best_pipe).fit(train, y_train)
p_test = final_pipe.predict_proba(test)[:, 1]
at_best, at_half = metric_row(f"{best_name} @ chosen threshold", y_test, p_test, best_thr), \
    metric_row(f"{best_name} @ 0.5", y_test, p_test, 0.5)
n_te = len(y_test)
ref = pd.DataFrame([("flag nothing", cost_per_1000(int(y_test.sum()), 0, n_te)),
                    ("flag everything", cost_per_1000(0, int((y_test == 0).sum()), n_te))],
                   columns=["policy", "test cost per 1000 orders (INR)"])
show = sweep_df[(sweep_df["threshold"] * 100).round().astype(int) % 5 == 0]
json.dump({"threshold": best_thr, "model": best_name, "cost_fn_inr": COST_FN, "cost_fp_inr": COST_FP,
           "selected_on": "training out-of-fold predictions", "oof_cost_per_1000": round(oof_cost, 2)},
          open("models/cancel_threshold.json", "w"), indent=1)
section("Task 14: threshold chosen by business cost",
        f"Sweep of thresholds 0.05 to 0.95 (step 0.01) on the **training out-of-fold** probabilities of "
        f"{best_name}; expected cost = (120 x FN + 15 x FP) / orders x 1000. Every fifth threshold is shown "
        f"(the full sweep is `experiments/cancel_threshold_sweep.csv`):\n\n{md_table(show)}\n\n"
        f"Chosen threshold (lowest out-of-fold cost, ties to the lower threshold): **{best_thr:.2f}** "
        f"(out-of-fold cost INR {oof_cost:.1f} per 1000 orders). Saved in `models/cancel_threshold.json`.\n\n"
        f"Test set at the chosen threshold and at 0.5 (INR per 1000 orders in `cost_per_1000`):\n\n"
        f"{md_table(pd.DataFrame([at_best, at_half])[['model', 'threshold', 'TN', 'FP', 'FN', 'TP', 'precision', 'recall', 'pr_auc', 'cost_per_1000']])}\n\n"
        f"Reference policies on the test set:\n\n{md_table(ref)}")
print(f"chosen threshold {best_thr:.2f}; test cost/1000: {at_best['cost_per_1000']:.1f} (0.5: {at_half['cost_per_1000']:.1f}); "
      f"recall {at_best['recall']:.3f} precision {at_best['precision']:.3f}; test PR-AUC {at_best['pr_auc']:.4f}")

# ------------------------------------------------------------------ task 15: SHAP for the tree model
xgb_pipe = clone(approaches["e) XGBoost scale_pos_weight"]).fit(train, y_train)
Xte = xgb_pipe[:-1].transform(test)
Xte = Xte.toarray() if hasattr(Xte, "toarray") else Xte
xmodel = xgb_pipe.named_steps["model"]
xnames = list(xgb_pipe.named_steps["prep"].get_feature_names_out())
explainer = shap.TreeExplainer(xmodel)
sv = explainer.shap_values(Xte)
if isinstance(sv, list):
    sv = sv[-1]
sv = np.asarray(sv)
if sv.ndim == 3:
    sv = sv[:, :, -1]
base = float(np.ravel(explainer.expected_value)[-1])
margin = xmodel.predict(Xte, output_margin=True)            # raw log-odds, not the probability
prob = xmodel.predict_proba(Xte)[:, 1]
glob = pd.DataFrame({"feature": xnames, "mean_abs_shap": np.abs(sv).mean(axis=0)}) \
    .sort_values("mean_abs_shap", ascending=False).head(5)
picks = [("highest predicted risk", int(np.argmax(prob))), ("near the median", int(np.argsort(prob)[len(prob) // 2])),
         ("lowest predicted risk", int(np.argmin(prob)))]
local, sentences = [], []
for label, i in picks:
    assert abs(base + sv[i].sum() - margin[i]) < 1e-4, (label, base + sv[i].sum(), margin[i])
    top = np.argsort(-np.abs(sv[i]))[:3]
    local.append({"order": label, "order_id": int(test["order_id"].iloc[i]), "base_value": base,
                  "raw_margin": float(margin[i]), "probability": float(prob[i]),
                  "top 3 contributions": "; ".join(f"{xnames[j]} ({sv[i][j]:+.3f})" for j in top)})
    ups = [xnames[j].split("__", 1)[1] for j in top if sv[i][j] > 0]
    downs = [xnames[j].split("__", 1)[1] for j in top if sv[i][j] <= 0]
    sentences.append(f"- Order {int(test['order_id'].iloc[i])} ({label}): the model gives it a "
                     f"{prob[i]:.1%} cancellation score (XGBoost, with positives up-weighted, so read it as a "
                     f"ranking score); it is pushed up mainly by {', '.join(ups) if ups else 'nothing in the top three'} "
                     f"and pulled down by {', '.join(downs) if downs else 'nothing in the top three'}.")
print("SHAP additivity (base + sum of SHAP = raw margin) holds for all three orders")
section("Task 15: explanation with SHAP (XGBoost, tree explainer, test set)",
        f"Global importance, five features with the highest mean absolute SHAP value:\n\n{md_table(glob)}\n\n"
        f"Three test orders. For each, base value + sum of the SHAP values equals the raw log-odds margin "
        f"`predict(X, output_margin=True)` to within 1e-4 (asserted):\n\n{md_table(pd.DataFrame(local))}\n\n"
        + "\n".join(sentences))

# ------------------------------------------------------------------ task 16: artefact
path = "models/cancel_pipeline.joblib"
joblib.dump(final_pipe, path, compress=3)
size_mb = os.path.getsize(path) / 1e6
assert size_mb < 25, size_mb
sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
loaded = joblib.load(path)
assert np.allclose(loaded.predict_proba(test.head(5))[:, 1], final_pipe.predict_proba(test.head(5))[:, 1])
first = list(loaded.named_steps) if hasattr(loaded, "named_steps") else []
section("Task 16: saved artefact",
        f"`{path}` ({best_name}): {size_mb:.2f} MB, SHA-256 `{sha}`; first pipeline step `{first[0]}` "
        f"(`build_features` through `FunctionTransformer`). Reloaded and checked on five test rows. "
        f"Threshold file: `models/cancel_threshold.json`.")
print(f"saved {path}: {size_mb:.2f} MB")
write_report("reports/partB_cancel_risk.md", "".join(OUT))
print("report written: reports/partB_cancel_risk.md")