"""Part B, Stage 1: delivery-time (ETA) regression. Run: PYTHONPATH=. python scripts/partB_eta.py"""
import hashlib
import json
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (CAT_FEATURES, DIST_CUTS, NUM_FEATURES, eta_val_split,
                          make_freq_counts, make_pipeline)
from src.reporting import md_table, write_report

SEED = 42
np.random.seed(SEED)
for d in ["reports", "models", "experiments"]:
    os.makedirs(d, exist_ok=True)

TARGET = "delivery_time_min"
SCORING = "neg_root_mean_squared_error"


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train, y_test = train[TARGET], test[TARGET]
freq = make_freq_counts(train)                       # training set only, no target used
tr80, val20 = eta_val_split(train)                   # the ONE ETA validation split
y80, yval = tr80[TARGET], val20[TARGET]
DATA_VERSION = hashlib.sha256(open("data/train.csv", "rb").read()).hexdigest()
kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
OUT = ["# Part B, Stage 1: delivery-time (ETA) regression\n"]


def section(title, body):
    OUT.append(f"\n## {title}\n\n{body}\n")


# ---------------------------------------------------------------- experiment log helpers
LOG, PIPES = [], {}


def clean_params(p):
    return {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v) for k, v in p.items()}


def log_run(run_id, model, params, cv_mean, cv_std, val_rmse, pipe, notes=""):
    LOG.append({"run_id": run_id, "model": model, "data_version": DATA_VERSION,
                "params_json": json.dumps(clean_params(params), sort_keys=True, default=str),
                "cv_rmse_mean": round(float(cv_mean), 4), "cv_rmse_std": round(float(cv_std), 4),
                "val_rmse": round(float(val_rmse), 4), "test_rmse": "", "test_mae": "",
                "test_r2": "", "notes": notes})
    PIPES[run_id] = pipe


def val_rmse_of(pipe):
    fitted = clone(pipe).fit(tr80, y80)
    return rmse(yval, fitted.predict(val20))


def cv_of(pipe):
    s = -cross_val_score(pipe, train, y_train, cv=kf, scoring=SCORING)
    return s.mean(), s.std()


def log_search(run_id, model, gs, notes=""):
    i = gs.best_index_
    log_run(run_id, model, gs.best_params_, -gs.cv_results_["mean_test_score"][i],
            gs.cv_results_["std_test_score"][i], val_rmse_of(gs.best_estimator_),
            clone(gs.best_estimator_), notes)


# ---------------------------------------------------------------- task 1: framing and baseline
base_rmse = rmse(y_test, np.full(len(test), y_train.mean()))
target_rmse = 0.7 * base_rmse
section("Task 1: problem framing",
        f"Target: `{TARGET}` (minutes). Problem type: supervised regression. Success metric: RMSE in "
        f"minutes (also MAE and R-squared). Baseline: predict the training-set mean "
        f"({y_train.mean():.3f} min) for every order. Baseline test RMSE (reporting figure only): "
        f"**{base_rmse:.3f}** min. Success criterion: the final model must reduce test RMSE by at least "
        f"30 percent, i.e. reach a test RMSE of at most **{target_rmse:.3f}** min.")
print(f"baseline test RMSE {base_rmse:.3f}; target <= {target_rmse:.3f}")

# ---------------------------------------------------------------- task 2: leakage register
leak = pd.DataFrame([
    ("order_id", "excluded", "identifier; carries no information about delivery time"),
    ("customer_id", "excluded", "identifier; customer attributes are not part of the ETA feature set"),
    ("restaurant_id", "replaced", "used only to join restaurant attributes and for frequency encoding"),
    ("order_ts", "transformed", "replaced by hour, peak flag and sine/cosine of the hour"),
    ("delivery_time_min", "excluded (target)", "this is the quantity being predicted"),
    ("cancelled", "excluded", "order outcome, not known when the estimate is shown"),
    ("refund_issued", "excluded", "recorded after the order outcome"),
    ("is_value_outlier", "excluded", "Part A flag derived from order_value_inr; adds nothing beyond it"),
    ("prep_time_min", "excluded",
     "the realised kitchen time is only measured after the kitchen has finished, so it is not known "
     "when the estimate is shown; the restaurant's typical prep time (avg_prep_min) is used instead"),
    ("rider_load", "kept",
     "orders already assigned to the rider are visible in the dispatch system when the customer "
     "checks out, so it is known at the moment the estimate is shown"),
], columns=["column", "decision", "reason"])
section("Task 2: leakage register and feature design",
        "Features come from `src/features.py` (`build_features` is the first step of every pipeline "
        "via `FunctionTransformer(build_features, kw_args={\"freq_counts\": freq_counts})`). "
        "The restaurant frequency counts use no target and are computed once on the whole training set; "
        "they then travel inside the pickled pipeline.\n\n" + md_table(leak)
        + f"\n\nNumeric features: {', '.join(NUM_FEATURES)}.\n\nCategorical features: {', '.join(CAT_FEATURES)}.")

# ---------------------------------------------------------------- task 3: linear and kNN
lin_pipe = make_pipeline(LinearRegression(), freq, linear=True)
lin_fit = clone(lin_pipe).fit(train, y_train)
Xd = lin_fit[:-1].transform(train)
Xd = Xd.toarray() if hasattr(Xd, "toarray") else Xd
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(Xd)), Xd]))
print(f"design matrix with intercept: rank {rank}, columns {Xd.shape[1] + 1}")
assert rank == Xd.shape[1] + 1
assert TARGET not in lin_fit.named_steps["prep"].get_feature_names_out()

prep = lin_fit.named_steps["prep"]
names = prep.get_feature_names_out()
scale = prep.named_transformers_["num"].named_steps["sc"].scale_
ohe = prep.named_transformers_["cat"].named_steps["oh"]
baseline_level = {f: ohe.categories_[i][ohe.drop_idx_[i]] for i, f in enumerate(CAT_FEATURES)}


def describe(name, coef):
    kind, f = name.split("__", 1)
    if kind == "num":
        return f"{coef / scale[NUM_FEATURES.index(f)]:+.3f} min per +1 unit of {f}"
    feat = next(c for c in CAT_FEATURES if f.startswith(c + "_"))
    return f"{coef:+.2f} min vs baseline '{baseline_level[feat]}' for {feat} = {f[len(feat) + 1:]}"


coefs = lin_fit.named_steps["model"].coef_
top3 = np.argsort(-np.abs(coefs))[:3]
lin_top = pd.DataFrame({"feature": names[top3], "standardised_coef": coefs[top3],
                        "meaning": [describe(names[i], coefs[i]) for i in top3]})
lin_cv = cv_of(lin_pipe)
log_run("lin_01", "LinearRegression", {}, *lin_cv, val_rmse_of(lin_pipe), lin_pipe, "drop=first encoding")

knn_gs = GridSearchCV(make_pipeline(KNeighborsRegressor(), freq, linear=True),
                      {"model__n_neighbors": list(range(3, 32, 2))}, cv=kf, scoring=SCORING).fit(train, y_train)
knn_tab = pd.DataFrame({"k": [p["model__n_neighbors"] for p in knn_gs.cv_results_["params"]],
                        "mean_cv_rmse": -knn_gs.cv_results_["mean_test_score"]})
log_search("knn_01", "KNeighborsRegressor", knn_gs, "k chosen by 5-fold CV")
section("Task 3: linear regression and k-nearest neighbours",
        f"Linear design matrix check: rank {rank} for {Xd.shape[1] + 1} columns (intercept included), "
        f"so it has full column rank.\n\nThree largest linear coefficients (features are standardised, "
        f"the last column converts them to minutes):\n\n{md_table(lin_top)}\n\n"
        f"Mean 5-fold CV RMSE for each k:\n\n{md_table(knn_tab)}\n\n"
        f"Chosen k = {knn_gs.best_params_['model__n_neighbors']}.")

# ---------------------------------------------------------------- task 4: regularisation
reg_rows, reg_text, lasso_zero = [], "", None
for name, est, grid in [
        ("Ridge", Ridge(), {"model__alpha": np.logspace(-3, 3, 10)}),
        ("Lasso", Lasso(max_iter=50000), {"model__alpha": np.logspace(-4, 1, 10)}),
        ("ElasticNet", ElasticNet(max_iter=50000),
         {"model__alpha": np.logspace(-4, 1, 10), "model__l1_ratio": [0.2, 0.5, 0.8, 0.95]})]:
    gs = GridSearchCV(make_pipeline(est, freq, linear=True), grid, cv=kf, scoring=SCORING).fit(train, y_train)
    log_search(f"{name.lower()}_01", name, gs, "exhaustive grid search, 10 log-spaced penalties")
    reg_rows.append({"model": name, "best_params": json.dumps(clean_params(gs.best_params_), default=str),
                     "cv_rmse": -gs.best_score_, "n_grid_points": len(gs.cv_results_["params"])})
    if name == "Ridge":
        ridge_tab = pd.DataFrame({"alpha": [p["model__alpha"] for p in gs.cv_results_["params"]],
                                  "mean_cv_rmse": -gs.cv_results_["mean_test_score"]})
    if name == "Lasso":
        lasso_tab = pd.DataFrame({"alpha": [p["model__alpha"] for p in gs.cv_results_["params"]],
                                  "mean_cv_rmse": -gs.cv_results_["mean_test_score"]})
        lc = gs.best_estimator_.named_steps["model"].coef_
        lnames = gs.best_estimator_.named_steps["prep"].get_feature_names_out()
        lasso_zero = [str(n) for n, c in zip(lnames, lc) if c == 0.0]
section("Task 4: regularisation (grid search over log-spaced penalties)",
        f"{md_table(pd.DataFrame(reg_rows))}\n\nRidge grid:\n\n{md_table(ridge_tab)}\n\nLasso grid:\n\n"
        f"{md_table(lasso_tab)}\n\nLasso sets **{len(lasso_zero)}** coefficients exactly to zero at its "
        f"chosen penalty: {', '.join(lasso_zero) if lasso_zero else 'none'}.")
print("lasso zero coefficients:", len(lasso_zero))

# ---------------------------------------------------------------- task 5: tree ensembles
rf_pipe = make_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=10, oob_score=True,
                                              n_jobs=-1, random_state=SEED), freq, linear=False)
rf80 = clone(rf_pipe).fit(tr80, y80)
rf = rf80.named_steps["model"]
Xtr80, Xval = rf80[:-1].transform(tr80), rf80[:-1].transform(val20)
rf_val_pred = rf80.predict(val20)
rf_names = rf80.named_steps["prep"].get_feature_names_out()
imp = pd.DataFrame({"feature": rf_names, "impurity_importance": rf.feature_importances_}) \
    .sort_values("impurity_importance", ascending=False).head(5)
perm = permutation_importance(rf, Xval, yval, n_repeats=5, random_state=SEED, n_jobs=-1)
perm_tab = pd.DataFrame({"feature": rf_names, "permutation_importance": perm.importances_mean}) \
    .sort_values("permutation_importance", ascending=False).head(5)
rf_tab = pd.DataFrame([
    ("out-of-bag R2 (fit on the 80% part)", rf.oob_score_),
    ("R2 on the 20% ETA validation split", r2_score(yval, rf_val_pred)),
    ("R2 on the test set (reporting figure only)", r2_score(y_test, rf80.predict(test)))],
    columns=["measure", "value"])
cvm, cvs = cv_of(rf_pipe)
log_run("rf_01", "RandomForestRegressor", {"n_estimators": 200, "min_samples_leaf": 10}, cvm, cvs,
        rmse(yval, rf_val_pred), rf_pipe, "OOB R2 on the 80% part")

xgb_es = XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4, subsample=0.8,
                      colsample_bytree=0.8, early_stopping_rounds=30, eval_metric="rmse",
                      random_state=SEED, n_jobs=2)
xgb_es.fit(Xtr80, y80, eval_set=[(Xval, yval)], verbose=False)     # early stopping ONLY here, not in CV
best_it = int(xgb_es.best_iteration)
xgb_fixed = make_pipeline(XGBRegressor(n_estimators=best_it + 1, learning_rate=0.05, max_depth=4,
                                       subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=2),
                          freq, linear=False)
cvm, cvs = cv_of(xgb_fixed)
log_run("xgb_es_01", "XGBRegressor", {"n_estimators": best_it + 1, "learning_rate": 0.05, "max_depth": 4,
                                      "subsample": 0.8, "colsample_bytree": 0.8},
        cvm, cvs, val_rmse_of(xgb_fixed), xgb_fixed, f"n_estimators from early stopping (best iteration {best_it})")
section("Task 5: tree ensembles",
        f"Random forest (200 trees, min_samples_leaf 10) fitted on the 80% part of the training set:\n\n"
        f"{md_table(rf_tab)}\n\nTop five features, impurity-based importance:\n\n{md_table(imp)}\n\n"
        f"Top five features, permutation importance on the ETA validation split:\n\n{md_table(perm_tab)}\n\n"
        f"XGBoost with early stopping on the same validation split (patience 30): best iteration "
        f"**{best_it}**, validation RMSE {rmse(yval, xgb_es.predict(Xval)):.4f}.")
print("xgboost best iteration:", best_it)

# ---------------------------------------------------------------- task 6: randomised search + log
xgb_pipe = make_pipeline(XGBRegressor(random_state=SEED, n_jobs=2), freq, linear=False)
dist = {"model__n_estimators": randint(100, 600), "model__max_depth": randint(3, 8),
        "model__learning_rate": loguniform(0.02, 0.3), "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4), "model__min_child_weight": randint(1, 11),
        "model__reg_lambda": loguniform(0.1, 10)}
rs = RandomizedSearchCV(xgb_pipe, dist, n_iter=20, cv=kf, scoring=SCORING, random_state=SEED).fit(train, y_train)
for i, params in enumerate(rs.cv_results_["params"]):
    pipe_i = clone(xgb_pipe).set_params(**params)
    log_run(f"xgb_rs_{i + 1:02d}", "XGBRegressor", params, -rs.cv_results_["mean_test_score"][i],
            rs.cv_results_["std_test_score"][i], val_rmse_of(pipe_i), pipe_i, "randomised search config")

best = min(LOG, key=lambda r: r["cv_rmse_mean"])           # chosen on CV only, never on test
final_pipe = clone(PIPES[best["run_id"]]).fit(train, y_train)
pred = final_pipe.predict(test)
t_rmse, t_mae, t_r2 = rmse(y_test, pred), mean_absolute_error(y_test, pred), r2_score(y_test, pred)
LOG.append({**best, "run_id": "FINAL", "test_rmse": round(t_rmse, 4), "test_mae": round(t_mae, 4),
            "test_r2": round(t_r2, 4), "notes": f"chosen by lowest CV RMSE: {best['run_id']}"})
log_df = pd.DataFrame(LOG)
log_df.to_csv("experiments/experiment_log.csv", index=False)
assert len(log_df) >= 12 and (log_df.test_rmse.astype(str) != "").sum() == 1
assert log_df.data_version.nunique() == 1 and not log_df.params_json.str.contains("early_stopping").any()
reduction = 100 * (1 - t_rmse / base_rmse)
view = log_df[log_df.run_id != "FINAL"][["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]].sort_values("cv_rmse_mean").head(12)
section("Task 6: validation protocol, tuning and experiment tracking",
        f"Protocol: 5-fold CV (shuffled, seed 42) on the training set for every run; one 80/20 ETA validation "
        f"split (seed 42) for every val_rmse; the test set is used once, for the single chosen model. "
        f"Exhaustive grid search: Ridge, Lasso, ElasticNet, kNN. Randomised search (20 configurations): XGBoost. "
        f"`data_version` (SHA-256 of data/train.csv): `{DATA_VERSION}`. The log has {len(log_df)} rows.\n\n"
        f"Twelve best runs by CV RMSE:\n\n{md_table(view)}\n\n"
        f"Chosen model: `{best['run_id']}` ({best['model']}), params {best['params_json']}.\n\n"
        f"FINAL test RMSE **{t_rmse:.3f}**, MAE {t_mae:.3f}, R2 {t_r2:.4f}. Baseline RMSE {base_rmse:.3f}; "
        f"reduction **{reduction:.1f}%**; target of 30% "
        f"{'MET' if reduction >= 30 else 'NOT MET'}.")
print(f"FINAL ({best['run_id']}): test RMSE {t_rmse:.3f} MAE {t_mae:.3f} R2 {t_r2:.4f}; reduction {reduction:.1f}%")

# ---------------------------------------------------------------- task 7: residual and segment analysis
res = y_test.to_numpy() - pred
d = test["distance_km"]
band = np.select([d.isna(), d <= DIST_CUTS[0], d <= DIST_CUTS[1]],
                 ["distance missing", f"short (<= {DIST_CUTS[0]:g} km)", f"medium ({DIST_CUTS[0]:g}-{DIST_CUTS[1]:g} km)"],
                 default=f"long (> {DIST_CUTS[1]:g} km)")


def seg_table(keys, label):
    df = pd.DataFrame({label: keys, "res": res})
    g = df.groupby(label)["res"]
    return pd.DataFrame({"orders": g.size(), "rmse": g.apply(lambda r: float(np.sqrt((r ** 2).mean()))),
                         "residual_std": g.std()}).reset_index()


city_tab, band_tab = seg_table(test["city"].to_numpy(), "city"), seg_table(band, "distance_band")
std_by = {b.split(" ")[0]: float(s) for b, s in zip(band_tab["distance_band"], band_tab["residual_std"])
          if b.startswith(("short", "medium", "long"))}
widening = std_by["short"] < std_by["medium"] < std_by["long"]
section("Task 7: residual and segment analysis (test set)",
        f"Residual (actual minus predicted): mean {res.mean():.3f} min, standard deviation {res.std():.3f} min. "
        f"Orders with missing distance_km in the test set: {int(d.isna().sum())}.\n\nBy city:\n\n{md_table(city_tab)}\n\n"
        f"By distance band (cut points {DIST_CUTS[0]:g} km and {DIST_CUTS[1]:g} km; the 'distance missing' "
        f"row is outside the bands):\n\n{md_table(band_tab)}\n\n"
        f"Residual spread widens with distance across short, medium and long: **{widening}**.")
print("residual std by band:", {k: round(v, 3) for k, v in std_by.items()}, "widening:", widening)

# ---------------------------------------------------------------- task 8: artefact
path = "models/eta_pipeline.joblib"
joblib.dump(final_pipe, path, compress=3)
size_mb = os.path.getsize(path) / 1e6
assert size_mb < 25, size_mb
sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
loaded = joblib.load(path)
five = loaded.predict(test.head(5))
assert np.allclose(five, final_pipe.predict(test.head(5)))
section("Task 8: saved artefact",
        f"`{path}`: {size_mb:.2f} MB, SHA-256 `{sha}`. Reloaded and used to predict the first five test rows: "
        f"{np.round(five, 2).tolist()}. Warning: a joblib/pickle file can run arbitrary code when loaded, so a "
        f"model file must never be loaded from an untrusted source.")
print(f"saved {path}: {size_mb:.2f} MB sha256 {sha[:16]}...")

write_report("reports/partB_eta_model.md", "".join(OUT))
print("report written: reports/partB_eta_model.md")