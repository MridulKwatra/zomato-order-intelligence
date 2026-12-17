"""Release gates. Run: PYTHONPATH=. python mlops/pipeline_gates.py [--train PATH] [--constant-feature COLUMN]
Exit status 0 if every gate passes, 1 otherwise."""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

from src.report_sections import update_block

# Expected width of the model matrix: 14 numeric features + weather 3 + payment_mode 4 + city 5 + cuisine 6 + dist_band 4 = 36;
# the linear (drop-first) ETA pipeline has one column fewer per categorical feature: 36 - 5 = 31.
EXPECTED_FEATURES = {"eta": 31, "cancel": 36}
# The minority-class share threshold is configurable because a naturally rare event (cancellations here are about 6.5 percent)
# can be legitimately below a fixed share, so it is relaxed deliberately for such a target rather than silently ignored.
MIN_MINORITY_SHARE = 0.05
ETA_MIN_REDUCTION, PR_AUC_MIN_LIFT = 0.30, 2.0


def data_quality_gate(train, eta, cancel, min_minority):
    reasons = []
    for name, pipe in (("eta", eta), ("cancel", cancel)):
        X = pipe[:-1].transform(train)
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        names = list(pipe.named_steps["prep"].get_feature_names_out())
        if np.isnan(X).any():
            reasons.append(f"{name}: {int(np.isnan(X).sum())} missing values remain after the pipeline's imputation")
        if X.shape[1] != EXPECTED_FEATURES[name]:
            reasons.append(f"{name}: {X.shape[1]} features, expected exactly {EXPECTED_FEATURES[name]}")
        const = [n for n, c in zip(names, X.T) if np.ptp(c) == 0]
        if const:
            reasons.append(f"{name}: constant feature(s) {const}")
    y = train["cancelled"]
    if not set(y.unique()) <= {0, 1}:
        reasons.append(f"cancelled is not binary: {sorted(y.unique())[:5]}")
    share = float(min(y.mean(), 1 - y.mean()))
    if share < min_minority:
        reasons.append(f"minority-class share {share:.3f} is below {min_minority}")
    return reasons, {"rows": len(train), "minority_share": round(share, 4)}


def model_gate(test, train_mean_target, eta, cancel):
    reasons, info = [], {}
    y = test["delivery_time_min"]
    base = float(np.sqrt(mean_squared_error(y, np.full(len(test), train_mean_target))))
    rmse = float(np.sqrt(mean_squared_error(y, eta.predict(test))))
    info["eta_rmse"], info["baseline_rmse"], info["reduction"] = round(rmse, 3), round(base, 3), round(1 - rmse / base, 4)
    if rmse > (1 - ETA_MIN_REDUCTION) * base:
        reasons.append(f"ETA RMSE {rmse:.3f} is not at least {ETA_MIN_REDUCTION:.0%} below the baseline {base:.3f}")
    p = cancel.predict_proba(test)[:, 1]
    if np.isnan(p).any():
        reasons.append("cancel-risk probabilities contain NaN")
    else:
        pr, rate = float(average_precision_score(test["cancelled"], p)), float(test["cancelled"].mean())
        info["pr_auc"], info["positive_rate"] = round(pr, 4), round(rate, 4)
        if pr < PR_AUC_MIN_LIFT * rate:
            reasons.append(f"cancel-risk PR-AUC {pr:.4f} is below {PR_AUC_MIN_LIFT}x the positive rate {rate:.4f}")
    return reasons, info


def output_gate(test, eta, cancel, threshold):
    reasons = []
    pred = eta.predict(test)
    if not (pred > 0).all():
        reasons.append(f"{int((pred <= 0).sum())} ETA predictions are not positive (minimum {pred.min():.2f})")
    labels = (cancel.predict_proba(test)[:, 1] >= threshold).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        reasons.append("cancel-risk labels contain values other than 0 and 1")
    return reasons, {"min_eta": round(float(pred.min()), 2), "label_values": sorted(int(v) for v in np.unique(labels))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--constant-feature", help="demo: set this column of the training data to a constant")
    ap.add_argument("--min-minority", type=float, default=MIN_MINORITY_SHARE)
    ap.add_argument("--log-key", default=None, help="write the result into docs/verification_log.md under this key")
    a = ap.parse_args()
    train, test = pd.read_csv(a.train), pd.read_csv(a.test)
    if a.constant_feature:
        train[a.constant_feature] = train[a.constant_feature].median()
        print(f"[demo] column '{a.constant_feature}' of the training data set to a constant")
    eta, cancel = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
    thr = json.load(open("models/cancel_threshold.json"))["threshold"]
    out, failed = [], False
    for name, fn in (("data-quality gate", lambda: data_quality_gate(train, eta, cancel, a.min_minority)),
                     ("model gate", lambda: model_gate(test, pd.read_csv("data/train.csv")["delivery_time_min"].mean(), eta, cancel)),
                     ("output gate", lambda: output_gate(test, eta, cancel, thr))):
        reasons, info = fn()
        status = "FAIL" if reasons else "PASS"
        failed |= bool(reasons)
        out.append(f"{name}: {status} {json.dumps(info)}")
        out += [f"    reason: {r}" for r in reasons]
    out.append("RESULT: " + ("FAILED" if failed else "ALL GATES PASSED") + f" (exit status {1 if failed else 0})")
    print("\n".join(out))
    if a.log_key:
        cmd = "PYTHONPATH=. python mlops/pipeline_gates.py" + (f" --constant-feature {a.constant_feature}" if a.constant_feature else "")
        update_block("docs/verification_log.md", a.log_key,
                     f"## Release gates: {'deliberately failing run' if a.constant_feature else 'passing run'}\n\nCommand: `{cmd}`\n\n```\n" + "\n".join(out) + "\n```",
                     "# Verification log")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
