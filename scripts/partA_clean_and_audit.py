import os
import numpy as np
from src.cleaning import (load_raw, clean_orders, check_clean, split_orders,
                          flag_outliers, impute_train_test, MISS_COLS)

np.random.seed(42)

raw = load_raw()
clean, log = clean_orders(raw)
check_clean(clean)
print("cleaned rows:", len(clean))          # expect 11960

train, test = split_orders(clean)           # split BEFORE any statistics
train, test, (lo, hi) = flag_outliers(train, test)
print("outlier fences:", round(lo, 1), round(hi, 1))
print("outliers train/test:", train.is_value_outlier.sum(), test.is_value_outlier.sum())
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
log.append({"step": "5. split + outlier flag (train only)", "rows": len(train),
            "missing_cells": int(train[MISS_COLS].isna().sum().sum())})

train_i, test_i = impute_train_test(train, test)
train_i.to_csv("data/train_imputed.csv", index=False)
test_i.to_csv("data/test_imputed.csv", index=False)
log.append({"step": "6. imputation (train medians/mode)", "rows": len(train_i),
            "missing_cells": 0})

def md_table(rows):
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out)

os.makedirs("reports", exist_ok=True)
medians = {c: float(train[c].median()) for c in ["distance_km", "prep_time_min", "rider_load"]}
mode_w = train["weather"].mode()[0]
extra = f"""
## Outlier flags and imputation (training-set statistics only)

Cleaned row count: {len(clean)}. The split ({len(train)} train, {len(test)} test, stratified on cancelled, seed 42) was made before any statistic was computed.

IQR fences for order_value_inr, learned on the training set only: lower {lo:.1f}, upper {hi:.1f}.

| set | rows flagged is_value_outlier |
|---|---|
| train | {int(train.is_value_outlier.sum())} |
| test | {int(test.is_value_outlier.sum())} |

Flagged rows are kept, not removed or capped. Imputation values from the training set: medians {medians}, weather mode "{mode_w}". After imputation both sets have zero missing values. The test files were never used to compute a fence, median, mode, skewness or test statistic.
"""
os.makedirs("reports", exist_ok=True)
with open("reports/partA_data_audit.md", "w") as f:
    f.write("# Part A: data audit\n\n## Cleaning log\n\n" + md_table(log) + "\n" + extra)
print(md_table(log))