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
with open("reports/partA_data_audit.md", "w") as f:
    f.write("# Part A: data audit\n\n## Cleaning log\n\n" + md_table(log) + "\n")
print(md_table(log))