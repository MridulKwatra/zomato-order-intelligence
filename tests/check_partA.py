import os
import pandas as pd

results = []


def check(cond, msg):
    print(("PASS  " if cond else "FAIL  ") + msg)
    results.append(bool(cond))


files = ["data/orders.csv", "data/train.csv", "data/test.csv",
         "data/train_imputed.csv", "data/test_imputed.csv",
         "reports/partA_data_audit.md", "src/cleaning.py", "src/reporting.py",
         "scripts/partA_clean_and_audit.py", "scripts/partA_explore_and_tests.py"]
for f in files:
    check(os.path.exists(f), f"exists: {f}")

M = ["distance_km", "prep_time_min", "rider_load", "weather"]
tr, te = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
tri, tei = pd.read_csv("data/train_imputed.csv"), pd.read_csv("data/test_imputed.csv")

check(len(tr) == 9568 and len(tri) == 9568, "train has 9568 rows (both versions)")
check(len(te) == 2392 and len(tei) == 2392, "test has 2392 rows (both versions)")
check(len(tr) + len(te) == 11960, "train + test = 11960 cleaned rows")
check(tr.order_id.is_unique and te.order_id.is_unique, "order_id unique in each set")
check(set(tr.order_id).isdisjoint(te.order_id), "no order appears in both sets")
check("is_value_outlier" in tr.columns and "is_value_outlier" in te.columns,
      "is_value_outlier column present in both")
check(int(tr.is_value_outlier.sum()) == 124 and int(te.is_value_outlier.sum()) == 30,
      "outlier flags: 124 train, 30 test")
check(int(tr[M].isna().sum().sum()) == 1148, "train.csv keeps 1148 missing cells")
check(int(tri[M].isna().sum().sum()) == 0 and int(tei[M].isna().sum().sum()) == 0,
      "imputed files have zero missing cells")
check(abs(tr.cancelled.mean() - te.cancelled.mean()) < 0.002,
      f"stratified: cancel rate train {tr.cancelled.mean():.4f}, test {te.cancelled.mean():.4f}")

med = tr["distance_km"].median()
mask = te["distance_km"].isna()
check((tei.loc[mask, "distance_km"] == med).all(),
      f"test distance gaps filled with the TRAIN median ({med})")

txt = open("reports/partA_data_audit.md", encoding="utf-8").read()
check(txt.count("Outlier flags and imputation") == 1, "outlier section appears exactly once")
check(txt.count("## Cleaning log") == 1, "cleaning log appears exactly once")
for s in ["| raw | 12400 | 1245 |", "| 1. remove duplicates | 12000 | 1200 |",
          "| 2. standardise strings | 12000 | 1440 |",
          "| 4. remove impossible values | 11960 | 1437 |",
          "-589.0", "2059.0", "| train | 124 |", "| test | 30 |",
          "## Task 5", "## Task 6", "## Task 7", "## Task 8", "53.625"]:
    check(s in txt, f"report contains: {s}")

print("\nALL CHECKS PASSED" if all(results) else f"\n{results.count(False)} CHECK(S) FAILED")