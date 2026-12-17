"""Part E task 5: drift of the test set and of a deliberately shifted test set against the training reference.
Run: PYTHONPATH=. python scripts/partE_drift.py"""
import numpy as np
import pandas as pd

from mlops.drift import drift_table, make_shifted
from src.report_sections import update_section
from src.reporting import md_table

np.random.seed(42)
REPORT, TITLE = "reports/partE_serving_and_responsible_ai.md", "# Part E: serving, MLOps, monitoring and responsible AI"
ref, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
shifted, have, target = make_shifted(test)
print(f"reference: {len(ref)} rows, missing weather {int(ref.weather.isna().sum())}; test: {len(test)} rows, missing weather {int(test.weather.isna().sum())}")
print(f"heavy_rain in test: {have} of {len(test)}; relabelled {target - have} rows to reach {target} ({target / len(test):.1%})")

a, b = drift_table(ref, test), drift_table(ref, shifted)
for name, t in (("(a) test vs training reference", a), ("(b) shifted test vs training reference", b)):
    print(name); print(t.round(4).to_string(index=False))
dist_a = float(a.loc[a.feature.str.startswith("distance_km"), "PSI"].iloc[0])
dist_b = float(b.loc[b.feature.str.startswith("distance_km"), "PSI"].iloc[0])
max_a = float(a["PSI"].max())
ok = dist_b > 0.2 and max_a <= 0.2
print(f"acceptance: shifted distance_km PSI {dist_b:.3f} > 0.2: {dist_b > 0.2}; largest PSI in the unshifted comparison {max_a:.3f} <= 0.2: {max_a <= 0.2}")

body = f"""## Task 5: drift detection

Reference: `data/train.csv` ({len(ref)} rows; {int(ref.weather.isna().sum())} with missing weather). Compared with (a) `data/test.csv` ({len(test)} rows; {int(test.weather.isna().sum())} with missing weather) and (b) a shifted copy of the test set. Six numeric inputs are monitored whether or not they are model features (`prep_time_min` is excluded from the models because it is unknown at order time, so it is marked "not a model feature"); missing values are ignored. Numeric PSI uses 10 bins with the reference quantiles as edges (duplicate edges dropped, so the bin count is reported; the outer bins are open-ended so shifted values still count; 1e-4 added to empty bins); PSI = sum of (actual share - expected share) x ln(actual share / expected share). Weather PSI is over clear, rain, heavy_rain and missing. Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift.

Shifted copy: distance_km + 4, and rows of every other weather value (missing included) relabelled heavy_rain, chosen at random with seed 42, until heavy_rain is exactly 25 percent of the rows: {have} of {len(test)} rows were heavy_rain, so {target - have} rows were relabelled to reach {target}.

**(a) Test set against the training reference**

{md_table(a)}

**(b) Shifted test set against the training reference**

{md_table(b)}

Acceptance check: the shifted distance_km PSI is {dist_b:.3f} ({'above' if dist_b > 0.2 else 'NOT above'} 0.2) and the largest PSI in the unshifted comparison is {max_a:.3f} ({'not above' if max_a <= 0.2 else 'ABOVE'} 0.2)."""
update_section(REPORT, "drift", body, TITLE)
print("report section written: drift"); print("ACCEPTANCE OK" if ok else "ACCEPTANCE FAILED")
