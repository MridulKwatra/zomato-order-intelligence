import os
import numpy as np
import pandas as pd
from scipy import stats
from src.cleaning import load_raw, clean_orders, CITIES
from src.reporting import md_table

np.random.seed(42)
os.makedirs("reports", exist_ok=True)
SEC = []


def section(title, body):
    SEC.append(f"\n## {title}\n\n{body}\n")


# training data only from here on (the test files are never read)
train = pd.read_csv("data/train_imputed.csv", parse_dates=["order_ts"])
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns=["city"])

# ---------- Task 5: merge with named indicators ----------
m = train.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (m["_merge_restaurant"] != "left_only").all()
assert (m["_merge_customer"] != "left_only").all()

m["over60"] = m["delivery_time_min"] > 60
tab_a = (m.groupby(["city", "weather"])
          .agg(mean_delivery=("delivery_time_min", "mean"),
               orders=("order_id", "count"),
               cancel_rate=("cancelled", "mean")).reset_index())
tab_b = (m.groupby("city")["over60"].mean() * 100).rename("pct_over_60").reset_index()
section("Task 5: merge and group tables",
        "Merge check: no row is left_only in either indicator.\n\n"
        + md_table(tab_a) + "\n\n" + md_table(tab_b))

# ---------- Task 6: NumPy version, no loops over rows ----------
dt = m["delivery_time_min"].to_numpy(float)
city = m["city"].to_numpy().astype(str)
weather = m["weather"].to_numpy().astype(str)
cities = np.array(sorted(np.unique(city)))
weathers = np.array(["clear", "rain", "heavy_rain"])

cmask = city[None, :] == cities[:, None]                    # 5 x n
wmask = weather[None, :] == weathers[:, None]               # 3 x n
pct = ((cmask & (dt > 60)[None, :]).sum(axis=1) / cmask.sum(axis=1)) * 100
cell = cmask[:, None, :] & wmask[None, :, :]                # 5 x 3 x n
mat = (cell * dt).sum(axis=2) / cell.sum(axis=2)

pd_pct = tab_b.set_index("city").loc[cities, "pct_over_60"].to_numpy()
pd_mat = (tab_a.pivot(index="city", columns="weather", values="mean_delivery")
          .loc[cities, weathers].to_numpy())
d1, d2 = np.abs(pct - pd_pct).max(), np.abs(mat - pd_mat).max()
assert d1 < 1e-6 and d2 < 1e-6
print("max abs diff (percentage, matrix):", d1, d2)
section("Task 6: NumPy check",
        f"Maximum absolute difference to the pandas tables: percentage {d1:.2e}, "
        f"5x3 matrix {d2:.2e} (both below 1e-6).\n\n"
        + md_table(pd.DataFrame(mat, index=cities, columns=weathers).round(3).reset_index()
                   .rename(columns={"index": "city"})))

# ---------- Task 7: exploratory analysis ----------
skew_tab = pd.DataFrame({
    "variable": ["delivery_time_min", "order_value_inr"],
    "skew_raw": [stats.skew(m[c]) for c in ["delivery_time_min", "order_value_inr"]],
    "skew_log1p": [stats.skew(np.log1p(m[c])) for c in ["delivery_time_min", "order_value_inr"]],
})
num = m.select_dtypes("number").drop(columns=[
    "order_id", "customer_id", "restaurant_id", "cancelled", "refund_issued",
    "is_value_outlier", "delivery_time_min"])
corr = num.corrwith(m["delivery_time_min"]).sort_values(key=abs, ascending=False)
top3 = corr.head(3).rename("pearson_r").reset_index().rename(columns={"index": "feature"})

# data-quality counts describe defects of the raw file (cleaning is not learned from data)
raw = load_raw()
rd = raw.drop_duplicates()
clean, _ = clean_orders(raw)
start, end = pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59")
inconsistent = (rd["order_ts"].astype(str).str.contains("/")
                | ~rd["city"].astype(str).isin(CITIES)
                | rd["order_value_inr"].astype(str).str.contains("INR"))
dq = pd.DataFrame([
    ("accuracy", "items = 0 or distance_km < 0",
     int(((rd["items"] == 0) | (rd["distance_km"] < 0)).sum()), "step 4"),
    ("completeness", "empty distance/prep/load cells plus text NA in weather",
     int(rd[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum()
         + (rd["weather"] == "NA").sum()), "step 2 (NA to missing); imputed later"),
    ("consistency", "day-first dates, city spelling or case, value stored as text",
     int(inconsistent.sum()), "steps 2 and 3"),
    ("timeliness", "timestamp outside 2026-01-01 to 2026-04-30",
     int(((clean["order_ts"] < start) | (clean["order_ts"] > end)).sum()), "none needed"),
], columns=["dimension", "defect", "rows_affected", "fixed_by"])
section("Task 7: exploratory analysis (training set)",
        md_table(skew_tab) + "\n\nTop three features correlated with delivery_time_min:\n\n"
        + md_table(top3) + "\n\nData-quality table:\n\n" + md_table(dq))

# ---------- Task 8: hypothesis tests ----------
A = 0.05
clear = train.loc[train.weather == "clear", "delivery_time_min"]
rain = train.loc[train.weather == "rain", "delivery_time_min"]
sh_c = stats.shapiro(clear.sample(500, random_state=42))
sh_r = stats.shapiro(rain.sample(500, random_state=42))
normal = sh_c.pvalue > A and sh_r.pvalue > A


def verdict(p, claim):
    return (f"Reject H0: there is evidence that {claim}." if p < A
            else f"Fail to reject H0: no evidence that {claim}.")


rows = []
if normal:
    r = stats.ttest_ind(clear, rain, equal_var=False)
    name = "Welch two-sample t-test (clear vs rain)"
else:
    r = stats.mannwhitneyu(clear, rain, alternative="two-sided")
    name = "Mann-Whitney U (clear vs rain)"
rows.append((name, "mean delivery time is equal for clear and rain",
             "mean delivery time differs", f"{r.statistic:.3f}", f"{r.pvalue:.3e}", A,
             verdict(r.pvalue, "rain changes delivery time")))

groups = [g.to_numpy() for _, g in train.groupby("city")["delivery_time_min"]]
if normal:
    r2 = stats.f_oneway(*groups); name2 = "One-way ANOVA (five cities)"
else:
    r2 = stats.kruskal(*groups); name2 = "Kruskal-Wallis (five cities)"
rows.append((name2, "delivery time is the same in all five cities",
             "at least one city differs", f"{r2.statistic:.3f}", f"{r2.pvalue:.3e}", A,
             verdict(r2.pvalue, "cities differ in delivery time")))

obs = pd.crosstab(train["payment_mode"], train["cancelled"])
chi2, p3, dof, exp = stats.chi2_contingency(obs)
rows.append(("Chi-square independence (payment_mode x cancelled)",
             "payment_mode and cancelled are independent", "they are associated",
             f"{chi2:.3f} (dof {dof})", f"{p3:.3e}", A,
             verdict(p3, "cancellation depends on payment mode")))

x = train["delivery_time_min"]
mean, s, n = x.mean(), x.std(ddof=1), len(x)
half = 1.96 * s / np.sqrt(n)
tests = pd.DataFrame(rows, columns=["test", "H0", "H1", "statistic", "p_value",
                                    "alpha", "decision"])
exp_df = pd.DataFrame(exp, index=obs.index, columns=obs.columns).round(1)
section("Task 8: hypothesis tests (imputed training set)",
        f"Shapiro-Wilk on 500-row samples: clear W={sh_c.statistic:.4f} (p={sh_c.pvalue:.3e}), "
        f"rain W={sh_r.statistic:.4f} (p={sh_r.pvalue:.3e}). Both normal: {normal}. "
        "The group comparisons use all clear and rain rows; the samples are for normality only.\n\n"
        + md_table(tests)
        + "\n\nObserved frequencies:\n\n" + md_table(obs.reset_index())
        + "\n\nExpected frequencies:\n\n" + md_table(exp_df.reset_index())
        + f"\n\n95% CI of mean delivery time: {mean:.3f} +/- {half:.3f} = "
          f"[{mean - half:.3f}, {mean + half:.3f}] (n={n}, s={s:.3f}).\n")

# idempotent write: keep the first-script content, replace anything from Task 5 on
path = "reports/partA_data_audit.md"
head = open(path).read().split("\n## Task 5")[0]
open(path, "w").write(head + "".join(SEC))
print(md_table(tests))
print("CI:", round(mean - half, 3), round(mean + half, 3))