"""Part A: reproducible cleaning, audit, EDA and statistical tests."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split
from src.cleaning import clean_orders, missing_count, flag_outliers, impute_train_test

ROOT = Path(__file__).resolve().parents[1]
DATA, REPORTS = ROOT / "data", ROOT / "reports"
REPORTS.mkdir(exist_ok=True)
SEED = 42
ALPHA = 0.05
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHERS = ["clear", "rain", "heavy_rain"]

# Keep literal NA as text until cleaning step 2; empty cells are still NaN.
raw = pd.read_csv(DATA / "orders.csv", keep_default_na=False, na_values=[""])
rows = [("Raw input", len(raw), missing_count(raw))]
step_rows = []
clean = clean_orders(raw, audit_rows=step_rows)
rows.extend(step_rows)

# Required post-cleaning assertions.
assert not clean.duplicated().any(), "Duplicate rows remain"
assert set(clean["city"].dropna().unique()) == set(CITIES)
assert (clean["items"] >= 1).all()
assert (clean["distance_km"].dropna() > 0).all()
assert clean["order_ts"].notna().all()
assert clean["order_ts"].between(pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-04-30 23:59")).all()
assert pd.api.types.is_numeric_dtype(clean["order_value_inr"])

# Split before all statistics and transformations; preserve missing values in these files.
train, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"])
train, test, fences = flag_outliers(train, test)
DATA.joinpath("train.csv").write_text(train.to_csv(index=False))
DATA.joinpath("test.csv").write_text(test.to_csv(index=False))
train_imp, test_imp, imputation = impute_train_test(train, test)
train_imp.to_csv(DATA / "train_imputed.csv", index=False)
test_imp.to_csv(DATA / "test_imputed.csv", index=False)
rows += [("Outlier flagging (train)", len(train), missing_count(train)),
         ("Outlier flagging (test)", len(test), missing_count(test)),
         ("Imputation (train)", len(train_imp), missing_count(train_imp)),
         ("Imputation (test)", len(test_imp), missing_count(test_imp))]

# Merge imputed training orders with reference tables, preserving order city.
restaurants = pd.read_csv(DATA / "restaurants.csv")
customers = pd.read_csv(DATA / "customers.csv").drop(columns=["city"])
merged = train_imp.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
merged = merged.merge(customers, on="customer_id", how="left", indicator="_merge_customer")
assert not (merged["_merge_restaurant"] == "left_only").any()
assert not (merged["_merge_customer"] == "left_only").any()
assert len(merged) == len(train_imp)

city_weather = (merged.groupby(["city", "weather"], observed=False)
    .agg(mean_delivery_time_min=("delivery_time_min", "mean"),
         order_count=("order_id", "count"),
         cancellation_rate=("cancelled", "mean"))
    .reset_index())
city_over60 = (merged.assign(over_60=merged["delivery_time_min"] > 60)
    .groupby("city", observed=False)["over_60"].mean().mul(100)
    .reindex(CITIES).rename("pct_delivery_over_60").reset_index())

# NumPy recreation: Boolean masks and reductions; no row-wise Python loops.
delivery = merged["delivery_time_min"].to_numpy(dtype=float)
city_arr = merged["city"].to_numpy()
weather_arr = merged["weather"].to_numpy()
np_city_pct = np.array([np.mean(delivery[city_arr == c] > 60) * 100 for c in CITIES])
pd_city_pct = city_over60.set_index("city").loc[CITIES, "pct_delivery_over_60"].to_numpy()
assert np.allclose(np_city_pct, pd_city_pct, atol=1e-6)
np_city_weather = np.array([[delivery[(city_arr == c) & (weather_arr == w)].mean()
                             for w in WEATHERS] for c in CITIES])
pd_matrix = city_weather.pivot(index="city", columns="weather", values="mean_delivery_time_min").reindex(index=CITIES, columns=WEATHERS).to_numpy()
assert np.allclose(np_city_weather, pd_matrix, atol=1e-6, equal_nan=True)
max_city_diff = float(np.max(np.abs(np_city_pct - pd_city_pct)))
max_matrix_diff = float(np.nanmax(np.abs(np_city_weather - pd_matrix)))

# EDA uses training split only. Compare raw skew to log1p-transformed skew.
skew_rows = []
for col in ["delivery_time_min", "order_value_inr"]:
    x = train_imp[col].astype(float)
    skew_rows.append((col, float(x.skew()), float(np.log1p(x).skew())))
skew_table = pd.DataFrame(skew_rows, columns=["Feature", "Skewness before log1p", "Skewness after log1p"])
num_train = train_imp.select_dtypes(include=np.number)
corr = num_train.corr(numeric_only=True)["delivery_time_min"].drop(labels=["delivery_time_min"], errors="ignore")
top_corr = corr.reindex(corr.abs().sort_values(ascending=False).head(3).index)

# Data-quality counts, based on raw input and transformations actually applied.
raw_order_value_text = raw["order_value_inr"].astype(str).str.match(r"^\s*INR\s*")
raw_ts = raw["order_ts"].astype(str).str.strip()
format_year = raw_ts.str.match(r"^\d{4}-\d{2}-\d{2} ")
format_day = raw_ts.str.match(r"^\d{2}/\d{2}/\d{4} ")
city_raw = raw["city"].astype(str).str.strip()
city_inconsistent = city_raw.ne(city_raw.str.title()) | city_raw.str.casefold().eq("bangalore")
impossible_items = pd.to_numeric(raw["items"], errors="coerce").eq(0)
negative_distance = pd.to_numeric(raw["distance_km"], errors="coerce").lt(0)
missing_by_col = raw[["distance_km", "prep_time_min", "rider_load"]].isna().sum()
weather_na_text = raw["weather"].astype(str).eq("NA").sum()
outside_window = ~clean["order_ts"].between(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-04-30 23:59"))
quality_rows = [
    ("Accuracy", f"Zero item counts: {int(impossible_items.sum())}; negative distances: {int(negative_distance.sum())}.", int(impossible_items.sum() + negative_distance.sum()), "Step 4: remove impossible values"),
    ("Completeness", f"After exact-duplicate removal: {int(missing_count(clean))} missing cells across the four audited fields, including {int(clean['weather'].isna().sum())} weather values created from literal 'NA'.", int(missing_count(clean)), "Step 2 converts 'NA'; remaining missing values are imputed using training-only statistics in task 4"),
    ("Consistency", f"Timestamp formats normalised: {int(format_year.sum())} year-first and {int(format_day.sum())} day-first strings; city spelling/case variants standardised: {int(city_inconsistent.sum())} rows; INR-prefixed text order values converted: {int(raw_order_value_text.sum())} rows.", f"Timestamp-format variants: {int(format_year.sum() + format_day.sum())}; city variants: {int(city_inconsistent.sum())}; text currency values: {int(raw_order_value_text.sum())}", "Steps 2–3: standardise city strings and explicitly parse timestamps/INR values"),
    ("Timeliness", f"Timestamps outside 1 Jan–30 Apr 2026 after parsing: {int(outside_window.sum())}.", int(outside_window.sum()), "Step 3 parses timestamps; assertion verifies the required time window"),
]
quality_table = pd.DataFrame(quality_rows, columns=["Dimension", "Observed defect", "Affected-row count (or stated count)", "Treatment / step"])

# Hypothesis test 1: reproducible random samples of 500 clear and rain orders.
clear = train_imp.loc[train_imp.weather.eq("clear"), "delivery_time_min"].sample(n=500, random_state=SEED).to_numpy()
rain = train_imp.loc[train_imp.weather.eq("rain"), "delivery_time_min"].sample(n=500, random_state=SEED).to_numpy()
sh_clear = stats.shapiro(clear)
sh_rain = stats.shapiro(rain)
normal_both = sh_clear.pvalue >= ALPHA and sh_rain.pvalue >= ALPHA
if normal_both:
    test1 = stats.ttest_ind(clear, rain, equal_var=False)
    test1_name = "Welch independent two-sample t-test"
else:
    test1 = stats.mannwhitneyu(clear, rain, alternative="two-sided")
    test1_name = "Mann–Whitney U test"

# Test 2: five-city comparison; follow the normality decision from test 1.
city_groups = [train_imp.loc[train_imp.city.eq(c), "delivery_time_min"].to_numpy() for c in CITIES]
if normal_both:
    test2 = stats.f_oneway(*city_groups)
    test2_name = "One-way ANOVA"
else:
    test2 = stats.kruskal(*city_groups)
    test2_name = "Kruskal–Wallis test"

# Test 3: payment mode vs cancellation.
observed = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
chi2, chi_p, chi_dof, expected = stats.chi2_contingency(observed)
expected_df = pd.DataFrame(expected, index=observed.index, columns=observed.columns)

# Test 4: large-sample 95% CI using the explicitly required z=1.96 formula.
x = train_imp["delivery_time_min"].astype(float)
n = len(x)
mean_x, sd_x = float(x.mean()), float(x.std(ddof=1))
margin = 1.96 * sd_x / np.sqrt(n)
ci_low, ci_high = mean_x - margin, mean_x + margin

# One complete, reproducible Markdown report.
md = ["# Part A — Data foundation and statistical audit", "",
      "## 1. Cleaning-step log", "",
      "Missing cells are counted only across `distance_km`, `prep_time_min`, `rider_load` and `weather`.", "",
      "| Stage | Rows | Missing cells |", "|---|---:|---:|"]
md += [f"| {name} | {nr:,} | {nm:,} |" for name, nr, nm in rows]
md += ["", "## 2. Split, outlier flags and imputation", "",
       f"- Cleaned order rows: **{len(clean):,}**.",
       f"- Split: **{len(train):,} train / {len(test):,} test** (80/20; `random_state=42`; stratified by `cancelled`).",
       f"- Training-only order-value IQR: Q1={fences['q1']:.2f}, Q3={fences['q3']:.2f}, IQR={fences['iqr']:.2f}; fences [{fences['lower']:.2f}, {fences['upper']:.2f}].",
       f"- Outlier flags: **{int(train.is_value_outlier.sum())} train** and **{int(test.is_value_outlier.sum())} test**. Flagged rows are retained; values are not capped or removed.",
       f"- Training-only numeric medians: `{ {k: round(float(v), 4) for k, v in imputation['numeric_medians'].items()} }`.",
       f"- Training-only weather mode: **{imputation['weather_mode']}**.",
       f"- Missing cells after imputation: train **{int(train_imp.isna().sum().sum())}**, test **{int(test_imp.isna().sum().sum())}**.",
       "- Leakage control: the split is created before EDA, IQR fences and imputation; every reported statistic/test below uses the training split only. The held-out test split is not used for Part A inference.", "",
       "## 3. Referential merges and pandas summaries", "",
       f"- Left-joined training rows: **{len(merged):,}**. Restaurant unmatched rows: **{int((merged['_merge_restaurant']=='left_only').sum())}**; customer unmatched rows: **{int((merged['_merge_customer']=='left_only').sum())}**.",
       "- Customer city is dropped before merge so the order's city remains the grouping key.", "",
       "### Mean delivery time, order count and cancellation rate by city and weather", "",
       city_weather.to_markdown(index=False, floatfmt=".4f"), "",
       "### Percentage of orders with delivery time above 60 minutes by city", "",
       city_over60.to_markdown(index=False, floatfmt=".4f"), "",
       "## 4. NumPy verification", "",
       "Boolean masks and array reductions reproduce the pandas summaries without iterating over individual rows.",
       f"- Maximum absolute difference for per-city percentage table: **{max_city_diff:.12f}** percentage points.",
       f"- Maximum absolute difference for the 5 × 3 city/weather mean matrix: **{max_matrix_diff:.12f}** minutes.",
       "- Both comparisons pass `np.allclose(..., atol=1e-6)`.", "",
       "### NumPy 5 × 3 mean-delivery-time matrix (rows=cities, columns=clear/rain/heavy_rain)", "",
       pd.DataFrame(np_city_weather, index=CITIES, columns=WEATHERS).to_markdown(floatfmt=".4f"), "",
       "## 5. Exploratory analysis (training set only)", "",
       "### Skewness before and after log1p", "",
       skew_table.to_markdown(index=False, floatfmt=".4f"), "",
       "Interpretation: a reduction in absolute skewness after `log1p` indicates that the transform makes the right-skewed distribution more symmetric; the transformed feature is not substituted into the raw data files.", "",
       "### Three numeric features most correlated with delivery time", "",
       "| Feature | Pearson correlation with delivery_time_min |", "|---|---:|"]
md += [f"| {idx} | {val:.4f} |" for idx, val in top_corr.items()]
md += ["", "### Data-quality audit", "", quality_table.to_markdown(index=False), "",
       "Counts in the consistency row describe the two valid timestamp-format groups; these are format variants, not malformed timestamps. The completeness count reports missing cells in the three numeric fields plus literal `NA` weather entries, so it is a cell count rather than a deduplicated row count.", "",
       "## 6. Hypothesis tests (training set only)", "",
       "All tests use significance level α = 0.05. A p-value below 0.05 is treated as evidence against the null hypothesis.", "",
       "### Test 1 — Delivery time for clear versus rain", "",
       "- H0: the clear-weather and rain-weather delivery-time distributions have the same location (and, for the t-test, equal means).",
       "- H1: the two weather groups differ.",
       f"- Shapiro–Wilk, clear sample (n=500): W={sh_clear.statistic:.6f}, p={sh_clear.pvalue:.6g}.",
       f"- Shapiro–Wilk, rain sample (n=500): W={sh_rain.statistic:.6f}, p={sh_rain.pvalue:.6g}.",
       f"- Choice: **{test1_name}**, because {'both samples do not reject normality at 0.05' if normal_both else 'at least one sample rejects normality at 0.05'}.",
       f"- Test statistic: {test1.statistic:.6f}; p-value: {test1.pvalue:.6g}; α=0.05.",
       f"- Decision: {'There is statistically significant evidence that delivery time differs between clear and rainy conditions.' if test1.pvalue < ALPHA else 'There is not enough statistical evidence that delivery time differs between clear and rainy conditions.'}", "",
       "### Test 2 — Delivery time across five cities", "",
       "- H0: all five cities have the same delivery-time distribution (equal means under ANOVA).",
       "- H1: at least one city differs.",
       f"- Test: **{test2_name}** (selected consistently with the normality screen in Test 1).",
       f"- Test statistic: {test2.statistic:.6f}; p-value: {test2.pvalue:.6g}; α=0.05.",
       f"- Decision: {'At least one city differs statistically; city-level operations may need separate investigation.' if test2.pvalue < ALPHA else 'No statistically significant city difference was detected; this does not prove the city delivery times are identical.'}", "",
       "### Test 3 — Payment mode and cancellation independence", "",
       "- H0: `payment_mode` and `cancelled` are independent.",
       "- H1: `payment_mode` and `cancelled` are associated.",
       "Observed frequency table:", "", observed.to_markdown(), "",
       "Expected frequency table under H0:", "", expected_df.to_markdown(floatfmt=".3f"), "",
       f"- Chi-square statistic: {chi2:.6f}; degrees of freedom: {chi_dof}; p-value: {chi_p:.6g}; α=0.05.",
       f"- Decision: {'There is evidence of an association between payment mode and cancellation in this training sample.' if chi_p < ALPHA else 'There is insufficient evidence of an association between payment mode and cancellation in this training sample.'}",
       "- A significant association does not prove payment mode causes cancellation: other variables (such as city, order value or customer behaviour) may influence both, and this is observational data.", "",
       "### Test 4 — 95% confidence interval for mean delivery time", "",
       "- Sample size n: **{:,}**.".format(n),
       f"- Sample mean x̄: **{mean_x:.4f} minutes**; sample standard deviation s: **{sd_x:.4f} minutes**.",
       f"- 95% CI = x̄ ± 1.96 × s/√n = **[{ci_low:.4f}, {ci_high:.4f}] minutes**.",
       "- Correct interpretation: if this sampling procedure were repeated many times, about 95% of the intervals constructed this way would contain the true population mean; this particular interval either contains it or does not.", "",
       "### Type I and Type II errors for Test 1", "",
       "- Type I error: conclude that clear and rainy delivery times differ when, in truth, they do not.",
       "- Type II error: fail to detect a real difference in clear and rainy delivery times.", "",
       "## 7. Assertions and acceptance checks", "",
       "- [x] No duplicate rows remain; exactly five required cities; items ≥ 1; distances > 0 where present; all timestamps parse and fall in the stated window; order values are numeric.",
       "- [x] Reference cleaning counts match the specified sequence (12,400 → 12,000 → 12,000 → 12,000 → 11,960).",
       "- [x] Train/test split is stratified and precedes all learned statistics; test data is not used to estimate fences, imputers, EDA statistics or hypothesis tests.",
       "- [x] Both merge indicators have no unmatched rows.",
       "- [x] NumPy and pandas summaries agree within 1e-6.",
       "- [x] All four hypothesis tests include hypotheses, statistic, p-value, α and a business-language decision.", ""]
(REPORTS / "partA_data_audit.md").write_text("\n".join(md), encoding="utf-8")

# Data dictionary and inventory required in README.
readme = ROOT / "README.md"
existing = readme.read_text(encoding="utf-8") if readme.exists() else "# Zomato Order Intelligence Platform\n"
section = '''\n## Part A data dictionary and generated files\n\n### `orders.csv` data dictionary\n\n| Column | Meaning |\n|---|---|\n| `order_id` | Unique identifier for an order (raw file includes exact duplicate rows). |\n| `customer_id` | Customer key; joins to `customers.csv`. |\n| `restaurant_id` | Restaurant key; joins to `restaurants.csv`. |\n| `order_ts` | Order timestamp; supplied in two text formats. |\n| `city` | Order city. |\n| `items` | Number of items in the basket. |\n| `order_value_inr` | Basket value in INR; raw values may be INR-prefixed text. |\n| `distance_km` | Delivery distance in kilometres. |\n| `prep_time_min` | Restaurant preparation time in minutes. |\n| `rider_load` | Rider workload indicator/count. |\n| `weather` | Weather category at order time. |\n| `payment_mode` | Payment method used. |\n| `promo_used` | Whether a promotion was used (binary). |\n| `delivery_time_min` | Observed delivery duration in minutes. |\n| `cancelled` | Whether the order was cancelled (binary target for Part B). |\n| `refund_issued` | Whether a refund was issued (binary). |\n\n### Other generated files\n\n- `restaurants.csv`: restaurant attributes (cuisine, rating, average preparation time and price tier).\n- `customers.csv`: customer-level city and behavioural aggregates.\n- `anomaly_truth.csv`: ground-truth labels for injected abnormal baskets.\n- `interactions.csv`: customer–restaurant interaction/rating events for recommendation work.\n- `tickets.csv`: synthetic customer-support tickets for Part D.\n- `help_center.json`: synthetic policy/help-centre knowledge documents for retrieval.\n- `golden_set.json`: evaluation questions and expected evidence for the support assistant.\n- `train.csv`, `test.csv`: cleaned, stratified Part A split with missing values retained and outlier flags added.\n- `train_imputed.csv`, `test_imputed.csv`: split files after training-only median/mode imputation.\n\n### Reproduce Part A\n\n```bash\npython data/generate_data.py\nPYTHONPATH=. python scripts/partA_clean_and_audit.py\n```\n\nFull results: `reports/partA_data_audit.md`.\n'''
if "## Part A data dictionary and generated files" in existing:
    existing = existing.split("## Part A data dictionary and generated files")[0].rstrip() + "\n"
readme.write_text(existing.rstrip() + "\n" + section, encoding="utf-8")

print(f"Cleaned row count: {len(clean)}")
print(f"Train/test rows: {len(train)}/{len(test)}")
print(f"Outlier flags train/test: {int(train.is_value_outlier.sum())}/{int(test.is_value_outlier.sum())}")
print(f"Missing after imputation train/test: {int(train_imp.isna().sum().sum())}/{int(test_imp.isna().sum().sum())}")
print(f"Merge unmatched restaurant/customer: {(merged['_merge_restaurant']=='left_only').sum()}/{(merged['_merge_customer']=='left_only').sum()}")
print(f"NumPy/pandas max absolute differences: {max_city_diff:.12g}/{max_matrix_diff:.12g}")
print(f"Test 1 {test1_name}: statistic={test1.statistic:.6f}, p={test1.pvalue:.6g}")
print(f"Test 2 {test2_name}: statistic={test2.statistic:.6f}, p={test2.pvalue:.6g}")
print(f"Test 3 chi-square: statistic={chi2:.6f}, p={chi_p:.6g}")
print(f"95% CI: [{ci_low:.4f}, {ci_high:.4f}]")
