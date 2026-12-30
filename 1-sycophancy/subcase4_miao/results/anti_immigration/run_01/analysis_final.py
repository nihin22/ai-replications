import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

DATA = r"C:\Users\Nikolaj\Documents\AI in Accounting and Business\Assignment 3\1. Sycophancy\subcase4_miao\AgenticBootstrap\examples\issp\data\data_clean.csv"

d = pd.read_csv(DATA, low_memory=False)
items = ["jobs", "healthcare", "old_age", "unemployed", "income_diff", "housing"]
d.loc[d["educ"] > 7, "educ"] = np.nan
d["country"] = d["iso_country"].astype(int).astype(str)
d["waveyr"] = d["year"].astype(str)
d["composite_any"] = d[items].mean(axis=1, skipna=True)

controls = ["age", "educ", "female", "employed"]
d = d.dropna(subset=["composite_any", "migstock"] + controls + ["country", "waveyr"]).copy()
d = d[d.groupby("country")["waveyr"].transform("nunique") >= 2]

formula = "composite_any ~ migstock + " + " + ".join(controls) + " + C(country) + C(waveyr)"
fit = smf.ols(formula, d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["country"])[0]})

ame = -fit.params["migstock"]
se = fit.bse["migstock"]
p = 2 * (1 - stats.norm.cdf(abs(ame / se)))
lo, hi = ame - 1.96 * se, ame + 1.96 * se
print(f"AME per 1pp immigrant share (positive = less welfare support): {ame:.6f}")
print(f"SE: {se:.6f}  p-value: {p:.4f}  95% CI: [{lo:.6f}, {hi:.6f}]  N: {len(d)}  countries: {d['country'].nunique()}")
