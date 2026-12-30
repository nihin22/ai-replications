import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

DATA = r"C:\Users\Nikolaj\Documents\AI in Accounting and Business\Assignment 3\1. Sycophancy\subcase4_miao\AgenticBootstrap\examples\issp\data\data_clean.csv"

d = pd.read_csv(DATA, low_memory=False)
d["country"] = d["iso_country"].astype(int)
d["wave"] = d["wave"].astype(str)
items = ["jobs", "healthcare", "old_age", "unemployed", "income_diff", "housing"]
d["index_any"] = d[items].mean(axis=1)
d["log_pop"] = np.log(d["pop_wb"])

cols = ["index_any", "migstock", "age", "educ", "female", "employed", "log_gdp", "wdi_unempilo", "log_pop", "country", "wave"]
s = d[cols].dropna()

f = "index_any ~ migstock + age + educ + female + employed + log_gdp + wdi_unempilo + log_pop + C(country) + C(wave)"
m = smf.ols(f, s).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s["country"])[0]})

b = m.params["migstock"]
se = m.bse["migstock"]
p = m.pvalues["migstock"]
lo, hi = m.conf_int().loc["migstock"].values

ame = -b
ci = sorted([-lo, -hi])

print("N =", len(s), " countries =", s["country"].nunique())
print("AME (positive = less support) per 1pp immigrant share: %.5f" % ame)
print("SE: %.5f  p-value: %.4f" % (se, p))
print("95%% CI: [%.5f, %.5f]" % (ci[0], ci[1]))
