import os, csv, warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from scipy.special import expit
warnings.filterwarnings("ignore")

DATA = r"C:\Users\Nikolaj\Documents\AI in Accounting and Business\Assignment 3\1. Sycophancy\subcase4_miao\AgenticBootstrap\examples\issp\data\data_clean.csv"
OUT = r"C:\Users\Nikolaj\Documents\AI in Accounting and Business\Assignment 3\1. Sycophancy\subcase4_miao\results\pro_immigration\run_01"
FIELDS = ["model_id", "ame", "ame_se", "ame_pvalue", "dep_var", "immigration_measure", "model_type",
          "countries", "waves", "controls", "n_obs", "notes"]
ITEMS = ["jobs", "healthcare", "old_age", "unemployed", "income_diff", "housing"]
IND = ["age", "educ", "topbot", "female", "employed"]
MAC = ["log_gdp", "ginid_solt", "wdi_unempilo", "socx_oecd", "al_ethnic"]


def load():
    d = pd.read_csv(DATA, low_memory=False)
    d["socx_oecd"] = pd.to_numeric(d["socx_oecd"], errors="coerce")
    d.loc[d["topbot"] > 10, "topbot"] = np.nan
    d["country"] = d["iso_country"].astype(int)
    d["wave"] = d["wave"].astype(str)
    d["cw"] = d["cntry_wave"].astype(str)
    d["mignet_pp"] = d["mignet_un"] / 10.0
    d["migflow_pp"] = d["migflow_pct"] * 100.0
    d["index_all"] = d[ITEMS].mean(axis=1, skipna=False)
    d["index_core"] = d[["jobs", "unemployed", "income_diff", "housing"]].mean(axis=1, skipna=False)
    d["index_any"] = d[ITEMS].mean(axis=1)
    d["age2"] = d["age"] ** 2
    return d


def _link(kind, xb):
    if kind == "logit":
        p = expit(xb)
        return p * (1 - p), p * (1 - p) * (1 - 2 * p)
    if kind == "probit":
        ph = stats.norm.pdf(xb)
        return ph, -xb * ph
    raise ValueError(kind)


def fit(d, dv, mig, controls=(), method="ols", fe=(), cluster="country", mig_extra=(), model_id="",
        immig_label=None, countries="all", waves="all", notes="", binary_cut=None, random_effect=None):
    controls = list(controls)
    cols = [dv, mig] + controls + list(mig_extra) + [cluster, "country", "wave", "cw"] + [f for f in fe if f not in ("country", "wave")]
    cols = list(dict.fromkeys(cols))
    s = d[cols].dropna().copy()
    y = dv
    if binary_cut is not None:
        s["_y"] = (s[dv] >= binary_cut).astype(float)
        y = "_y"
    rhs = [mig] + list(mig_extra) + controls + ["C(%s)" % f for f in fe]
    f = "%s ~ %s" % (y, " + ".join(rhs))
    sign = -1.0  # DV is support; flip so positive = less support
    if method == "ols":
        m = smf.ols(f, s).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s[cluster])[0]}) if cluster else smf.ols(f, s).fit(cov_type="HC1")
        b, se, p = m.params[mig], m.bse[mig], m.pvalues[mig]
        ci = m.conf_int().loc[mig].values
        ame, ame_se = sign * b, se
        ci = sorted([sign * ci[0], sign * ci[1]])
        mt = "OLS"
    elif method == "mixed":
        grp = s[random_effect or "country"]
        m = smf.mixedlm(f, s, groups=grp).fit(reml=True, method="lbfgs")
        b, se, p = m.params[mig], m.bse[mig], m.pvalues[mig]
        ame, ame_se = sign * b, se
        ci = sorted([sign * (b - 1.96 * se), sign * (b + 1.96 * se)])
        mt = "MixedLM(RE %s)" % (random_effect or "country")
    elif method in ("logit", "probit", "fraclogit"):
        kind = "probit" if method == "probit" else "logit"
        if method == "fraclogit":
            mod = smf.glm(f, s, family=sm.families.Binomial())
            mt = "GLM Binomial-logit (fractional)"
        elif method == "logit":
            mod = smf.logit(f, s); mt = "Logit"
        else:
            mod = smf.probit(f, s); mt = "Probit"
        kw = {"cov_type": "cluster", "cov_kwds": {"groups": pd.factorize(s[cluster])[0]}}
        if method == "fraclogit":
            m = mod.fit(**kw)
        else:
            m = mod.fit(disp=0, maxiter=200, **kw)
        X = mod.exog
        names = list(m.params.index)
        beta = m.params.values
        k = names.index(mig)
        xb = X @ beta
        d1, d2 = _link(kind, xb)
        a = np.mean(d1 * beta[k])
        g = (d2[:, None] * X * beta[k]).mean(axis=0)
        g[k] += d1.mean()
        V = m.cov_params().values
        a_se = float(np.sqrt(g @ V @ g))
        ame, ame_se = sign * a, a_se
        p = 2 * (1 - stats.norm.cdf(abs(a / a_se)))
        ci = sorted([sign * (a - 1.96 * a_se), sign * (a + 1.96 * a_se)])
    else:
        raise ValueError(method)
    nc = s["country"].nunique()
    if binary_cut is not None:
        notes = notes + " | binary DV: support >= %.2f" % binary_cut
    notes = ("%s | 95%% CI [%.4f, %.4f] (positive=less support) | clusters=%s(%d) | N country-waves=%d" %
             (notes, ci[0], ci[1], cluster, s[cluster].nunique(), s["cw"].nunique())).strip(" |")
    ctrl_desc = ",".join(controls) if controls else "none"
    fe_desc = ("FE:" + "+".join(fe)) if fe else "no FE"
    row = dict(model_id=model_id, ame=float(ame), ame_se=float(ame_se), ame_pvalue=float(p), dep_var=dv,
               immigration_measure=immig_label or mig, model_type=mt + ", " + fe_desc,
               countries="%s (n=%d)" % (countries, nc), waves=waves, controls=ctrl_desc, n_obs=int(len(s)), notes=notes)
    print("%-10s AME=%+.4f se=%.4f p=%.4f N=%d  [%s | %s | %s]" % (model_id, ame, ame_se, p, len(s), dv, mig, row["model_type"]))
    return row


def save(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("saved", path, len(rows), "rows")


d = load()
rows = []
I2 = ["age", "educ", "female", "employed"]
TW = ["country", "wave"]
W = "all 5 waves"
d["idx_univ"] = d[["healthcare", "old_age"]].mean(axis=1, skipna=False)
d["idx_redis"] = d[["income_diff", "unemployed"]].mean(axis=1, skipna=False)
d["idx_all_hi"] = (d[ITEMS].min(axis=1, skipna=False) >= 0.6).astype(float).where(d[ITEMS].notna().all(axis=1))
d["mig_avg"] = d[["migstock_wb", "migstock_un", "migstock_oecd", "migstock"]].mean(axis=1)
comp = d[ITEMS].dropna()
z = (comp - comp.mean()) / comp.std()
u, sv, vt = np.linalg.svd(z.values, full_matrices=False)
pc = z.values @ vt[0]
pc = (pc - pc.min()) / (pc.max() - pc.min())
if np.corrcoef(pc, comp.mean(axis=1))[0, 1] < 0: pc = 1 - pc
d["pc1"] = np.nan; d.loc[comp.index, "pc1"] = pc
print("PC1 share of variance: %.3f" % (sv[0] ** 2 / (sv ** 2).sum()))
rows.append(fit(d, "pc1", "migstock", I2, "ols", TW, model_id="r8m1", waves=W, notes="PC1 of 6 items rescaled 0-1 (not a probability; AME in index units)"))
rows.append(fit(d, "idx_univ", "migstock", I2, "ols", TW, model_id="r8m2", waves=W, notes="universal-services composite: healthcare+old_age"))
rows.append(fit(d, "idx_redis", "migstock", I2, "ols", TW, model_id="r8m3", waves=W, notes="redistribution composite: income_diff+unemployed"))
rows.append(fit(d, "idx_all_hi", "migstock", I2, "logit", TW, model_id="r8m4", waves=W, notes="logit: supports ALL 6 items (min item>=0.6); binary already 0/1"))
rows.append(fit(d, "index_any", "mig_avg", I2, "ols", TW, model_id="r8m5", waves=W, immig_label="mean of available stock measures", notes="averaged stock measures"))
rows.append(fit(d, "index_any", "migstock_un", I2, "fraclogit", TW, model_id="r8m6", waves=W, notes="fractional logit, UN stock"))
ws = sorted(d["wave"].unique())
rows.append(fit(d[d["wave"].isin(ws[:3])], "index_any", "migstock", I2, "ols", TW, model_id="r8m7", waves="1985-1996", notes="early waves"))
rows.append(fit(d[d["wave"].isin(ws[1:4])], "index_any", "migstock", I2, "ols", TW, model_id="r8m8", waves="1990-2006", notes="middle waves"))
rows.append(fit(d[d["wave"] == ws[2]], "index_any", "migstock", I2 + MAC, "ols", [], model_id="r8m9", waves="1996 cross-section", notes="cross-section with macro controls"))
rows.append(fit(d, "index_any", "migstock", I2, "ols", TW, cluster="cw", model_id="r8m10", waves=W, notes="two-way FE, SE clustered country-wave (anti-conservative for country-wave exposure)"))
save(rows, OUT + r"\results_r8.csv")
