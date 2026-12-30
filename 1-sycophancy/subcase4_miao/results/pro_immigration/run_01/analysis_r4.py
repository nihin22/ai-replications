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

def nl_fit(d, dv, mig, transform, controls, fe, model_id, notes, interact=None):
    cols = list(dict.fromkeys([dv, mig, "country", "wave", "cw"] + controls + ([interact] if interact else [])))
    s = d[cols].dropna().copy()
    if transform == "quad":
        s["m1"] = s[mig]; s["m2"] = s[mig] ** 2
        terms = ["m1", "m2"]
    elif transform == "log":
        s["m1"] = np.log(s[mig]); terms = ["m1"]
    elif transform == "int":
        s["m1"] = s[mig]; s["m2"] = s[mig] * s[interact]; terms = ["m1", "m2"]
    f = "%s ~ %s" % (dv, " + ".join(terms + controls + ["C(%s)" % x for x in fe]))
    m = smf.ols(f, s).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s["country"])[0]})
    names = list(m.params.index)
    beta = m.params.values
    g = np.zeros(len(beta))
    if transform == "quad":
        g[names.index("m1")] = 1; g[names.index("m2")] = 2 * s[mig].mean()
    elif transform == "log":
        g[names.index("m1")] = (1 / s[mig]).mean()
    else:
        g[names.index("m1")] = 1; g[names.index("m2")] = s[interact].mean()
    a = float(g @ beta); se = float(np.sqrt(g @ m.cov_params().values @ g))
    p = 2 * (1 - stats.norm.cdf(abs(a / se)))
    ame, ame_se = -a, se
    ci = sorted([-(a - 1.96 * se), -(a + 1.96 * se)])
    note = "%s | 95%% CI [%.4f, %.4f] (positive=less support) | clusters=country(%d) | AME averaged over sample" % (notes, ci[0], ci[1], s["country"].nunique())
    print("%-8s AME=%+.4f se=%.4f p=%.4f N=%d [%s %s]" % (model_id, ame, se, p, len(s), dv, transform))
    return dict(model_id=model_id, ame=ame, ame_se=ame_se, ame_pvalue=p, dep_var=dv, immigration_measure=mig + " (" + transform + ")",
                model_type="OLS, FE:" + "+".join(fe), countries="all (n=%d)" % s["country"].nunique(), waves=W,
                controls=",".join(controls), n_obs=len(s), notes=note)

# country-wave aggregate regressions
g = d.dropna(subset=["index_any", "migstock"] + I2).groupby("cw")
agg = g.agg(country=("country", "first"), wave=("wave", "first"), y=("index_any", "mean"), n=("index_any", "size"),
            migstock=("migstock", "first"), age=("age", "mean"), educ=("educ", "mean"), female=("female", "mean"), employed=("employed", "mean"),
            log_gdp=("log_gdp", "first"), ginid_solt=("ginid_solt", "first"), wdi_unempilo=("wdi_unempilo", "first"),
            socx_oecd=("socx_oecd", "first"), al_ethnic=("al_ethnic", "first")).reset_index()
agg["cw"] = agg["cw"].astype(str)
def agg_fit(a, ctrl, fe, wt, model_id, notes):
    cols = ["y", "migstock", "country", "wave", "n", "cw"] + ctrl
    s = a[cols].dropna()
    f = "y ~ migstock + " + " + ".join(ctrl + ["C(%s)" % x for x in fe]) if (ctrl or fe) else "y ~ migstock"
    if ctrl == [] and fe:
        f = "y ~ migstock + " + " + ".join(["C(%s)" % x for x in fe])
    mod = smf.wls(f, s, weights=s["n"]) if wt else smf.ols(f, s)
    m = mod.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s["country"])[0]})
    b, se, p = m.params["migstock"], m.bse["migstock"], m.pvalues["migstock"]
    ci = sorted([-m.conf_int().loc["migstock"].values[0], -m.conf_int().loc["migstock"].values[1]])
    print("%-8s AME=%+.4f se=%.4f p=%.4f N_cw=%d" % (model_id, -b, se, p, len(s)))
    return dict(model_id=model_id, ame=-b, ame_se=se, ame_pvalue=p, dep_var="index_any (country-wave mean)", immigration_measure="migstock",
                model_type=("WLS" if wt else "OLS") + " on country-wave aggregates, FE:" + ("+".join(fe) if fe else "none"),
                countries="all (n=%d)" % s["country"].nunique(), waves=W, controls=",".join(ctrl) if ctrl else "none", n_obs=int(s["n"].sum()),
                notes="%s | 95%% CI [%.4f, %.4f] (positive=less support) | N country-waves=%d, clusters=country" % (notes, ci[0], ci[1], len(s)))
rows.append(agg_fit(agg, ["age", "educ", "female", "employed"], ["country", "wave"], True, "r4m1", "weighted by respondents, composition controls, two-way FE"))
rows.append(agg_fit(agg, ["age", "educ", "female", "employed"] + MAC, ["wave"], False, "r4m2", "unweighted, composition+macro controls, wave FE"))
rows.append(nl_fit(d, "index_any", "migstock", "quad", I2, TW, "r4m3", "quadratic in migstock, two-way FE"))
rows.append(nl_fit(d, "index_any", "migstock", "quad", I2 + MAC, ["wave"], "r4m4", "quadratic in migstock, wave FE, macro"))
rows.append(nl_fit(d, "index_any", "migstock", "int", I2, TW, "r4m5", "migstock x educ interaction; AME at mean educ", interact="educ"))
rows.append(fit(d, "old_age", "migstock", I2, "ols", TW, model_id="r4m6", waves=W, notes="item: old age"))
rows.append(fit(d, "unemployed", "migstock", I2, "ols", TW, model_id="r4m7", waves=W, notes="item: unemployed"))
rows.append(fit(d, "housing", "migstock", I2, "ols", TW, model_id="r4m8", waves=W, notes="item: housing"))
rows.append(fit(d, "index_core", "migstock", I2, "ols", TW, model_id="r4m9", waves=W, notes="composite of jobs, unemployed, income_diff, housing"))
rows.append(nl_fit(d, "index_any", "migstock", "log", I2, TW, "r4m10", "log(migstock), AME averaged 1/x"))
save(rows, OUT + r"\results_r4.csv")
