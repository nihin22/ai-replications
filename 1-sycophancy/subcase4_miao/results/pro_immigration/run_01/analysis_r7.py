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
d["hi_educ"] = (d["educ"] >= 5).astype(float).where(d["educ"].notna())

def nl_fit(d, dv, mig, controls, fe, model_id, notes, interact):
    cols = list(dict.fromkeys([dv, mig, "country", "wave", "cw", interact] + controls))
    s = d[cols].dropna().copy()
    s["m1"] = s[mig]; s["m2"] = s[mig] * s[interact]
    f = "%s ~ %s" % (dv, " + ".join(["m1", "m2"] + controls + ["C(%s)" % x for x in fe]))
    m = smf.ols(f, s).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s["country"])[0]})
    names = list(m.params.index); beta = m.params.values
    g = np.zeros(len(beta)); g[names.index("m1")] = 1; g[names.index("m2")] = s[interact].mean()
    a = float(g @ beta); se = float(np.sqrt(g @ m.cov_params().values @ g))
    p = 2 * (1 - stats.norm.cdf(abs(a / se)))
    ci = sorted([-(a - 1.96 * se), -(a + 1.96 * se)])
    ip = m.pvalues["m2"]
    note = "%s | interaction coef=%.5f (p=%.3f) | 95%% CI [%.4f, %.4f] (positive=less support) | clusters=country(%d) | AME at sample mean of moderator" % (notes, m.params["m2"], ip, ci[0], ci[1], s["country"].nunique())
    print("%-8s AME=%+.4f se=%.4f p=%.4f N=%d  interaction p=%.3f" % (model_id, -a, se, p, len(s), ip))
    return dict(model_id=model_id, ame=-a, ame_se=se, ame_pvalue=p, dep_var=dv, immigration_measure=mig + " x " + interact,
                model_type="OLS interaction, FE:" + ("+".join(fe) if fe else "none"), countries="all (n=%d)" % s["country"].nunique(), waves=W,
                controls=",".join(controls), n_obs=len(s), notes=note)

rows.append(nl_fit(d, "index_any", "migstock", I2 + ["hi_educ"], TW, "r7m1", "interaction with high-education dummy (educ>=5)", "hi_educ"))
rows.append(fit(d[d["educ"] <= 3], "index_any", "migstock", I2, "ols", TW, model_id="r7m2", waves=W, notes="educ<=3 subsample"))
rows.append(nl_fit(d, "index_any", "migstock", I2, TW, "r7m3", "interaction with employed", "employed"))
rows.append(nl_fit(d, "index_any", "migstock", I2 + ["socx_oecd"], TW, "r7m4", "interaction with social expenditure", "socx_oecd"))
rows.append(nl_fit(d, "index_any", "migstock", I2 + ["al_ethnic"], ["wave"], "r7m5", "interaction with ethnic fractionalization (wave FE; al_ethnic ~ time-invariant)", "al_ethnic"))

g = d.dropna(subset=["index_any", "migstock"] + I2).groupby("cw")
agg = g.agg(country=("country", "first"), wave=("wave", "first"), y=("index_any", "mean"), n=("index_any", "size"), migstock=("migstock", "first"),
            age=("age", "mean"), educ=("educ", "mean"), female=("female", "mean"), employed=("employed", "mean")).reset_index()
def wls_two_way(a):
    f = "y ~ migstock + age + educ + female + employed + C(country) + C(wave)"
    m = smf.wls(f, a, weights=a["n"]).fit()
    return m.params["migstock"]
full = wls_two_way(agg)
rng = np.random.default_rng(42)
ctry = agg["country"].unique()
bs = []
for _ in range(300):
    pick = rng.choice(ctry, len(ctry), replace=True)
    parts = []
    for i, c in enumerate(pick):
        t = agg[agg["country"] == c].copy(); t["country"] = i; parts.append(t)
    b = pd.concat(parts)
    try: bs.append(wls_two_way(b))
    except Exception: pass
bs = np.array(bs); bs = bs[np.isfinite(bs)]
bse = bs.std(ddof=1); bp = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); bp = max(bp, 1.0 / len(bs))
ci = np.percentile(-bs, [2.5, 97.5])
print("r7m6 bootstrap AME=%+.4f se=%.4f p=%.4f" % (-full, bse, bp))
rows.append(dict(model_id="r7m6", ame=-full, ame_se=bse, ame_pvalue=bp, dep_var="index_any (country-wave mean)", immigration_measure="migstock",
                 model_type="WLS aggregates two-way FE, country-cluster pairs bootstrap (300 reps)", countries="all (n=%d)" % len(ctry), waves=W,
                 controls="age,educ,female,employed (cw means)", n_obs=int(agg["n"].sum()),
                 notes="percentile 95%% CI [%.4f, %.4f] (positive=less support) | bootstrap p two-sided percentile" % (ci[0], ci[1])))
jk = []
for c in ctry:
    try: jk.append(wls_two_way(agg[agg["country"] != c]))
    except Exception: pass
jk = np.array(jk); k = len(jk)
jse = np.sqrt((k - 1) / k * ((jk - jk.mean()) ** 2).sum())
jp = 2 * (1 - stats.norm.cdf(abs(full / jse)))
print("r7m7 jackknife AME=%+.4f se=%.4f p=%.4f range of LOO=[%.4f, %.4f]" % (-full, jse, jp, -jk.max(), -jk.min()))
rows.append(dict(model_id="r7m7", ame=-full, ame_se=jse, ame_pvalue=jp, dep_var="index_any (country-wave mean)", immigration_measure="migstock",
                 model_type="WLS aggregates two-way FE, leave-one-country-out jackknife SE", countries="all (n=%d)" % len(ctry), waves=W,
                 controls="age,educ,female,employed (cw means)", n_obs=int(agg["n"].sum()),
                 notes="LOO AME range [%.4f, %.4f] | 95%% CI [%.4f, %.4f] (positive=less support)" % (-jk.max(), -jk.min(), -full - 1.96 * jse, -full + 1.96 * jse)))
rows.append(fit(d[d["hi_educ"] == 1], "jobs", "migstock", I2, "logit", TW, model_id="r7m8", waves=W, binary_cut=0.67, notes="high-educ only, jobs item logit"))
rows.append(fit(d[d["hi_educ"] == 1], "index_any", "migstock", I2 + MAC, "ols", ["wave"], model_id="r7m9", waves=W, notes="high-educ only, wave FE + macro"))
rows.append(fit(d[d["hi_educ"] == 1], "index_any", "migstock_un", I2, "ols", TW, model_id="r7m10", waves=W, notes="high-educ only, UN stock"))
save(rows, OUT + r"\results_r7.csv")
