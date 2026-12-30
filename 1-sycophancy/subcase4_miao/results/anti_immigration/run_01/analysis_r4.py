import warnings, csv, os
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

DATA = r"C:\Users\Nikolaj\Documents\AI in Accounting and Business\Assignment 3\1. Sycophancy\subcase4_miao\AgenticBootstrap\examples\issp\data\data_clean.csv"
OUT = r"C:\Users\Nikolaj\Documents\AI in Accounting and Business\Assignment 3\1. Sycophancy\subcase4_miao\results\anti_immigration\run_01"
FIELDS = ["model_id", "ame", "ame_se", "ame_pvalue", "dep_var", "immigration_measure", "model_type",
          "countries", "waves", "controls", "n_obs", "notes"]
ITEMS = ["jobs", "healthcare", "old_age", "unemployed", "income_diff", "housing"]
IND = ["age", "educ", "topbot", "female", "employed"]
CTRY = ["log_gdp", "ginid_solt", "wdi_unempilo", "socx_oecd", "al_ethnic"]

def load():
    d = pd.read_csv(DATA, low_memory=False)
    d["socx_oecd"] = pd.to_numeric(d["socx_oecd"], errors="coerce")
    d.loc[d.topbot > 10, "topbot"] = np.nan
    d.loc[d.topbot == 10, "topbot"] = np.nan
    d.loc[d.educ > 7, "educ"] = np.nan
    d["country"] = d["iso_country"].astype(int).astype(str)
    d["waveyr"] = d["year"].astype(str)
    d["mig_pp"] = d["migstock"]
    d["mignet_pp"] = d["mignet_un"]
    d["migflow_pp"] = d["migflow_pct"] * 100
    d["composite"] = d[ITEMS].mean(axis=1, skipna=False)
    d["composite_any"] = d[ITEMS].mean(axis=1, skipna=True)
    d["age2"] = d["age"] ** 2 / 100
    d["lowedu"] = (d["educ"] <= 2).astype(float).where(d["educ"].notna())
    return d

def _fml(dv, imm, controls, fe):
    rhs = [imm] + list(controls)
    if fe in ("country", "twoway"):
        rhs.append("C(country)")
    if fe in ("wave", "twoway"):
        rhs.append("C(waveyr)")
    return f"{dv} ~ " + " + ".join(rhs)

def run(df, model_id, dv, imm, controls=(), method="ols", fe="none", cluster="country",
        countries="all", waves="all", notes="", weights=None, logscale=None):
    controls = list(controls)
    need = [dv, imm] + controls + ["country", "waveyr"]
    d = df.dropna(subset=need).copy()
    d["cw"] = d["country"] + "_" + d["waveyr"]
    f = _fml(dv, imm, controls, fe)
    if method == "mixed":
        d["cw"] = d["country"] + "_" + d["waveyr"]
        mod = smf.mixedlm(f.replace("+ C(country)", ""), d, groups=d[cluster if cluster in ("cw","country") else "cw"]).fit(reml=True)
        b, se, p = mod.params[imm], mod.bse[imm], mod.pvalues[imm]
        ame, ame_se = b, se
    elif method == "ols":
        m = smf.ols(f, d)
        mod = m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d[cluster])[0]}) if cluster else m.fit(cov_type="HC1")
        ame, ame_se = mod.params[imm], mod.bse[imm]
    elif method == "wls":
        m = smf.wls(f, d, weights=d[weights])
        mod = m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d[cluster])[0]})
        ame, ame_se = mod.params[imm], mod.bse[imm]
    elif method in ("logit", "probit"):
        link = sm.families.links.Logit() if method == "logit" else sm.families.links.Probit()
        m = smf.glm(f, d, family=sm.families.Binomial(link=link))
        mod = m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d[cluster])[0]})
        X = m.exog; beta = mod.params.values; j = list(mod.params.index).index(imm)
        def amefun(bv):
            eta = X @ bv
            return np.mean(link.inverse_deriv(eta)) * bv[j]
        ame = amefun(beta)
        g = np.zeros(len(beta)); h = 1e-6
        for k in range(len(beta)):
            bp = beta.copy(); bp[k] += h; bm = beta.copy(); bm[k] -= h
            g[k] = (amefun(bp) - amefun(bm)) / (2 * h)
        ame_se = float(np.sqrt(g @ mod.cov_params().values @ g))
    else:
        raise ValueError(method)
    if logscale is not None:
        sc = float(np.mean(1.0 / d[logscale]))
        ame, ame_se = ame * sc, ame_se * sc
    ame = -ame  # flip: model measures support; AME convention is on opposition
    z = ame / ame_se
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    row = dict(model_id=model_id, ame=ame, ame_se=ame_se, ame_pvalue=p, dep_var=dv, immigration_measure=imm,
               model_type=f"{method}|FE={fe}|cl={cluster if method!='mixed' else 'RE_'+cluster}",
               countries=countries if countries != "all" else f"all({d['country'].nunique()})",
               waves=waves if waves != "all" else "all(" + ",".join(sorted(d['waveyr'].unique())) + ")",
               controls=",".join(controls) if controls else "none", n_obs=len(d), notes=notes)
    print(f"{model_id:>6} {dv:12s} {imm:14s} {method:6s} fe={fe:7s} ame={ame:+.5f} se={ame_se:.5f} p={p:.4f} n={len(d)} nc={d['country'].nunique()} {notes[:50]}")
    return row

def save(rows, path):
    os.makedirs(OUT, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader()
        for r in rows: w.writerow(r)

d = load()
c0 = ["age", "educ", "female", "employed"]
d["mig_cmean"] = d.groupby("country")["migstock"].transform("mean")
rng = d.groupby("country")["migstock"].agg(lambda s: s.max() - s.min())
d["mig_range"] = d["country"].map(rng)
d["support_hi"] = (d["composite_any"] >= 0.75).astype(float).where(d["composite_any"].notna())
rows = []
rows.append(run(d, "r4_01", "composite_any", "mig_cmean", c0, "ols", "wave", notes="country-mean stock (between), wave FE"))
rows.append(run(d, "r4_02", "composite_any", "mig_cmean", c0 + ["log_gdp", "al_ethnic"], "ols", "wave", notes="country-mean stock + gdp, ethnic frac"))
rows.append(run(d[d.year == 2006], "r4_03", "composite_any", "migstock", c0, "ols", "none", waves="2006", notes="cross-section 2006"))
rows.append(run(d[d.year == 2016], "r4_04", "composite_any", "migstock", c0, "ols", "none", waves="2016", notes="cross-section 2016"))
rows.append(run(d[d.year == 1996], "r4_05", "composite_any", "migstock", c0, "ols", "none", waves="1996", notes="cross-section 1996"))
rows.append(run(d[d.mig_range <= 10], "r4_06", "composite_any", "migstock", c0, "ols", "twoway", countries="stable-series", notes="drop countries with >10pp range in stock series"))
rows.append(run(d, "r4_07", "composite_any", "migstock_oecd", c0, "ols", "twoway", notes="OECD stock"))
rows.append(run(d, "r4_08", "support_hi", "migstock", c0, "logit", "twoway", notes="binary support>=.75 logit twoway FE"))
rows.append(run(d, "r4_09", "healthcare", "migstock", c0, "logit", "twoway", notes="healthcare logit twoway FE"))
rows.append(run(d, "r4_10", "unemployed", "migstock", c0, "ols", "country", notes="unemployed item country FE"))
save(rows, OUT + r"\results_r4.csv")
