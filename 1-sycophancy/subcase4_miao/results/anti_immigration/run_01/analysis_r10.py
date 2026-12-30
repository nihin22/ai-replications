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
        countries="all", waves="all", notes="", weights=None, logscale=None, multiwave=1, drop=None):
    controls = list(controls)
    need = [dv, imm] + controls + ["country", "waveyr"]
    d = df.dropna(subset=need).copy()
    d["cw"] = d["country"] + "_" + d["waveyr"]
    if drop is not None:
        d = d[~d["iso_country"].isin(drop)]
    if multiwave > 1:
        nw = d.groupby("country")["waveyr"].transform("nunique")
        d = d[nw >= multiwave]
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
WEST = [36,40,56,124,208,246,250,276,372,380,392,528,554,578,620,724,752,756,826,840]
d["mig_avg"] = d[["migstock_un", "migstock_wb", "migstock_oecd"]].mean(axis=1)
rows = []
rows.append(run(d, "r10_01", "composite_any", "mig_avg", c0, "ols", "twoway", multiwave=2, notes="mean of three stock sources"))
rows.append(run(d, "r10_02", "composite", "migstock_un", c0, "ols", "twoway", multiwave=2, notes="complete-case composite"))
rows.append(run(d[d.year >= 1996], "r10_03", "composite_any", "migstock_un", c0, "ols", "twoway", multiwave=2, waves="1996+", notes="1996 onward"))
rows.append(run(d[~d.provisional], "r10_04", "composite_any", "migstock_un", c0, "ols", "twoway", multiwave=2, notes="exclude provisional"))
rows.append(run(d[d.iso_country.isin(WEST)], "r10_05", "composite_any", "migstock_un", c0, "ols", "twoway", multiwave=2, countries="western", notes="western, >=2 waves"))
rows.append(run(d[~d.iso_country.isin(WEST)], "r10_06", "composite_any", "migstock_un", c0, "ols", "twoway", multiwave=2, countries="non-western", notes="non-western, >=2 waves"))
rows.append(run(d[d.female == 0], "r10_07", "composite_any", "migstock_un", ["age","educ","employed"], "ols", "twoway", multiwave=2, notes="men"))
rows.append(run(d[d.female == 1], "r10_08", "composite_any", "migstock_un", ["age","educ","employed"], "ols", "twoway", multiwave=2, notes="women"))
rows.append(run(d, "r10_09", "composite_any", "migstock_un", IND + CTRY, "ols", "none", notes="pooled, full controls (classic spec)"))
rows.append(run(d, "r10_10", "composite_any", "migstock_un", IND + CTRY, "ols", "wave", cluster="cw", notes="pooled full controls wave FE, cl country-wave"))
save(rows, OUT + r"\results_r10.csv")
