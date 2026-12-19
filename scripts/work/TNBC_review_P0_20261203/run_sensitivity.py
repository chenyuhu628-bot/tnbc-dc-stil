"""AS-DC / coverage / overfitting sensitivity for the ARTEMIS pDC-cDC2 result.

Pre-specified in 敏感性分析_拟合前方案.md (2026-12-03). Uses only frozen tables.
"""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata, t, binomtest, wilcoxon

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
PAT = ROOT + "/outputs/ARTEMIS_four_compartment_TIL_discovery_20261104/pDC_same_trial_new_patients_20261105/patient_inputs.tsv"
CAND = ROOT + "/outputs/ARTEMIS_cDC2竞争身份_20261113/72个候选原始条码核对.tsv"
PROG = ROOT + "/outputs/ARTEMIS_cDC2竞争身份_20261113/ARTEMIS逐患者门外程序.tsv"
DEPTH = ROOT + "/outputs/ARTEMIS_cDC2竞争身份_20261113/逐患者深度读数.tsv"
OUT = ROOT + "/work/TNBC_review_P0_20261203/results"

STATES = ["pDC", "cDC1", "cDC2", "mDC"]

def zrank(s):
    r = rankdata(s)
    return (r - r.mean()) / r.std()

def base_cov(g):
    x = pd.DataFrame({
        "intercept": 1.0,
        "grade3": g.grade.eq(3),
        "T2": g["T stage"].eq("T2"),
        "T3_or_T4": g["T stage"].isin(["T3", "T4"]),
        "fresh": g.scRNA_material.eq("fresh"),
        "chemistry_v2": g.chemistry.eq("3' v2"),
        "chemistry_v3_1": g.chemistry.eq("NextGem 3' v3.1"),
        "immune_lymphoid_logratio": g.immune_lymphoid_logratio,
    }, index=g.index, dtype=float)
    return x.loc[:, x.nunique().gt(1) | x.columns.isin(["intercept"])]

def fit_ols(y, x):
    m = sm.OLS(y, x).fit()
    return m

def contrast(m, x, pos, neg=None):
    v = np.zeros(x.shape[1]); v[x.columns.get_loc(pos)] = 1
    if neg: v[x.columns.get_loc(neg)] = -1
    b = float(v @ m.params)
    se = float(np.sqrt(v @ m.get_robustcov_results(cov_type="HC3", use_t=True).cov_params() @ v))
    df = int(m.df_resid)
    tc = t.ppf(0.975, df); fc = t.ppf(1 - 0.05 / (2 * 3), df)
    return dict(beta=b, se=se, lo=b - tc * se, hi=b + tc * se,
                sim_lo=b - fc * se, sim_hi=b + fc * se, df=df)

def four_design(g, ref="cDC2", five=False, cand=None):
    x = base_cov(g)
    x["dc_of_mye"] = zrank(g.dc_of_mye)
    if five:
        x["pDC"] = g.pDC / g.DC * 10
        x["cDC1"] = g.cDC1 / g.DC * 10
        x["cDC2_nonASDC"] = (g.cDC2 - cand) / g.DC * 10
        x["ASDC"] = cand / g.DC * 10
    else:
        comps = [s for s in STATES if s != ref]
        x[comps] = g[comps].div(g.DC, axis=0) * 10
    return x

d = pd.read_csv(PAT, sep="\t")
cand = pd.read_csv(CAND, sep="\t").groupby("donor_id").size()
h = d[d.group.eq("same_trial_heldout")].copy().set_index("donor_id", drop=False)
h["cand"] = cand.reindex(h.index).fillna(0).astype(int)
h["DC_after"] = h.DC - h.cand
assert (h.DC_after >= 20).all(), "coverage floor crossed"

res = {}

# ---------- primary reproduction ----------
y = zrank(h.TIL)
x = four_design(h, ref="cDC2")
m = fit_ols(y, x)
prim = contrast(m, x, "pDC")
res["primary"] = dict(n=len(h), R2=float(m.rsquared), residual_df=int(m.df_resid),
                      max_leverage=float(np.einsum("ij,ji->i", x.values, np.linalg.pinv(x.values)).max()),
                      **prim)
print("PRIMARY", res["primary"])

# ---------- A1 five-part ----------
xf = four_design(h, ref="mDC", five=True, cand=h.cand)
mf = fit_ols(y, xf)
a1 = contrast(mf, xf, "pDC", "cDC2_nonASDC")
asdc = contrast(mf, xf, "ASDC")
res["A1_five_part"] = dict(n=len(h), columns=int(xf.shape[1]), df=int(mf.df_resid),
                           pDC_vs_cDC2non=a1, ASDC=asdc,
                           delta_vs_primary=float(a1["beta"] - prim["beta"]),
                           rel_change=float(a1["beta"] / prim["beta"] - 1))
print("A1", res["A1_five_part"])

# ---------- A2 deletion ----------
hd = h.copy()
hd["DC"] = hd.DC_after
hd["Mye"] = hd.Mye - hd.cand
hd["dc_of_mye"] = hd.DC / hd.Mye
hd["immune_lymphoid_logratio"] = np.log((hd.lymphoid + 0.5) / (hd.Mye + 0.5))
y2 = zrank(hd.TIL)
x2 = four_design(hd, ref="cDC2")
m2 = fit_ols(y2, x2)
a2 = contrast(m2, x2, "pDC")
res["A2_deletion"] = dict(n=len(hd), beta=a2, delta=float(a2["beta"] - prim["beta"]),
                          rel_change=float(a2["beta"] / prim["beta"] - 1),
                          min_DC=int(hd.DC.min()), excluded=int(hd.cand.sum()))
print("A2", res["A2_deletion"])

# permutation null: shuffle per-patient candidate counts, keep total 72
rng = np.random.default_rng(20261203)
cvec = h.cand.values.astype(int)
null = []
for _ in range(2000):
    perm = rng.permutation(cvec)
    perm = np.minimum(perm, h.cDC2.values.astype(int))
    g = h.copy()
    g["cand_perm"] = perm
    g["DC"] = g.DC - perm
    g["Mye"] = g.Mye - perm
    g["dc_of_mye"] = g.DC / g.Mye
    g["immune_lymphoid_logratio"] = np.log((g.lymphoid + 0.5) / (g.Mye + 0.5))
    xx = four_design(g, ref="cDC2")
    yy = zrank(g.TIL)
    mm = sm.OLS(yy, xx).fit()
    null.append(float(mm.params["pDC"]))
null = np.array(null)
obs = a2["beta"]
res["A2_null"] = dict(draws=len(null), null_median=float(np.median(null)),
                      null_lo=float(np.percentile(null, 2.5)), null_hi=float(np.percentile(null, 97.5)),
                      observed=obs, percentile=float((null < obs).mean()),
                      p_two_sided=float((np.abs(null - null.mean()) >= abs(obs - null.mean())).mean()))
print("A2 null", res["A2_null"])

# even deletion reference
even = np.full(len(h), int(round(72 / len(h))))
ge = h.copy(); ge["cand"] = even
ge["DC"] = ge.DC - even; ge["Mye"] = ge.Mye - even
ge["dc_of_mye"] = ge.DC / ge.Mye
ge["immune_lymphoid_logratio"] = np.log((ge.lymphoid + 0.5) / (ge.Mye + 0.5))
xe = four_design(ge, ref="cDC2"); me = sm.OLS(zrank(ge.TIL), xe).fit()
res["A2_even"] = contrast(me, xe, "pDC")

# deletion burden vs sTIL
res["A2_burden_corr"] = dict(spearman=float(h.cand.corr(h.TIL, method="spearman")),
                             n_affected=int((h.cand > 0).sum()),
                             max_per_patient=int(h.cand.max()))

# ---------- A3 pooled 76 ----------
p = d.copy()
p["y"] = p.groupby("group").TIL.transform(zrank)
p["dcm"] = p.groupby("group").dc_of_mye.transform(zrank)
xp = base_cov(p); xp["dc_of_mye"] = p["dcm"]
for s in ["pDC", "cDC1", "mDC"]:
    xp[s] = p[s] / p.DC * 10
mp = sm.OLS(p.y, xp).fit()
# same model with a group main effect, to expose collinearity with pDC share
xp2 = xp.copy(); xp2["heldout"] = p.group.eq("same_trial_heldout").astype(float)
mp2 = sm.OLS(p.y, xp2).fit()
res["A3_pooled"] = dict(n=len(p), rank=int(np.linalg.matrix_rank(xp2)), df=int(mp2.df_resid),
                        common_beta_no_group=float(mp.params["pDC"]),
                        common_beta_with_group=float(mp2.params["pDC"]),
                        lo_no_group=float(mp.conf_int().loc["pDC", 0]),
                        hi_no_group=float(mp.conf_int().loc["pDC", 1]),
                        lo_with_group=float(mp2.conf_int().loc["pDC", 0]),
                        hi_with_group=float(mp2.conf_int().loc["pDC", 1]),
                        group_term=float(mp2.params["heldout"]))
# interaction (fully interacted model: group-specific intercepts and all slopes)
cols = [c for c in xp2.columns if c not in ("heldout",)]
Xd = xp2[cols].mul(1 - xp2.heldout, axis=0)
Xh = xp2[cols].mul(xp2.heldout, axis=0)
Xi = pd.concat([Xd, Xh], axis=1)
Xi.columns = ["D_" + c for c in cols] + ["H_" + c for c in cols]
mi = sm.OLS(p.y, Xi).fit()
v = np.zeros(Xi.shape[1]); v[Xi.columns.get_loc("H_pDC")] = 1; v[Xi.columns.get_loc("D_pDC")] = -1
b_diff = float(v @ mi.params)
se_diff = float(np.sqrt(v @ mi.cov_params() @ v))
tdf = int(mi.df_resid); tcrit = t.ppf(0.975, tdf)
res["A3_interaction"] = dict(beta=b_diff, se=se_diff, lo=b_diff - tcrit * se_diff,
                             hi=b_diff + tcrit * se_diff, df=tdf,
                             discovery=float(mi.params["D_pDC"]), heldout=float(mi.params["H_pDC"]))
res["A3_chem_by_group"] = pd.crosstab(p.chemistry, p.group).to_dict()
print("A3", res["A3_pooled"], res["A3_interaction"])

# ---------- A4 overfitting ----------
def adj_r2(m, x): return float(1 - (1 - m.rsquared) * (len(x) - 1) / (len(x) - x.shape[1] - 1))
def loo_r2(yv, xv):
    pred = np.zeros(len(yv))
    for i in range(len(yv)):
        idx = np.arange(len(yv)) != i
        mm = sm.OLS(yv[idx], xv.iloc[idx]).fit()
        pred[i] = float(xv.iloc[i] @ mm.params)
    sse = np.sum((yv - pred) ** 2); sst = np.sum((yv - yv.mean()) ** 2)
    return float(1 - sse / sst)

x0 = base_cov(h); x0["dc_of_mye"] = zrank(h.dc_of_mye)
m0 = sm.OLS(y, x0).fit()
x1 = x0.copy(); x1["pdc_share"] = h.pdc_of_dc
m1 = sm.OLS(y, x1).fit()
res["A4_nested"] = {
    "M0": dict(R2=float(m0.rsquared), adj=adj_r2(m0, x0), loo=loo_r2(y, x0), p=int(x0.shape[1])),
    "M1": dict(R2=float(m1.rsquared), adj=adj_r2(m1, x1), loo=loo_r2(y, x1), p=int(x1.shape[1])),
    "Mfull": dict(R2=float(m.rsquared), adj=adj_r2(m, x), loo=loo_r2(y, x), p=int(x.shape[1])),
}
res["A4_null_expect"] = float(11 / (len(h) - 1))  # E[R2] approx p/(n-1) for noise predictors

# permutation test of the contrast (ref cDC2)
rng2 = np.random.default_rng(20261203)
obs_b = float(m.params["pDC"])
perm_b = []
for _ in range(10000):
    yp = rng2.permutation(y)
    perm_b.append(float(sm.OLS(yp, x).fit().params["pDC"]))
perm_b = np.array(perm_b)
res["A4_permutation"] = dict(observed=obs_b, draws=len(perm_b),
                             p_two_sided=float((np.sum(np.abs(perm_b) >= abs(obs_b)) + 1) / (len(perm_b) + 1)),
                             p_one_sided_positive=float((np.sum(perm_b >= obs_b) + 1) / (len(perm_b) + 1)))
print("A4", res["A4_nested"], res["A4_permutation"])

# influence
infl = m.get_influence()
res["A4_influence"] = dict(max_cooks=float(infl.cooks_distance[0].max()),
                           max_leverage=float(infl.hat_matrix_diag.max()),
                           max_leverage_patient=str(h.index[int(np.argmax(infl.hat_matrix_diag))]))
print("infl", res["A4_influence"])

# ---------- A5 Fig4b exact tests ----------
prog = pd.read_csv(PROG, sep="\t")
prog = prog.drop(columns=[c for c in prog.columns if c.startswith("Unnamed")])
out5 = {}
for anchor in ["cDC2_supported", "author_pDC"]:
    cand = prog[prog["group"].eq("pDC_four")].set_index("patient")
    anch = prog[prog["group"].eq(anchor)].set_index("patient")
    common = cand.index.intersection(anch.index)
    # same >=3 cells in both groups rule as the documented comparison
    keep = [pt for pt in common if cand.loc[pt, "n_cells"] >= 3 and anch.loc[pt, "n_cells"] >= 3]
    for program in ["DC2", "AS_DC", "pDC"]:
        diff = cand.loc[keep, program].astype(float) - anch.loc[keep, program].astype(float)
        diff = diff.dropna()
        n = len(diff); pos = int((diff > 0).sum()); neg = int((diff < 0).sum())
        nz = diff[diff != 0]
        p_sign = float(binomtest(pos, n, 0.5).pvalue) if n else None
        try:
            p_w = float(wilcoxon(nz, method="exact").pvalue) if len(nz) >= 1 else None
        except Exception:
            p_w = None
        out5[f"{anchor}|{program}"] = dict(n=n, pos=pos, neg=neg, median=float(diff.median()),
                                           sign_p=p_sign, wilcoxon_p=p_w,
                                           min_two_sided=float(2 * 0.5 ** n) if n else None)
res["A5_fig4b"] = out5
print("A5", json.dumps(out5, ensure_ascii=False, indent=1))

# ---------- A6 Fig4a trend ----------
dep = pd.read_csv(DEPTH, sep="\t")
dep = dep[dep.original_cDC2 > 0].copy()
dep["rate"] = dep.cDC2_positive / dep.original_cDC2
dep["q"] = dep.depth_quartile.astype(float)
X = sm.add_constant(dep[["q"]])
gee = sm.GLM(dep.rate, X, family=sm.families.Binomial(), var_weights=dep.original_cDC2.values)
gf = gee.fit(cov_type="cluster", cov_kwds={"groups": dep.donor_id})
res["A6_fig4a_trend"] = dict(beta_per_quartile=float(gf.params["q"]),
                             se=float(gf.bse["q"]),
                             lo=float(gf.params["q"] - 1.96 * gf.bse["q"]),
                             hi=float(gf.params["q"] + 1.96 * gf.bse["q"]),
                             OR=float(np.exp(gf.params["q"])),
                             n_patients=int(dep.donor_id.nunique()), n_strata=len(dep))
# paired Q1 vs Q4, all cells and the >=3-cells-in-both-ends subset
def paired_q1q4(frame):
    piv = frame.pivot_table(index="donor_id", columns="depth_quartile", values="rate")
    if 1 not in piv.columns or 4 not in piv.columns:
        return None
    both = piv[[1, 4]].dropna()
    d = both[4] - both[1]
    return dict(n=len(both), higher=int((d > 0).sum()), lower=int((d < 0).sum()),
                ties=int((d == 0).sum()), median_diff=float(d.median()),
                sign_p=float(binomtest(int((d > 0).sum()), len(both), 0.5).pvalue),
                wilcoxon_p=float(wilcoxon(d, method="exact").pvalue) if len(both) else None)
res["A6_q1_q4"] = paired_q1q4(dep)
res["A6_q1_q4_ge3"] = paired_q1q4(dep[dep.original_cDC2 >= 3])
print("A6", res["A6_fig4a_trend"], res.get("A6_q1_q4"))

with open(OUT + "/sensitivity_results.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1, default=str)
print("\nWROTE", OUT + "/sensitivity_results.json")
