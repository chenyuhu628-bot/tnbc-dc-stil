"""Absolute-count NB GLM with offset for the ARTEMIS pDC-cDC2 sensitivity.

Pre-specified in NB_offset_拟合前方案.md (2026-12-03). Frozen patient tables only.
Outputs: results/NB_offset_results.tsv and results/NB_offset_summary.json
"""
import json
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata, chi2

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
PAT = ROOT + "/outputs/ARTEMIS_four_compartment_TIL_discovery_20261104/pDC_same_trial_new_patients_20261105/patient_inputs.tsv"
OUT = ROOT + "/work/TNBC_review_P0_20261203/results"
RNG = np.random.default_rng(20261203)

d = pd.read_csv(PAT, sep="\t")

def zrank(s):
    r = rankdata(s); return (r - r.mean()) / r.std()

def add_cov(g):
    x = pd.DataFrame({
        "const": 1.0,
        "grade3": g.grade.eq(3).astype(float),
        "T2": g["T stage"].eq("T2").astype(float),
        "T3_or_T4": g["T stage"].isin(["T3", "T4"]).astype(float),
        "fresh": g.scRNA_material.eq("fresh").astype(float),
        "chem_v2": g.chemistry.eq("3' v2").astype(float),
        "chem_v3_1": g.chemistry.eq("NextGem 3' v3.1").astype(float),
        "logratio": g.immune_lymphoid_logratio.astype(float),
    }, index=g.index)
    return x

def fit_nb(y, X, offset):
    last = None
    for method in ["bfgs", "nm"]:
        try:
            m = sm.NegativeBinomial(y, X, offset=offset).fit(disp=0, maxiter=3000, method=method)
            last = m
            if m.mle_retvals.get("converged", False):
                return m
        except Exception as e:
            last = e
    return last

def nb_row(dataset, scale, model, outcome, role, offset_name, y, X, offset, boot=None):
    n = len(y)
    m = fit_nb(y, X, offset)
    row = dict(dataset=dataset, n=n, scale=scale, model=model, outcome=outcome, role=role,
               offset=offset_name, beta=np.nan, se=np.nan, IRR=np.nan, IRR_lo=np.nan, IRR_hi=np.nan,
               p=np.nan, se_hc3=np.nan, IRR_hc3_lo=np.nan, IRR_hc3_hi=np.nan, p_hc3=np.nan,
               alpha=np.nan, theta=np.nan, converged=False, aic_nb=np.nan, aic_pois=np.nan,
               disp_pois=np.nan, lr_p_boundary=np.nan, boot_lo=np.nan, boot_hi=np.nan, note="")
    if isinstance(m, Exception) or m is None:
        row["note"] = "fit_failed"
        return row
    try:
        b = float(m.params.get("sTIL", m.params.iloc[1]))
        se = float(m.bse.get("sTIL", m.bse.iloc[1]))
        row.update(beta=b, se=se, IRR=np.exp(b), IRR_lo=np.exp(b - 1.96 * se), IRR_hi=np.exp(b + 1.96 * se),
                   p=float(m.pvalues.get("sTIL", m.pvalues.iloc[1])), converged=bool(m.mle_retvals.get("converged", False)),
                   aic_nb=float(m.aic))
        alpha = float(m.params.get("alpha", np.nan))
        row["alpha"] = alpha; row["theta"] = 1.0 / alpha if alpha and alpha > 0 else np.nan
        try:
            alpha_fix = max(alpha, 1e-8)
            g = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha_fix), offset=offset).fit(cov_type="HC3")
            b2 = float(g.params.get("sTIL", g.params.iloc[1])); se2 = float(g.bse.get("sTIL", g.bse.iloc[1]))
            row.update(se_hc3=se2, IRR_hc3_lo=np.exp(b2 - 1.96 * se2), IRR_hc3_hi=np.exp(b2 + 1.96 * se2),
                       p_hc3=float(g.pvalues.get("sTIL", g.pvalues.iloc[1])))
        except Exception:
            row["note"] = (row["note"] + " hc3_failed").strip()
        try:
            po = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit()
            row["aic_pois"] = float(po.aic); row["disp_pois"] = float(po.pearson_chi2 / po.df_resid)
            lr = 2 * (m.llf - po.llf)
            row["lr_p_boundary"] = float(0.5 * chi2.sf(max(lr, 0), 1)) if lr > 0 else 1.0
        except Exception:
            pass
        if boot is not None:
            row["boot_lo"], row["boot_hi"] = boot
    except Exception as e:
        row["note"] = "extract_failed:" + type(e).__name__
    return row

def design_for(scale, model, g, with_group=False):
    s = g.TIL / 10.0 if scale == "raw" else g.groupby("__grp").TIL.transform(zrank)
    x = add_cov(g)
    x["sTIL"] = s
    if model == "min":
        keep = ["const", "sTIL"]
    elif model == "min_lr":
        keep = ["const", "sTIL", "logratio"]
    else:
        keep = ["const", "sTIL", "logratio", "grade3", "T2", "T3_or_T4", "fresh", "chem_v2", "chem_v3_1"]
    x = x[keep]
    if with_group:
        x["group_heldout"] = g.group.eq("same_trial_heldout").astype(float)
    return x

rows = []
OUTCOMES = {"pDC": "primary", "cDC2": "primary", "DC": "secondary", "cDC1": "exploratory", "mDC": "exploratory"}

datasets = {
    "heldout41": d[d.group.eq("same_trial_heldout")].copy(),
    "discovery35": d[d.group.eq("discovery_common")].copy(),
    "pooled76": d.copy(),
}

for ds, g in datasets.items():
    g["__grp"] = g.group
    for scale in ["raw", "rank"]:
        for model in ["min", "min_lr", "full"]:
            if ds == "pooled76" and model == "full":
                continue  # pre-specified pooled models are min / min_lr
            X = design_for(scale, model, g, with_group=(ds == "pooled76"))
            for out, role in OUTCOMES.items():
                y = g[out].astype(float).values
                off = np.log(g.Mye.astype(float).values)
                rows.append(nb_row(ds, scale, model + ("_grp" if ds == "pooled76" else ""), out, role,
                                   "logMye", y, X, off))

# ---------- offset variants (41, min, raw) ----------
g = datasets["heldout41"]; g["__grp"] = g.group
X = design_for("raw", "min", g)
for out in ["pDC", "cDC2", "DC", "cDC1", "mDC"]:
    y = g[out].astype(float).values
    rows2 = []
    for name, off in [
        ("logMye", np.log(g.Mye.values)),
        ("logMyePlusLymph", np.log((g.Mye + g.lymphoid).values)),
        ("logDC", np.log(g.DC.values)),
    ]:
        if out == "DC" and name == "logDC":
            continue
        rows2.append(nb_row("heldout41", "raw", "min", out, OUTCOMES[out], name, y, X, off))
    # free log(Mye), no offset
    Xf = X.copy(); Xf["logMye_free"] = np.log(g.Mye.values)
    rows2.append(nb_row("heldout41", "raw", "min", out, OUTCOMES[out], "free_logMye", y, Xf, np.zeros(len(y))))
    rows.extend(rows2)

df = pd.DataFrame(rows)

# ---------- bootstrap (41, min, raw, pDC/cDC2/DC) ----------
boot_res = {}
for out in ["pDC", "cDC2", "DC"]:
    y = g[out].astype(float).values; off = np.log(g.Mye.values); Xb = X.reset_index(drop=True)
    betas = []
    fails = 0
    for b in range(int(os.environ.get("BOOT_DRAWS", "2000"))):
        idx = RNG.integers(0, len(y), len(y))
        mb = fit_nb(y[idx], Xb.iloc[idx], off[idx])
        if isinstance(mb, Exception) or mb is None:
            fails += 1; continue
        try:
            betas.append(float(mb.params["sTIL"]))
        except Exception:
            fails += 1
    betas = np.array(betas)
    boot_res[out] = dict(draws=len(betas), fails=fails,
                         lo=float(np.percentile(betas, 2.5)), hi=float(np.percentile(betas, 97.5)),
                         median=float(np.median(betas)))
    df = pd.concat([df, pd.DataFrame([dict(dataset="heldout41", n=len(y), scale="raw", model="min_boot",
                                           outcome=out, role=OUTCOMES[out], offset="logMye", beta=np.nan,
                                           se=np.nan, IRR=np.nan, IRR_lo=np.nan, IRR_hi=np.nan, p=np.nan,
                                           se_hc3=np.nan, IRR_hc3_lo=np.nan, IRR_hc3_hi=np.nan, p_hc3=np.nan,
                                           alpha=np.nan, theta=np.nan, converged=True, aic_nb=np.nan, aic_pois=np.nan,
                                           disp_pois=np.nan, lr_p_boundary=np.nan,
                                           boot_lo=np.exp(boot_res[out]["lo"]), boot_hi=np.exp(boot_res[out]["hi"]),
                                           note=f"boot_draws={len(betas)} fails={fails}")])], ignore_index=True)

# ---------- binomial balance + negative controls (41) ----------
binom_rows = []
def binom_row(pair, success_label, role, model, name):
    y = g[success_label] / pair
    Xb = sm.add_constant(pd.DataFrame({"sTIL": g.TIL / 10.0}, index=g.index))
    if model == "min_lr":
        Xb["logratio"] = g.immune_lymphoid_logratio.values
    glm = sm.GLM(y, Xb, family=sm.families.Binomial(), var_weights=pair.values).fit()
    glmH = sm.GLM(y, Xb, family=sm.families.Binomial(), var_weights=pair.values).fit(cov_type="HC3")
    disp = float(glm.pearson_chi2 / glm.df_resid)
    b = float(glm.params["sTIL"]); se = float(glm.bse["sTIL"])
    se_q = se * np.sqrt(max(disp, 1.0))
    se_h = float(glmH.bse["sTIL"])
    return dict(dataset="heldout41", n=len(g), scale="raw", model="binom_" + model,
                outcome=name,
                role=role, offset="none", beta=b, se=se, IRR=float(np.exp(b)),
                IRR_lo=float(np.exp(b - 1.96 * se_h)), IRR_hi=float(np.exp(b + 1.96 * se_h)),
                p=float(glm.pvalues["sTIL"]),
                se_hc3=se_h, IRR_hc3_lo=float(np.exp(b - 1.96 * se_h)), IRR_hc3_hi=float(np.exp(b + 1.96 * se_h)),
                p_hc3=float(glmH.pvalues["sTIL"]), alpha=np.nan, theta=np.nan, converged=True,
                aic_nb=np.nan, aic_pois=np.nan, disp_pois=disp, lr_p_boundary=np.nan,
                boot_lo=np.nan, boot_hi=np.nan,
                note=f"OR={np.exp(b):.3f} HC3_CI=({np.exp(b-1.96*se_h):.3f},{np.exp(b+1.96*se_h):.3f}) quasi_P={2*(1-__import__('scipy.stats',fromlist=['norm']).norm.cdf(abs(b/se_q))):.4f} quasi_CI=({np.exp(b-1.96*se_q):.3f},{np.exp(b+1.96*se_q):.3f}) disp={disp:.2f}")

g = datasets["heldout41"]; g["__grp"] = g.group
binom_rows.append(binom_row(g.pDC + g.cDC2, "pDC", "primary", "min", "pDC_vs_cDC2"))
binom_rows.append(binom_row(g.pDC + g.cDC2, "pDC", "primary", "min_lr", "pDC_vs_cDC2"))
binom_rows.append(binom_row(g.cDC1 + g.cDC2, "cDC1", "negative_control", "min", "cDC1_vs_cDC2"))
binom_rows.append(binom_row(g.pDC + g.cDC1, "pDC", "negative_control", "min", "pDC_vs_cDC1"))
df = pd.concat([df, pd.DataFrame(binom_rows)], ignore_index=True)

df.to_csv(OUT + "/NB_offset_results.tsv", sep="\t", index=False, encoding="utf-8")
summary = dict(boot=boot_res, n_rows=len(df), failed=int(df.note.str.contains("fit_failed|extract_failed", na=False).sum()))
with open(OUT + "/NB_offset_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
print("rows", len(df), "failed", summary["failed"])
print(df[df.model.isin(["min", "min_lr"]) & df.scale.eq("raw")][["dataset", "model", "outcome", "n", "beta", "IRR", "IRR_lo", "IRR_hi", "p", "alpha", "converged", "disp_pois"]].to_string(index=False))
