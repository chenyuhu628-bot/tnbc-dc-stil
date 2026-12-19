from pathlib import Path
from datetime import datetime,timezone
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import statsmodels.api as sm

base=Path.cwd()/"outputs/ARTEMIS_four_compartment_TIL_discovery_20261104"
src=base.parent/"breast_batch45/batch45_ARTEMIS_全部患者作者细胞状态覆盖.tsv"
prior=base/"missing_TIL_correction"
out=base/"pDC_vs_total_DC"
out.mkdir(exist_ok=True)
def save(name,obj):
    (out/name).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
if (out/"protocol.json").exists():
    raise SystemExit("Existing locked analysis.")
save("protocol.json",{
    "locked_utc":datetime.now(timezone.utc).isoformat(),
    "question":"At similar captured DC and overall TME composition, does a higher share of pDC within DC correspond to higher pathology stromal TIL?",
    "scope":"Same corrected ARTEMIS 37 untreated TNBC IDC patients. One post-discovery candidate and one primary contrast. No external validation, new genes, newly selected states, download or spatial.",
    "sources":["Oshi et al. https://doi.org/10.3390/cancers12113342 Sections 2.4–2.5, Figures 4–5 and Methods 4.1–4.2; TCGA/METABRIC bulk RNA-based xCell and CYT, contrasting pDC and cDC.",
               "Yan et al. https://pmc.ncbi.nlm.nih.gov/articles/PMC13293894/ Fig. 4a and Methods, ARTEMIS existing DC states and treatment-naive primary tumors."],
    "definitions":"All DC = author Mye states pDC, cDC1, cDC2 and mDC; total DC readout = all DC / all Mye cells. Within DC readout = pDC / all DC. Use standardized ranks of both exposures and pathology TIL. Clinical and capture-composition baseline from corrected discovery, including total lymphoid capture.",
    "coverage":"All same 37 donors, exact myeloid denominator, no zero total DC, pDC and other DC both detected in >=25 donors. No switching cases to repair a failed gate.",
    "models":"Baseline; baseline + DC/Myeloid; baseline + DC/Myeloid + pDC/DC. Separately reconstruct corrected original pDC/Mye result. Main added coefficient via OLS HC3 t CI and partial rank correlation. Use same covariates and 37 patients. Leave-one-patient slopes rerank; no patient deletion. Fixed sensitivity: unranked standardized smoothed log-odds for both DC readouts, same ranked TIL and controls.",
    "advance":"Conditional pDC estimate positive, 95% CI entirely positive, partial r>=0.35, all leave-one slopes positive, and the fixed log-odds sensitivity slope positive. This is within-discovery evidence only. If fails, report bounded result and end this fixed set of candidates.",
    "wall_budget_minutes":120
})
d=pd.read_csv(prior/"patients.tsv",sep="\t").set_index("donor_id")
raw=pd.read_csv(src,sep="\t")
assert raw.n_cells.sum()==427823 and len(d)==37 and d.index.is_unique and d["TIL score"].notna().all()
raw=raw[raw.donor_id.isin(d.index)]
assert not raw[["donor_id","author_cell_type","cell_state"]].duplicated().any()
dc=["pDC","cDC1","cDC2","mDC"]
assert set(raw.loc[raw.cell_state.isin(dc),"author_cell_type"])=={"Mye"}
def tally(mask):
    return raw[mask].groupby("donor_id").n_cells.sum().reindex(d.index,fill_value=0)
d["mye"]=tally(raw.author_cell_type.eq("Mye"))
d["dc"]=tally(raw.cell_state.isin(dc))
d["pdc"]=tally(raw.cell_state.eq("pDC"))
assert d.mye.eq(d.myeloid).all() and d.dc.le(d.mye).all() and d.pdc.le(d.dc).all()
assert d.dc.gt(0).all() and (d.pdc.gt(0)&d.dc.gt(d.pdc)).sum()>=25
d["dc_of_mye"]=d.dc/d.mye
d["pdc_of_dc"]=d.pdc/d.dc
d["pdc_of_mye"]=d.pdc/d.mye
d["logit_dc"]=np.log((d.dc+.5)/(d.mye-d.dc+.5))
d["logit_pdc"]=np.log((d.pdc+.5)/(d.dc-d.pdc+.5))
d.to_csv(out/"patient_readouts.tsv",sep="\t")
def z(x):
    return (x-np.mean(x))/np.std(x)
def design(f,keys,sensitivity=False):
    X=pd.DataFrame({"intercept":1.,"grade3":f.grade.eq(3).astype(float),
                    "T2":f["T stage"].eq("T2").astype(float),"T3_or_T4":f["T stage"].isin(["T3","T4"]).astype(float),
                    "fresh":f.scRNA_material.eq("fresh").astype(float),
                    "chemistry_v2":f.chemistry.eq("3' v2").astype(float),
                    "chemistry_v3_1":f.chemistry.eq("NextGem 3' v3.1").astype(float)})
    for c in ("stromal","myeloid","lymphoid"):
        X["log_ratio_"+c]=np.log((f[c]+.5)/(f.epithelial+.5))
    X=X.loc[:,X.nunique().gt(1)|X.columns.isin(["intercept"])]
    for k in keys:
        X[k]=z(f[k].to_numpy() if sensitivity else rankdata(f[k]))
    assert np.linalg.matrix_rank(X)==X.shape[1]
    return X
def resid(X,u):
    return u-X@np.linalg.lstsq(X,u,rcond=None)[0]
models={"baseline":[],"original":["pdc_of_mye"],"dc_only":["dc_of_mye"],
        "main":["dc_of_mye","pdc_of_dc"],"log_odds_sensitivity":["logit_dc","logit_pdc"]}
est=[]; fs=[]
for name,terms in models.items():
    X=design(d,terms,name=="log_odds_sensitivity")
    y=z(rankdata(d.TIL))
    m=sm.OLS(y,X)
    lev=float(m.fit().get_influence().hat_matrix_diag.max())
    assert lev<1-1e-8
    r=m.fit(cov_type="HC3",use_t=True)
    ci=r.conf_int()
    fs.append({"model":name,"n":len(d),"r2":float(r.rsquared),"max_leverage":lev})
    for k in terms:
        F=X.drop(columns=k).to_numpy()
        u=resid(F,X[k].to_numpy()); v=resid(F,y)
        assert np.isclose(u@v/(u@u),r.params[k])
        est.append({"model":name,"term":k,"beta":float(r.params[k]),"low95":float(ci.loc[k,0]),"high95":float(ci.loc[k,1]),"p":float(r.pvalues[k]),"partial_r":float(np.corrcoef(u,v)[0,1])})
old=pd.read_csv(prior/"all_state_results.tsv",sep="\t").query("state=='pDC'").iloc[0]
assert np.allclose([est[0][k] for k in ("beta","low95","high95","partial_r")],[old[k] for k in ("beta","low95","high95","partial_r")])
pd.DataFrame(est).to_csv(out/"estimates.tsv",sep="\t",index=False)
pd.DataFrame(fs).to_csv(out/"model_fit.tsv",sep="\t",index=False)
loo=[]
for pat in d.index:
    f=d.drop(pat)
    X=design(f,models["main"])
    b=np.linalg.lstsq(X.to_numpy(),z(rankdata(f.TIL)),rcond=None)[0]
    loo.append({"omitted":pat,"pdc_of_dc_beta":float(b[-1])})
pd.DataFrame(loo).to_csv(out/"leave_one.tsv",sep="\t",index=False)
vals=[a["pdc_of_dc_beta"] for a in loo]
main=next(a for a in est if a["model"]=="main" and a["term"]=="pdc_of_dc")
sen=est[-1]
fit={a["model"]:a["r2"] for a in fs}
summary={"n":len(d),"finished_utc":datetime.now(timezone.utc).isoformat(),"both_detected":int((d.pdc.gt(0)&d.dc.gt(d.pdc)).sum()),
         "counts_median":{"pDC":float(d.pdc.median()),"all_DC":float(d.dc.median())},
         "rho_two_exposures":float(np.corrcoef(rankdata(d.dc_of_mye),rankdata(d.pdc_of_dc))[0,1]),
         "dc_only":next(a for a in est if a["model"]=="dc_only"),"main":main,"fixed_sensitivity":sen,
         "leave_one_positive":sum(v>0 for v in vals),"leave_one_min_max":[min(vals),max(vals)],
         "delta_r2":fit["main"]-fit["dc_only"],"passes":bool(main["low95"]>0 and main["partial_r"]>=.35 and min(vals)>0 and sen["beta"]>0)}
save("results.json",summary)
print(json.dumps(summary,ensure_ascii=False,indent=2))

