from pathlib import Path
from datetime import datetime,timezone
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import statsmodels.api as sm

root=Path.cwd()
src=root/"outputs/breast_batch45"
base=root/"outputs/ARTEMIS_four_compartment_TIL_discovery_20261104"
o=base/"pDC_same_trial_new_patients_20261105"
o.mkdir(exist_ok=True)
def save(name, data):
    (o/name).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf8")
def read(path):
    return pd.read_csv(path,sep="\t")
if not (o/"protocol.json").exists():
    save("protocol.json",{
    "locked_utc":datetime.now(timezone.utc).isoformat(),
    "question":"Does a higher within-DC pDC share track higher pathology sTIL in ARTEMIS patients not in the original discovery under a common immune-compartment adjustment?",
    "original_trial":"https://pmc.ncbi.nlm.nih.gov/articles/PMC13293894/; released version e94bd3cc-6271-424a-baac-12f8eb320a0e",
    "nearest_prior":"https://doi.org/10.3390/cancers12113342; bulk xCell estimates rather than single-cell DC counts paired with pathology",
    "cohorts":"No overlap. Original corrected 37 donors fixed; 35 meet common coverage. Remaining 41 are held-out same-trial, same-release donors. Fit separately. They are not an external cohort and generally have absent stromal capture.",
    "eligibility":"Pretreatment author TNBC, IDC, valid grade/T stage/storage/chemistry/pathology sTIL, >=20 myeloid, >=20 lymphoid and >=20 DC. Zero pDC retained if otherwise eligible. No pooling, outcome-based selection or tissue-composition zero imputation.",
    "definitions":"Author DC = pDC+cDC1+cDC2+mDC; DC burden = all DC / all Mye; state = pDC / all DC; lymphoid = author T/NK+B; lymphoid control = log((lymphoid+0.5)/(Mye+0.5)).",
    "outcome":"Pathology sTIL ranks, standardized within each set. Literal <5 and valid numeric below 5 tied; genuinely missing remains missing.",
    "models":"Common clinical/immune baseline: grade, T stage T2 and T3/T4, fresh/cryo, chemistry categories, immune lymphoid log-ratio. Baseline plus standardized rank of total DC share, then add standardized rank of within-DC pDC share. OLS with HC3 t 95% intervals, same formula, one targeted state.",
    "checks":"Separate readouts and effects, rank and leverage checks, leave-one-patient point estimates with reranking. Partial rank correlation and in-sample R2 change descriptive. No new state screen. Descriptive comparison, no heterogeneity inference from two confidence intervals.",
    "decision":"Support continuation if discovery-comparator pDC slope positive, new patients' 95% interval entirely above zero and all 41 leave-one estimates positive. If point estimate positive but uncertain report directional compatibility only; reversal is lack of directional replication. No rewriting the decision after fitting.",
    "new_data_download":False,"spatial":False})

raw=read(src/"batch45_ARTEMIS_全部患者作者细胞状态覆盖.tsv")
assert raw.n_cells.sum()==427823 and raw.donor_id.nunique()==101
assert not raw[["donor_id","author_cell_type","cell_state"]].duplicated().any()
types=raw.pivot_table(index="donor_id",columns="author_cell_type",values="n_cells",aggfunc="sum",fill_value=0)
types["lymphoid"]=types["T"]+types.B
types["stromal"]=types.Fibro+types.Endo+types.Peri
dc_states=["pDC","cDC1","cDC2","mDC"]
assert raw.loc[raw.cell_state.isin(dc_states),"author_cell_type"].eq("Mye").all()
dc=raw[raw.cell_state.isin(dc_states)].pivot_table(index="donor_id",columns="cell_state",values="n_cells",aggfunc="sum",fill_value=0).reindex(types.index,fill_value=0)
dc["DC"]=dc[dc_states].sum(axis=1)
clin=read(src/"batch45_ARTEMIS_clinical_实际作者表.tsv").set_index("Patient_ID")
meta=read(src/"batch45_ARTEMIS_scRNA_metrics_实际作者表.tsv").set_index("Patient_ID")
d=types.join(dc,validate="one_to_one").join(clin[["histology","grade","T stage","TIL score","has_scRNA"]],validate="one_to_one")
d=d.join(meta[["scRNA_material","chemistry"]],validate="one_to_one")
assert d.has_scRNA.eq("yes").all() and d.pDC.le(d.DC).all() and d.DC.le(d.Mye).all()
old=read(base/"missing_TIL_correction/patients.tsv").set_index("donor_id")
assert len(old)==37 and old.index.is_unique and old.index.isin(d.index).all()
raw_til=d["TIL score"].astype("string").str.strip()
til=pd.to_numeric(raw_til.replace("<5","2.5"),errors="coerce")
assert raw_til[raw_til.notna() & til.isna()].empty
d["TIL"]=til.mask(til.notna()&til.lt(5),2.5)
assert d.loc[til.isna(),"TIL"].isna().all() and np.allclose(d.loc[old.index,"TIL"],old.TIL)
gates={
    "not_IDC":~d.histology.eq("IDC"),"TIL_missing_or_invalid":~d.TIL.between(0,100).fillna(False),
    "missing_clinical_covariate":~d.grade.isin([2,3])|~d["T stage"].isin(["T1","T2","T3","T4"]),
    "missing_technical_covariate":~d.scRNA_material.isin(["cryo","fresh"])|~d.chemistry.isin(["3' v2","3' v3","NextGem 3' v3.1"]),
    "insufficient_immune_or_DC":~d[["Mye","lymphoid","DC"]].ge(20).all(axis=1)}
d["exclusion"]=[";".join(k for k,v in gates.items() if v.loc[i]) for i in d.index]
d["group"]=np.where(d.index.isin(old.index),"discovery_common","same_trial_heldout")
d.to_csv(o/"eligibility.tsv",sep="\t")
f=d[d.exclusion.eq("")].copy()
assert f.group.value_counts().to_dict()=={"same_trial_heldout":41,"discovery_common":35}
assert f.loc[f.group.eq("same_trial_heldout"),"stromal"].eq(0).sum()==40
f["dc_of_mye"]=f.DC/f.Mye
f["pdc_of_dc"]=f.pDC/f.DC
f["immune_lymphoid_logratio"]=np.log((f.lymphoid+.5)/(f.Mye+.5))
f.to_csv(o/"patient_inputs.tsv",sep="\t")
def zrank(s):
    r=rankdata(s)
    assert r.std()>0
    return (r-r.mean())/r.std()
def make_design(h,terms):
    X=pd.DataFrame({"intercept":1.,"grade3":h.grade.eq(3).astype(float),
                    "T2":h["T stage"].eq("T2").astype(float),"T3_or_T4":h["T stage"].isin(["T3","T4"]).astype(float),
                    "fresh":h.scRNA_material.eq("fresh").astype(float),
                    "chemistry_v2":h.chemistry.eq("3' v2").astype(float),
                    "chemistry_v3_1":h.chemistry.eq("NextGem 3' v3.1").astype(float),
                    "immune_lymphoid_logratio":h.immune_lymphoid_logratio})
    X=X.loc[:,X.nunique().gt(1)|X.columns.isin(["intercept"])]
    for term in terms:
        X[term]=zrank(h[term])
    assert np.linalg.matrix_rank(X)==X.shape[1]
    return X
def resid(X,y):
    return y-X@np.linalg.lstsq(X,y,rcond=None)[0]
spec={"DC_only":["dc_of_mye"],"DC_and_pDC":["dc_of_mye","pdc_of_dc"]}
estimates=[]; loo=[]; summary={}
for cohort,h in f.groupby("group",sort=False):
    r2={}
    for key,terms in spec.items():
        X=make_design(h,terms)
        y=zrank(h.TIL)
        m=sm.OLS(y,X)
        ordinary=m.fit()
        lev=ordinary.get_influence().hat_matrix_diag
        has_hc3 = bool(max(lev)<1-1e-8)
        mod = m.fit(cov_type="HC3", use_t=True) if has_hc3 else ordinary
        ci = mod.conf_int() if has_hc3 else None
        r2[key]=float(mod.rsquared)
        for term in terms:
            A=X.drop(columns=term).to_numpy()
            u=resid(A,X[term].to_numpy()); v=resid(A,y)
            assert np.isclose(u@v/(u@u),mod.params[term])
            row={"cohort":cohort,"model":key,"term":term,"n":len(h),"df":int(mod.df_resid),
                 "beta":float(mod.params[term]),"lo95":float(ci.loc[term,0]) if has_hc3 else None,"hi95":float(ci.loc[term,1]) if has_hc3 else None,
                 "partial_r":float(np.corrcoef(u,v)[0,1]),"max_leverage":float(max(lev))}
            assert np.isfinite([value for value in list(row.values())[3:] if value is not None]).all()
            assert has_hc3 or cohort=="discovery_common"
            estimates.append(row)
    vals=[]
    for patient in h.index:
        reduced=h.drop(patient)
        X=make_design(reduced,spec["DC_and_pDC"])
        beta=float(np.linalg.lstsq(X.to_numpy(),zrank(reduced.TIL),rcond=None)[0][-1])
        vals.append(beta)
        loo.append({"cohort":cohort,"left_out":patient,"pDC_beta":beta})
    summary[cohort]={"n":len(h),"no_stromal_capture":int(h.stromal.eq(0).sum()),
        "pDC_and_other_DC_detected":int((h.pDC.gt(0)&h.DC.gt(h.pDC)).sum()),
        "main":estimates[-1],"r2_gain_in_sample":r2["DC_and_pDC"]-r2["DC_only"],
        "loo_positive":sum(v>0 for v in vals),"loo_min_max":[min(vals),max(vals)]}
pd.DataFrame(estimates).to_csv(o/"estimates.tsv",sep="\t",index=False)
pd.DataFrame(loo).to_csv(o/"leave_one_patient.tsv",sep="\t",index=False)
a=summary["discovery_common"]; b=summary["same_trial_heldout"]
summary["passes"]=a["main"]["beta"]>0 and b["main"]["lo95"]>0 and b["loo_positive"]==41
summary["finished_utc"]=datetime.now(timezone.utc).isoformat()
save("results.json",summary)
print(json.dumps(summary,ensure_ascii=False,indent=2))


