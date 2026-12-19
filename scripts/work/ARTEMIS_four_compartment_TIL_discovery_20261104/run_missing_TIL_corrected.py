from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

p = Path.cwd() / "outputs"
src = p / "breast_batch45"
o = p / "ARTEMIS_four_compartment_TIL_discovery_20261104" / "missing_TIL_correction"
o.mkdir(exist_ok=True,parents=True)
assay_map = {"Tumor":"epithelial","Fibro":"stromal","Endo":"stromal","Peri":"stromal","Mye":"myeloid","T":"lymphoid","B":"lymphoid"}
lineages = ["epithelial","stromal","myeloid","lymphoid"]
min_common = 35
def utc():
    return datetime.now(timezone.utc).isoformat()
def save(name, data):
    (o/name).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
def read(name):
    return pd.read_csv(src/name, sep="\t")

protocol = o/"protocol.json"
if not protocol.exists():
    save("protocol.json", {
    "locked_utc":utc(),
    "question":"Among pretreatment ARTEMIS TNBC invasive ductal carcinoma patients, which existing TME cell states track variation in pathology stromal TIL beyond captured four-compartment composition?",
    "sources":["https://doi.org/10.1038/s41746-025-01967-7 Fig. 8 and Supplementary Figs. 1–4, discovery across compartments organized around a phenotype","https://pmc.ncbi.nlm.nih.gov/articles/PMC13321644/ Fig. 3B, Fig. 4 and Methods, pathology stromal TIL plus bulk immune signals","https://pmc.ncbi.nlm.nih.gov/articles/PMC13293894/ Fig. 1, Figs. 3–4 and Supplementary Tables 1–2, pretreatment trial cohort and scRNA states"],
    "selection_basis":"Compare clinical data coverage before association. For IDC T1/T2 and >=20 cells in all four compartments, nodal positive n=9. In IDC with all four covered pCR available n=29, and grade 2 n=7. Pathology TIL has 38 overlapping donors and broad support; only TIL will be tested.",
    "cohort":"Only IDC within author ARTEMIS early TNBC pretreatment primary biopsy scRNA dataset e94bd3cc-6271-424a-baac-12f8eb320a0e. Same patients for all fits. Valid grade, T stage, sample storage, chemistry, and TIL. At least 20 captured cells in each of four compartments, at least 35 eligible patients, and at least 6 distinct TIL values. Patient equals inference unit. No pCR or node models.",
    "states":"Existing author fine states only. All nonempty except Unresolved. Pool T and B within lymphoid and Fibro/Endo/Peri within stromal; four state fraction denominators include all captured cells in their compartment including Unresolved. Keep states with at least 5 cells in at least 8 eligible donors, independent of TIL and effect.",
    "outcome":"Rank of pathology TIL (continuous/ordinal, no data-driven split). '<5' is an interval; tie exact values below 5 with this interval and preserve all other exact values. Patient-level pathology linkage; individual scRNA needle core versus histology core not established.",
    "model":"Single common baseline: grade 3 indicator, T2 and T3/4 indicators, cryo/fresh and chemistry, log-ratio of captured stromal/myeloid/lymphoid vs epithelial. Add one z-standardized ranked within-compartment fraction per model. Compute partial rank r and standardized TIL rank effect with HC3 t CI; BH across all eligible states. Refit on leave-one-patient and cryo patients only for diagnostics, no alternate main cohort.",
    "advance_gate":"BH q<=0.10, abs partial r>=0.35, every leave-one direction same and cryo-only same direction with abs partial r>=0.25. These are discovery prioritization rules, not an independent validation. If multiple pass, rank by q then absolute r and assess novelty against source papers, choosing at most one. If none pass, no candidate.",
    "diagnostic_correction":"HC3 was unnecessarily evaluated for subset point diagnostics. A rare 3-prime v2 chemistry level leaves only one patient in cryo and some leave-one subsets, producing unit leverage and undefined HC3 variance. Keep all original covariates, use partial rank r only for point diagnostics as intended, and keep main HC3 unchanged. Fixed before opening main results.",
    "missing_TIL_correction":"Audit of external enrollment overlap found that nullable mask had filled one truly missing pathology TIL with 2.5. Preserve missingness and exclude per originally locked complete-case rule. Recompute original selection procedure and diagnostics. No endpoints, thresholds or modeling changes.",
    "budget_minutes":120, "new_raw_reads":False, "spatial":False})

obs = read("batch45_ARTEMIS_全部患者作者细胞状态覆盖.tsv")
assert obs.n_cells.sum() == 427823 and obs.donor_id.nunique() == 101
assert not obs[["donor_id","author_cell_type","cell_state"]].duplicated().any()
obs["lineage"] = obs.author_cell_type.map(assay_map)
assert obs.lineage.notna().all()
comp = obs.pivot_table(index="donor_id",columns="lineage",values="n_cells",aggfunc="sum",fill_value=0)
clinical = read("batch45_ARTEMIS_clinical_实际作者表.tsv").set_index("Patient_ID")
metrics = read("batch45_ARTEMIS_scRNA_metrics_实际作者表.tsv").set_index("Patient_ID")
assert clinical.index.is_unique and metrics.index.is_unique
d = comp.join(clinical[["histology","grade","T stage","TIL score","has_scRNA"]],validate="one_to_one")
d = d.join(metrics[["scRNA_material","chemistry"]],validate="one_to_one")
assert d.has_scRNA.eq("yes").all()
raw_til = d["TIL score"].astype("string").str.strip()
til = pd.to_numeric(raw_til.replace("<5","2.5"),errors="coerce")
assert raw_til[raw_til.notna() & til.isna()].empty
d["TIL"] = til.mask(til.notna() & til.lt(5),2.5)
assert d.loc[til.isna(),"TIL"].isna().all()
conditions = {"not_IDC":~d.histology.eq("IDC"),"TIL_missing_or_invalid":~d.TIL.between(0,100).fillna(False),
              "grade_or_T_stage_missing":~d.grade.isin([2,3])|~d["T stage"].isin(["T1","T2","T3","T4"]),
              "prep_or_chemistry_missing":~d.scRNA_material.isin(["cryo","fresh"])|d.chemistry.isna(),
              "one_or_more_compartments_lt20":~d[lineages].ge(20).all(axis=1)}
d["exclusion"] = [";".join(k for k,v in conditions.items() if bool(v.loc[i])) for i in d.index]
d.to_csv(o/"cohort_eligibility.tsv",sep="\t")
d = d[d.exclusion.eq("")].sort_index().copy()
assert len(d) >= min_common and d.TIL.nunique() >= 6
d.to_csv(o/"patients.tsv",sep="\t")
counts = obs[obs.donor_id.isin(d.index)].pivot_table(index="donor_id",columns=["lineage","author_cell_type","cell_state"],values="n_cells",aggfunc="sum",fill_value=0).reindex(d.index)
assert np.array_equal(counts.sum(axis=1),d[lineages].sum(axis=1))
ledger, rows = [], []

def ranked(v):
    r = rankdata(v)
    if r.std() == 0:
        raise ValueError("zero variance")
    return (r-r.mean())/r.std()

def baseline(f):
    out = pd.DataFrame({"intercept":1., "grade3":f.grade.eq(3).astype(float),
                        "T2":f["T stage"].eq("T2").astype(float),
                        "T3_or_T4":f["T stage"].isin(["T3","T4"]).astype(float),
                        "fresh":f.scRNA_material.eq("fresh").astype(float),
                        "chemistry_v2":f.chemistry.eq("3' v2").astype(float),
                        "chemistry_v3_1":f.chemistry.eq("NextGem 3' v3.1").astype(float)})
    assert f.chemistry.isin(["3' v2","3' v3","NextGem 3' v3.1"]).all()
    for line in lineages[1:]:
        out["log_ratio_"+line] = np.log((f[line]+.5)/(f.epithelial+.5))
    out = out.loc[:,out.nunique().gt(1) | out.columns.isin(["intercept"])]
    return out

def fit(f, x, point_only=False):
    F = baseline(f)
    X = F.to_numpy()
    y = ranked(f.TIL)
    v = ranked(x.loc[f.index])
    design = np.column_stack([X,v])
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("rank deficient")
    yh = y-X@np.linalg.lstsq(X,y,rcond=None)[0]
    vh = v-X@np.linalg.lstsq(X,v,rcond=None)[0]
    partial = float(np.corrcoef(yh,vh)[0,1])
    if point_only:
        return partial
    model = sm.OLS(y,design).fit(cov_type="HC3",use_t=True)
    ci = model.conf_int()[-1]
    assert np.isfinite([model.params[-1],model.pvalues[-1],partial,*ci]).all()
    return float(model.params[-1]), float(ci[0]), float(ci[1]), float(model.pvalues[-1]), partial, float(model.rsquared-sm.OLS(y,X).fit().rsquared)

for lin, celltype, state in counts.columns:
    n = counts[lin,celltype,state]
    donors = int(n.ge(5).sum())
    qualifies = state != "Unresolved" and donors >= 8
    ledger.append({"lineage":lin,"cell_type":celltype,"state":state,"donors_ge5_state_cells":donors,"donors_nonzero":int(n.gt(0).sum()),"eligible":qualifies})
    if not qualifies:
        continue
    frac = n/d[lin]
    beta, lo, hi, pv, pr, delta_r2 = fit(d,frac)
    def check(sub):
        try:
            return fit(sub,frac,point_only=True)
        except (ValueError, AssertionError):
            return np.nan
    loo = np.array([check(d.drop(i)) for i in d.index])
    cryo_r = check(d[d.scRNA_material.eq("cryo")])
    rows.append({**ledger[-1],"n":len(d),"beta":beta,"low95":lo,"high95":hi,"p":pv,"partial_r":pr,"delta_R2_in_sample":delta_r2,
                 "loo_same_sign":bool(np.isfinite(loo).all() and (np.sign(loo)==np.sign(pr)).all()),"loo_min":float(np.nanmin(loo)),
                 "loo_max":float(np.nanmax(loo)),"cryo_partial_r":cryo_r})
pd.DataFrame(ledger).to_csv(o/"state_coverage.tsv",sep="\t",index=False)
effects = pd.DataFrame(rows)
assert set(effects.lineage) == set(lineages)
effects["q_BH"] = multipletests(effects.p,method="fdr_bh")[1]
effects["abs_partial_r"] = effects.partial_r.abs()
effects["passes"] = (effects.q_BH.le(.10)&effects.abs_partial_r.ge(.35)&effects.loo_same_sign&
                    effects.cryo_partial_r.abs().ge(.25)&(np.sign(effects.cryo_partial_r)==np.sign(effects.partial_r)))
effects = effects.sort_values(["q_BH","abs_partial_r"],ascending=[True,False])
effects.to_csv(o/"all_state_results.tsv",sep="\t",index=False)
total = d[lineages].sum(axis=1)
r = np.corrcoef(ranked(d.TIL),ranked(d.lymphoid/total))[0,1]
summary = {"finished_utc":utc(),"n":len(d),"n_by_prep":d.scRNA_material.value_counts().to_dict(),
           "til_reported_min_bin":"<5 or exact value below 5","til_max_percent":float(d.TIL.max()),
           "til_distinct":int(d.TIL.nunique()),"state_family":effects.lineage.value_counts().to_dict(),
           "gross_lymphoid_TIL_spearman":float(r),"passes":effects.loc[effects.passes].state.to_list(),
           "top_per_lineage":effects.drop_duplicates("lineage")[["lineage","state","partial_r","q_BH","cryo_partial_r"]].to_dict("records")}
save("results.json",summary)
print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
print(effects.head(12)[["lineage","state","beta","low95","high95","partial_r","p","q_BH","cryo_partial_r","passes"]].to_string(index=False),flush=True)




