"""Finite DC count sensitivity of the archived ARTEMIS substitution model."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t
import statsmodels.api as sm
import statsmodels

here = Path(__file__).resolve().parent
packaged = (here / "inputs").is_dir()
project = here.parents[1]
original = project / "github_release/tnbc-dc-composition"
inputs = here / "inputs" if packaged else original / "data/processed"
scripts = inputs if packaged else original / "scripts"
sys.path.insert(0, str(scripts))
from models import STATES, contrast_vector, design, diagnostics, zrank

def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run():
    repeats = 10000
    archive = inputs / "contrasts.tsv" if packaged else original / "results/contrasts.tsv"
    published = inputs / "figure_patients.tsv" if packaged else project / "manuscript/ARTEMIS_revision_20261201/source_data/patients.tsv"
    source = inputs / "patients.tsv"
    g = pd.read_csv(source, sep="\t", index_col="donor_id").query("group == 'same_trial_heldout'").sort_index()
    plotted = pd.read_csv(published, sep="\t", index_col="donor_id").query("source_group == 'same_trial_heldout'").sort_index()
    assert g.index.equals(plotted.index) and g.index.is_unique and len(g)==41
    for col in STATES + ["DC", "Mye", "scRNA_material", "chemistry"]:
        np.testing.assert_array_equal(g[col], plotted[col])
    np.testing.assert_allclose(zrank(g.TIL), zrank(plotted.sTIL_analysis_order))
    counts = g[STATES].to_numpy(dtype=int)
    assert np.all(counts >= 0) and np.all(counts.sum(axis=1)==g.DC)
    assert g.DC.min()==30
    x = design(g)
    check = diagnostics(x)
    assert check["rank"]==12 and check["residual_df"]==29 and not check["unit_leverage"]
    y = zrank(g.TIL)
    vectors = np.stack([contrast_vector(x,s) for s in STATES[1:]])
    base = sm.OLS(y,x).fit(cov_type="HC3",use_t=True)
    coeff = vectors @ base.params.to_numpy()
    se = np.sqrt(np.diag(vectors @ base.cov_params().to_numpy() @ vectors.T))
    crit = t.ppf(1-0.05/6,check["residual_df"])
    ref = pd.read_csv(archive,sep="\t").query("cohort=='same_trial_heldout' and subset=='DC_ge20'").set_index("comparison").loc[STATES[1:]]
    np.testing.assert_allclose(np.column_stack([coeff,coeff-crit*se,coeff+crit*se]),ref[["beta","simultaneous_lo95","simultaneous_hi95"]],atol=1e-9)
    rows, draws, audit = [], [], {}
    share_names = [s for s in STATES if s in x]
    share_cols = [x.columns.get_loc(s) for s in share_names]
    state_cols = [STATES.index(s) for s in share_names]
    for depth in (30,20):
        seed = 2026120100+depth
        rng = np.random.default_rng(seed)
        sim = np.stack([rng.multivariate_hypergeometric(c,depth,size=repeats,method="marginals") for c in counts],axis=1)
        assert (sim.sum(axis=2)==depth).all() and (sim<=counts[None,:,:]).all()
        data = x.to_numpy(dtype=float,copy=True)
        results = np.full((repeats,3),np.nan)
        unit, max_hat, failed = 0,0.,0
        for i in range(repeats):
            data[:,share_cols] = sim[i][:,state_cols] * (10.0/depth)
            sol,_,rank,_ = np.linalg.lstsq(data,y,rcond=None)
            if rank!=data.shape[1]:
                failed+=1
                continue
            q,_ = np.linalg.qr(data, mode="reduced")
            leverage = (q*q).sum(axis=1).max()
            max_hat = max(max_hat,float(leverage))
            unit += int(leverage >= 1-1e-8)
            results[i] = vectors @ sol
            if i in (0,repeats-1):
                independent = sm.OLS(y,data).fit().params
                np.testing.assert_allclose(results[i], vectors @ independent, atol=1e-10)
        tab = pd.DataFrame(results,columns=STATES[1:])
        tab.insert(0,"draw",np.arange(1,repeats+1))
        tab.insert(0,"depth",depth)
        draws.append(tab)
        audit[depth] = dict(seed=seed,failed=failed,unit_leverage=unit,max_leverage=max_hat)
        for j,label in enumerate(STATES[1:]):
            a=results[:,j];a=a[np.isfinite(a)]
            if not len(a): raise ValueError("No estimable draw")
            low,mid,high=np.quantile(a,[0.025,0.5,0.975])
            rows.append(dict(depth=depth,comparator=label,original=coeff[j],original_CI_low=coeff[j]-crit*se[j],original_CI_high=coeff[j]+crit*se[j],median=mid,p025=low,p975=high,median_minus_original=mid-coeff[j],positive_fraction=float((a>0).mean()),positive_n=int((a>0).sum()),valid=len(a)))
    pd.concat(draws).to_csv(here/"simulation_draws.tsv.gz",sep="\t",index=False,compression={"method":"gzip","mtime":0})
    res=pd.DataFrame(rows)
    res.to_csv(here/"results.tsv",sep="\t",index=False)
    receipt=dict(n=len(g),count_min=int(g.DC.min()),count_median=float(g.DC.median()),count_max=int(g.DC.max()),matched_figure_table=True,baseline=check,diagnostics=audit,numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,statsmodels=statsmodels.__version__,python=sys.version,hashes={k:checksum(f) for k,f in {"patient_table":source,"figure_table":published,"contrasts":archive,"model":scripts/"models.py","plan":here/"analysis_plan.md"}.items()})
    (here/"receipt.json").write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print(res.round(5).to_string(index=False));print(audit)
if __name__=="__main__":
    run()

