"""Estimate the reviewed nested comparisons on the unchanged author labels."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
import statsmodels.api as sm

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
source = ROOT / "work/ARTEMIS_four_compartment_TIL_discovery_20261104/run_pDC_within_DC.py"
spec = importlib.util.spec_from_file_location("original", source)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
patients = pd.read_csv(original.SOURCE, sep="\t", index_col="donor_id")
group = patients.loc[patients.group.eq("same_trial_heldout")]
assert len(group) == 41 and group.index.is_unique

full = original.design(group)
base = full.drop(columns=["pDC", "cDC1", "cDC2"])
designs = {
    "M0": base, "MP": full.drop(columns=["cDC1", "cDC2"]),
    "MP_plus_cDC1": full.drop(columns=["cDC2"]), "Mfull": full,
    "pDC_rank_original": original.design(group, pooled=True),
}
y = original.zrank(group.TIL)
fits = {}
details = []
for label, x in designs.items():
    checks = original.diagnostics(x)
    assert checks["rank"] == checks["columns"] and not checks["unit_leverage"]
    fits[label] = sm.OLS(y, x).fit(cov_type="HC3", use_t=True)
    details.append({"model": label, **checks, "r2": fits[label].rsquared})

comparisons = []
for reduced, expanded, terms in [
    ("M0", "MP", ["pDC"]),
    ("MP", "Mfull", ["cDC1", "cDC2"]),
    ("MP_plus_cDC1", "Mfull", ["cDC2"]),
]:
    assert designs[expanded].loc[:, designs[reduced].columns].equals(designs[reduced])
    fit = fits[expanded]
    restriction = np.eye(len(fit.params))[[fit.params.index.get_loc(term) for term in terms]]
    test = fit.f_test(restriction)
    previous = fits[reduced]
    comparisons.append(dict(
        reduced=reduced, expanded=expanded, terms="+".join(terms), n=len(group),
        delta_r2=fit.rsquared-previous.rsquared, partial_r2=(previous.ssr-fit.ssr)/previous.ssr,
        hc3_wald_f=float(np.asarray(test.fvalue).item()), df_num=test.df_num,
        df_denom=test.df_denom, p=float(np.asarray(test.pvalue).item()),
    ))

effects = []
for label, term, comparator in [
    ("MP", "pDC", None),
    ("pDC_rank_original", "pDC", None),
    ("Mfull", "cDC2", None),
    ("Mfull", "pDC", "cDC1"),
    ("Mfull", "pDC", "cDC2"),
    ("Mfull", "pDC", "mDC"),
]:
    fit = fits[label]
    vector = original.contrast_vector(designs[label], comparator) if comparator else (fit.params.index == term).astype(float)
    effect = float(vector @ fit.params)
    se = float(np.sqrt(vector @ fit.cov_params() @ vector))
    critical = t.ppf(0.975, fit.df_resid)
    family = t.ppf(1-0.05/6, fit.df_resid) if comparator else np.nan
    effects.append(dict(model=label, term=term, comparator=comparator, beta=effect, hc3_se=se,
                        lo95=effect-critical*se, hi95=effect+critical*se,
                        simultaneous_lo95=effect-family*se, simultaneous_hi95=effect+family*se))
assert np.isclose(effects[4]["beta"], 0.2669541453282627)
assert np.isclose(effects[1]["beta"], 0.4057447643894133)
for name, rows in [("原标签_模型诊断", details), ("原标签_嵌套增量", comparisons), ("原标签_效应区间", effects)]:
    table = pd.DataFrame(rows)
    table.to_csv(OUT / (name + ".tsv"), sep="\t", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))
