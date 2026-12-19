"""Patient-level substitution contrasts using the locked ARTEMIS cohort."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import rankdata, t
import statsmodels
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/ARTEMIS_pDC_within_DC_20261105"
SOURCE = ROOT / "outputs/ARTEMIS_four_compartment_TIL_discovery_20261104/pDC_same_trial_new_patients_20261105/patient_inputs.tsv"
STATES = ["pDC", "cDC1", "cDC2", "mDC"]


def zrank(series):
    ranks = rankdata(series)
    assert np.std(ranks) > 0
    return (ranks - np.mean(ranks)) / np.std(ranks)


def design(group, *, reference="mDC", pooled=False):
    x = pd.DataFrame({
        "intercept": 1.0,
        "grade3": group.grade.eq(3),
        "T2": group["T stage"].eq("T2"),
        "T3_or_T4": group["T stage"].isin(["T3", "T4"]),
        "fresh": group.scRNA_material.eq("fresh"),
        "chemistry_v2": group.chemistry.eq("3' v2"),
        "chemistry_v3_1": group.chemistry.eq("NextGem 3' v3.1"),
        "immune_lymphoid_logratio": group.immune_lymphoid_logratio,
    }, index=group.index, dtype=float)
    x = x.loc[:, x.nunique().gt(1) | x.columns.isin(["intercept"])]
    x["dc_of_mye"] = zrank(group.dc_of_mye)
    if pooled:
        x["pDC"] = zrank(group.pdc_of_dc)
    else:
        components = [state for state in STATES if state != reference]
        x[components] = group[components].div(group.DC, axis=0) * 10
    return x


def diagnostics(x):
    rank = int(np.linalg.matrix_rank(x))
    hat = np.einsum("ij,ji->i", x.to_numpy(), np.linalg.pinv(x))
    return {
        "n": len(x), "columns": x.shape[1], "rank": rank,
        "residual_df": len(x) - rank,
        "max_leverage": float(hat.max()),
        "unit_leverage": x.index[hat >= 1 - 1e-8].tolist(),
        "condition_number": float(np.linalg.cond(x)),
    }


def samples(patient_table):
    for cohort, group in patient_table.groupby("group", sort=False):
        yield cohort, "DC_ge20", group
        yield cohort, "DC_ge40", group[group.DC.ge(40)]


def preflight(patient_table):
    rows = []
    coverage = []
    for cohort, subset, group in samples(patient_table):
        fractions = group[STATES].div(group.DC, axis=0)
        for state in STATES:
            coverage.append({
                "cohort": cohort, "subset": subset, "cell_state": state,
                "n": len(group), "detected": int(group[state].gt(0).sum()),
                "n_at_least_10pp": int(fractions[state].ge(0.1).sum()),
                "median_share_pct": float(fractions[state].median() * 100),
            })
        for pooled in [False, True]:
            x = design(group, pooled=pooled)
            rows.append({"cohort": cohort, "subset": subset,
                         "model": "pooled_rank" if pooled else "four_components", **diagnostics(x)})
    return rows, coverage


def contrast_vector(x, comparator):
    vector = np.zeros(x.shape[1])
    vector[x.columns.get_loc("pDC")] = 1
    if comparator in x.columns:
        vector[x.columns.get_loc(comparator)] = -1
    return vector


def fit(patient_table):
    estimates = []
    leave_one = []
    for cohort, subset, group in samples(patient_table):
        y = zrank(group.TIL)
        for pooled in [False, True]:
            x = design(group, pooled=pooled)
            check = diagnostics(x)
            if check["rank"] < x.shape[1] or check["residual_df"] <= 0:
                continue
            ordinary = sm.OLS(y, x).fit()
            robust = None if check["unit_leverage"] else ordinary.get_robustcov_results(cov_type="HC3", use_t=True)
            comparators = ["pooled_non_pDC"] if pooled else STATES[1:]
            for comparator in comparators:
                vector = contrast_vector(x, comparator)
                beta = float(vector @ ordinary.params)
                if not pooled:
                    reparameterized = design(group, reference=comparator)
                    direct = sm.OLS(y, reparameterized).fit()
                    assert np.isclose(beta, direct.params["pDC"], atol=1e-9)
                se = None
                if robust is not None:
                    se = float(np.sqrt(vector @ robust.cov_params() @ vector))
                    if not pooled:
                        direct_hc3 = direct.get_robustcov_results(cov_type="HC3", use_t=True)
                        assert np.isclose(se, direct_hc3.bse[reparameterized.columns.get_loc("pDC")], atol=1e-9)
                critical = t.ppf(0.975, ordinary.df_resid)
                family_critical = t.ppf(1 - 0.05 / (2 * len(comparators)), ordinary.df_resid)
                estimates.append({
                    "cohort": cohort, "subset": subset, "comparison": comparator,
                    "n": len(group), "beta": beta, "hc3_se": se,
                    "lo95": None if se is None else beta - critical * se,
                    "hi95": None if se is None else beta + critical * se,
                    "simultaneous_lo95": None if se is None else beta - family_critical * se,
                    "simultaneous_hi95": None if se is None else beta + family_critical * se,
                })
        for donor in group.index:
            reduced = group.drop(donor)
            x = design(reduced)
            check = diagnostics(x)
            if check["rank"] == x.shape[1] and check["residual_df"] > 0:
                betas = np.linalg.lstsq(x.to_numpy(), zrank(reduced.TIL), rcond=None)[0]
                for comparator in STATES[1:]:
                    leave_one.append({
                        "cohort": cohort, "subset": subset, "omitted_donor": donor,
                        "comparison": comparator, "beta": float(contrast_vector(x, comparator) @ betas),
                    })
    return pd.DataFrame(estimates), pd.DataFrame(leave_one)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    protocol = OUT / "拟合前方案.md"
    assert protocol.is_file()
    patient_table = pd.read_csv(SOURCE, sep="\t", index_col="donor_id")
    assert patient_table.index.is_unique
    assert patient_table.group.value_counts().to_dict() == {"same_trial_heldout": 41, "discovery_common": 35}
    assert patient_table[STATES].sum(axis=1).equals(patient_table.DC)
    assert patient_table.DC.ge(20).all() and patient_table.DC.le(patient_table.Mye).all()
    assert np.allclose(patient_table.dc_of_mye, patient_table.DC / patient_table.Mye)
    assert np.allclose(patient_table.pdc_of_dc, patient_table.pDC / patient_table.DC)
    rows, coverage = preflight(patient_table)
    receipt = {
        "source": str(SOURCE), "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "statsmodels": statsmodels.__version__},
        "design": rows,
    }
    preflight_path = OUT / "design_preflight.json"
    if args.fit:
        assert json.loads(preflight_path.read_text(encoding="utf-8")) == receipt
        heldout = next(r for r in rows if r["cohort"] == "same_trial_heldout" and
                       r["subset"] == "DC_ge20" and r["model"] == "four_components")
        assert heldout["rank"] == heldout["columns"] and heldout["residual_df"] > 0
        estimates, leave_one = fit(patient_table)
        anchor = estimates.loc[(estimates.cohort == "same_trial_heldout") &
                               (estimates.subset == "DC_ge20") &
                               (estimates.comparison == "pooled_non_pDC")].iloc[0]
        assert np.allclose(anchor[["beta", "lo95", "hi95"]].to_numpy(dtype=float),
                           [0.406, 0.120, 0.692], atol=0.0006)
        estimates.to_csv(OUT / "contrasts.tsv", sep="\t", index=False)
        leave_one.to_csv(OUT / "leave_one.tsv", sep="\t", index=False)
        print(estimates.to_string(index=False))
        print(leave_one.groupby(["cohort", "subset", "comparison"]).beta.agg(["count", "min", "max"]))
    else:
        preflight_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pd.DataFrame(coverage).to_csv(OUT / "coverage.tsv", sep="\t", index=False)
        print(pd.DataFrame(rows).to_string(index=False))
        print(pd.DataFrame(coverage).to_string(index=False))


if __name__ == "__main__":
    main()
