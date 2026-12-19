"""Fit one locked cDC2 RNA–sTIL analysis and reproduce archived contrasts."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
import statsmodels.api as sm

from preflight import (EXTENSION, INPUTS, OUT, PATIENTS, design, diagnostics,
                       now, require, sha, zrank)

PLAN = EXTENSION / "04_实验设计与统计方案.md"
LOCK = EXTENSION / "10_复现索引与运行说明/拟合前锁定.json"
PRE = OUT / "04_盲态准入.json"
INTAKE = OUT / "01_无结局患者表达与纳入.tsv"


def estimate(fit, weight, family=1):
    weight = np.asarray(weight)
    b = float(weight @ fit.params)
    se = float(np.sqrt(weight @ fit.cov_params() @ weight))
    df = int(fit.df_resid)
    edge = t.ppf(1 - 0.05/(2*family), df)*se
    return dict(beta=b, hc3_se=se, lo=b-edge, hi=b+edge,
                p_two_sided=float(2*t.sf(abs(b/se), df)), family=family)


def weights(x, a, b=None):
    out = np.zeros(len(x.columns))
    out[x.columns.get_loc(a)] = 1
    if b is not None:
        out[x.columns.get_loc(b)] = -1
    return out


def fit(y, x):
    return sm.OLS(y, x).fit(cov_type="HC3", use_t=True)


def reproduction(data):
    a = data.loc[data.group.eq("same_trial_heldout")]
    y = zrank(a.TIL)
    full = design(a).drop(columns="same_trial_supplement")
    m0x = full.drop(columns=["pDC", "cDC1", "cDC2"])
    m0 = fit(y, m0x)
    mp = fit(y, full.drop(columns=["cDC1", "cDC2"]))
    mpc1 = fit(y, full.drop(columns="cDC2"))
    mfull = fit(y, full)
    w1 = mfull.f_test(np.stack([weights(full, "cDC1"), weights(full, "cDC2")]))
    w2 = mfull.f_test(weights(full, "cDC2"))
    result = {
        "n": len(a),
        "r2": dict(M0=m0.rsquared, MP=mp.rsquared, MP_plus_cDC1=mpc1.rsquared, Mfull=mfull.rsquared),
        "MP_to_full": dict(delta_r2=mfull.rsquared-mp.rsquared, F=float(w1.fvalue),
                           df_num=int(w1.df_num), df_denom=int(w1.df_denom), p=float(w1.pvalue)),
        "MPc1_to_full": dict(delta_r2=mfull.rsquared-mpc1.rsquared, F=float(w2.fvalue),
                             df_num=int(w2.df_num), df_denom=int(w2.df_denom), p=float(w2.pvalue)),
        "pDC_cDC2": estimate(mfull, weights(full, "pDC", "cDC2"), family=3),
        "pDC_mDC": estimate(mfull, weights(full, "pDC"), family=3),
        "cDC2_mDC": estimate(mfull, weights(full, "cDC2")),
    }
    require(np.isclose(result["pDC_mDC"]["beta"]-result["pDC_cDC2"]["beta"],
                       result["cDC2_mDC"]["beta"], atol=1e-12), "Algebraic relation failure")
    for key, target in [("MP_to_full", 0.20457175148419737), ("MPc1_to_full", 0.20365459755555337)]:
        require(np.isclose(result[key]["delta_r2"], target, rtol=0, atol=1e-10), "Archived delta mismatch")
    require(np.isclose(result["cDC2_mDC"]["beta"], -0.5059134555097077, rtol=0, atol=1e-10),
            "Archived linear contrast mismatch")
    return result


def main():
    lock = json.loads(LOCK.read_bytes())
    receipt = json.loads(PRE.read_bytes())
    expected = {"protocol": sha(PLAN), "preflight_receipt": sha(PRE), "intake": sha(INTAKE),
                "fit_code": sha(Path(__file__))}
    require(lock["sha256"] == expected and lock["new_pathology_association_read"] is False,
            "Protocol or intake does not match the pre-fit freeze")
    require(receipt["outcome_read"] is False and receipt["pass"] is True
            and receipt["intake_sha256"] == sha(INTAKE), "Blind admission failed")
    require(receipt["input_sha256"][str(PATIENTS.relative_to(EXTENSION.parents[2]))]
            == sha(PATIENTS), "Patient source checksum changed")
    seen = now()
    d = pd.read_csv(PATIENTS, sep="\t", usecols=["donor_id", "TIL", *INPUTS]).set_index("donor_id")
    a = pd.read_csv(INTAKE, sep="\t").set_index("donor_id")
    require(d.index.is_unique and a.index.is_unique and a.index.isin(d.index).all(), "Patient keys changed")
    a["TIL"] = d.TIL.reindex(a.index)
    require(a.TIL.notna().all(), "Missing locked outcome")
    y = a.groupby("group").TIL.transform(zrank)
    x0, x, xs = design(a), design(a, "pseudo"), design(a, "equal_cell")
    xd = x.drop(columns="expression_score")
    m0, md, m, ms = (fit(y, matrix) for matrix in [x0, xd, x, xs])
    contents = {}
    for label, model, matrix in [("original_composition", m0, x0), ("depth_control", md, xd),
                                 ("primary_expression", m, x), ("equal_cell_sensitivity", ms, xs)]:
        diag = diagnostics(matrix)
        require(diag["rank"] == diag["p"] and diag["df"] >= 15 and diag["max_leverage"] < 0.8
                and (diag["expression_vif"] is None or diag["expression_vif"] <= 5),
                f"Design failed: {label}")
        contents[label] = {"diagnostics": diag, "r2": float(model.rsquared),
                           "pDC_cDC2": estimate(model, weights(matrix, "pDC", "cDC2"), family=3)}
        if "expression_score" in matrix:
            contents[label]["expression"] = estimate(model, weights(matrix, "expression_score"))
    unadjusted = contents["original_composition"]["pDC_cDC2"]["beta"]
    with_depth = contents["depth_control"]["pDC_cDC2"]["beta"]
    with_score = contents["primary_expression"]["pDC_cDC2"]["beta"]
    loo = []
    for idx in a.index:
        xi, yi = x.drop(index=idx), y.drop(index=idx)
        require(np.linalg.matrix_rank(xi) == xi.shape[1], "Leave-one design lost rank")
        loo.append(float(sm.OLS(yi, xi).fit().params["expression_score"]))
    result = {"first_outcome_read_utc8": seen, "finished_utc8": now(), "archived_41_reproduced": reproduction(d),
              "matched_models": contents,
              "score_beta_leave_one_out_min_max": [min(loo), max(loo)],
              "pDC_cDC2_difference_base_to_score": with_score-unadjusted,
              "pDC_cDC2_difference_depth_to_score": with_score-with_depth,
              "score_increment_r2_over_depth": float(m.rsquared-md.rsquared),
              "protocol_sha256": sha(PLAN), "n": len(a), "cohort_sizes": a.group.value_counts().to_dict()}
    (OUT / "05_主要与敏感性拟合.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    records = []
    for label, entry in contents.items():
        for term in ["expression", "pDC_cDC2"]:
            if term in entry:
                records.append(dict(model=label, term=term, **entry[term], **entry["diagnostics"],
                                    r2=entry["r2"]))
    pd.DataFrame(records).to_csv(OUT / "06_效应与诊断.tsv", sep="\t", index=False)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
