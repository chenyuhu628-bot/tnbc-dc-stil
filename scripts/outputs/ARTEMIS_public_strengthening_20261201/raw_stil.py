"""Reproduce the outcome-scale sensitivity using the archived ARTEMIS model."""

import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t
import statsmodels.api as sm


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=here.parents[1] / "github_release/tnbc-dc-composition")
    parser.add_argument("--out", type=Path, default=here)
    args = parser.parse_args()
    sys.path.insert(0, str(args.package / "scripts"))
    from models import contrast_vector, design, diagnostics, zrank

    patients = pd.read_csv(args.package / "data/processed/patients.tsv", sep="\t", index_col="donor_id")
    g = patients.loc[patients.group.eq("same_trial_heldout")].copy()
    original = g["TIL score"].astype(str).str.strip()
    low = original.eq("<5")
    exact = pd.to_numeric(original.mask(low), errors="raise")
    assert len(g) == 41 and g.index.is_unique and low.sum() == 4
    assert exact[~low].between(0, 100).all()
    assert (g[["pDC", "cDC1", "cDC2", "mDC"]].sum(axis=1) == g.DC).all()
    x = design(g)
    diag = diagnostics(x)
    assert diag["rank"] == x.shape[1] and diag["residual_df"] > 0 and not diag["unit_leverage"]
    comparators = ["cDC1", "cDC2", "mDC"]
    archived = pd.read_csv(args.package / "results/contrasts.tsv", sep="\t")
    archived = archived.query("cohort == 'same_trial_heldout' and subset == 'DC_ge20'").set_index("comparison")
    estimates = []
    critical = t.ppf(1 - 0.05 / (2 * len(comparators)), diag["residual_df"])
    outcomes = {"archived_rank_check": zrank(g.TIL), "midpoint_2.5": exact.fillna(2.5),
                "lower_0": exact.fillna(0), "upper_limit_5": exact.fillna(5)}
    for scenario, y in outcomes.items():
        fit = sm.OLS(y, x).fit(cov_type="HC3", use_t=True)
        for comparator in comparators:
            c = contrast_vector(x, comparator)
            beta = float(c @ fit.params)
            se = float(np.sqrt(c @ fit.cov_params() @ c))
            lo, hi = beta - critical * se, beta + critical * se
            if scenario == "archived_rank_check":
                target = archived.loc[comparator, ["beta", "simultaneous_lo95", "simultaneous_hi95"]]
                np.testing.assert_allclose([beta, lo, hi], target.to_numpy(dtype=float), atol=1e-8)
            estimates.append(dict(scenario=scenario, comparator=comparator, n=len(g), residual_df=diag["residual_df"],
                                  estimate=beta, hc3_se=se, simultaneous_lo95=lo, simultaneous_hi95=hi))

    limits = []
    for endpoints in product([0.0, 5.0], repeat=int(low.sum())):
        y = exact.copy()
        y.loc[low] = endpoints
        coeff = np.linalg.lstsq(x, y, rcond=None)[0]
        limits.append([contrast_vector(x, comp) @ coeff for comp in comparators])
    envelope = pd.DataFrame(limits, columns=comparators).agg(["min", "max"]).T
    args.out.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(estimates).to_csv(args.out / "estimates.tsv", sep="\t", index=False)
    envelope.to_csv(args.out / "point_estimate_coding_envelope.tsv", sep="\t", index_label="comparator")
    print(f"Patients {len(g)}, left-censored {sum(low)}, design rank {diag['rank']}, max leverage {diag['max_leverage']:.4f}")


if __name__ == "__main__":
    main()
