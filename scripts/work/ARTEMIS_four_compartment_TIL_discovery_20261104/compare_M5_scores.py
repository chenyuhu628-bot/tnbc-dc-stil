"""Compare Seurat and pseudobulk M5 readouts in the locked patient models."""

import json

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata, spearmanr

from run_epithelial_IFN import OUT, compare, load_inputs, read


OUTPUT = OUT / "AddModuleScore_comparison"


def main():
    assert (OUTPUT / "analysis_plan.md").is_file()
    heldout, _ = load_inputs()
    frame = heldout.loc[heldout.M05_fraction_eligible].copy()
    previous = read(OUT / "M5_expression_inputs.tsv").set_index("donor_id")
    scores = read(OUTPUT / "M5_AddModuleScore_patient.tsv").set_index("donor_id")
    cells = read(OUTPUT / "M5_AddModuleScore_cell.tsv")
    assert len(frame) == 32 and set(frame.index) == set(previous.index) == set(scores.index)
    assert scores.index.is_unique and previous.index.is_unique
    assert len(cells) == 12805 and cells.source_row_index.is_unique
    calculated = cells.groupby("donor_id").M5_AddModuleScore.agg(["mean", "size"])
    assert np.allclose(calculated.loc[scores.index, "mean"], scores.M5_AddModuleScore)
    assert calculated.loc[scores.index, "size"].eq(scores.Tumor).all()
    assert frame.Tumor.eq(previous.loc[frame.index, "Tumor"]).all()
    assert frame.Tumor.eq(scores.loc[frame.index, "Tumor"]).all()
    frame = frame.join(previous["M5_expression"]).join(scores["M5_AddModuleScore"])
    assert np.isfinite(frame[["M5_expression", "M5_AddModuleScore"]].to_numpy()).all()
    chemistry = frame.chemistry.value_counts().to_dict()
    assert chemistry == {"3' v3": 28, "NextGem 3' v3.1": 3, "3' v2": 1}
    sensitivity = frame.loc[frame.chemistry.ne("3' v2")]
    scores_table = frame[["chemistry", "Tumor", "TIL", "M5_expression", "M5_AddModuleScore"]].copy()
    scores_table["pseudobulk_rank_high_to_low"] = rankdata(-frame.M5_expression)
    scores_table["Seurat_rank_high_to_low"] = rankdata(-frame.M5_AddModuleScore)
    scores_table["Seurat_minus_pseudobulk_rank"] = (
        scores_table.Seurat_rank_high_to_low - scores_table.pseudobulk_rank_high_to_low)
    scores_table.sort_values("pseudobulk_rank_high_to_low").to_csv(
        OUTPUT / "paired_patient_scores.tsv", sep="\t")

    rows, changes, loo = [], [], []
    for subset, n in [(frame, 32), (sensitivity, 31)]:
        for name, variable in [("pseudobulk", "M5_expression"),
                               ("AddModuleScore", "M5_AddModuleScore")]:
            # Use the same term name so both scores take the prior rank transform.
            inputs = subset.assign(M5_expression=subset[variable])
            estimates, change, omitted = compare(inputs, f"{name}_{n}", "M5_expression")
            rows.extend(estimates)
            changes.append(change)
            loo.extend(omitted)
    result = pd.DataFrame(rows)
    # Each method is compared with the identical within-cohort baseline.
    baseline = result.query("model == 'DC_and_pDC'")
    for _, group in baseline.groupby(["n", "term"]):
        assert len(group) == 2 and np.allclose(group.beta, group.beta.iloc[0])
    assert result.loc[result.n.eq(32), "interval_status"].eq("unit_leverage").all()
    assert result.loc[result.n.eq(31), "interval_status"].eq("HC3").all()
    prior = read(OUT / "estimates.tsv")
    target = prior.loc[prior.scope.isin(["M5_expression",
                                       "M5_expression_without_singleton_chemistry"])]
    merged = target.merge(result.loc[result.scope.str.startswith("pseudobulk")],
                          on=["n", "model", "term"], suffixes=("_prior", "_new"),
                          validate="one_to_one")
    assert len(merged) == len(target)
    for col in ("beta", "low95", "high95"):
        assert np.allclose(merged[f"{col}_prior"], merged[f"{col}_new"], equal_nan=True)
    result.to_csv(OUTPUT / "model_estimates.tsv", sep="\t", index=False)
    pd.DataFrame(changes).to_csv(OUTPUT / "pDC_changes.tsv", sep="\t", index=False)
    pd.DataFrame(loo).to_csv(OUTPUT / "leave_one_patient.tsv", sep="\t", index=False)

    rank_diff = scores_table.Seurat_minus_pseudobulk_rank.abs()
    summary = {
        "n": len(frame), "cells": len(cells), "chemistry_counts": chemistry,
        "excluded_from_HC3_sensitivity": frame.index[frame.chemistry.eq("3' v2")].tolist(),
        "spearman_rho": float(spearmanr(frame.M5_expression, frame.M5_AddModuleScore).statistic),
        "kendall_tau": float(kendalltau(frame.M5_expression, frame.M5_AddModuleScore).statistic),
        "median_abs_rank_change": float(rank_diff.median()),
        "max_abs_rank_change": float(rank_diff.max()),
    }
    (OUTPUT / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary)
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
