"""Trace the frozen marker gate without reading clinical outcomes."""
from pathlib import Path
import json
import pandas as pd

out = Path(__file__).resolve().parent
old = out.parent / "ARTEMIS四类谱系复核_20261113"
markers = {
    "pDC": ["LILRA4", "IL3RA", "CLEC4C", "TCF4"],
    "cDC1": ["XCR1", "CLEC9A", "CADM1"],
    "cDC2": ["CLEC10A", "FCER1A", "CD1C"],
    "mDC": ["CCR7", "CCL19", "FSCN1"],
}
data = pd.read_csv(old / "盲态逐细胞标记计数.tsv.gz", sep="\t")
all_cells = data[data.group.eq("same_trial_heldout")].copy()
for state, genes in markers.items():
    all_cells[f"{state}_detected_genes"] = all_cells[genes].gt(0).sum(axis=1)
    all_cells[f"{state}_positive"] = all_cells[f"{state}_detected_genes"].ge(2)
all_cells["mono_exclusion"] = all_cells[["FCN1", "CD14", "CD163"]].gt(0).sum(axis=1).ge(2)
all_cells["AXL_SIGLEC6_conflict"] = all_cells[["AXL", "SIGLEC6"]].gt(0).all(axis=1)
all_cells["other_DC_positive"] = all_cells[["pDC_positive", "cDC1_positive", "mDC_positive"]].any(axis=1)
all_cells["cDC2_supported"] = all_cells.cDC2_positive & ~all_cells.other_DC_positive & ~all_cells.mono_exclusion
all_cells["pDC_supported"] = all_cells.pDC_positive & ~all_cells[["cDC1_positive", "cDC2_positive", "mDC_positive"]].any(axis=1) & ~all_cells.AXL_SIGLEC6_conflict
all_cells["depth_quartile"] = pd.qcut(data.verified_raw_UMI, 4, labels=False).loc[all_cells.index] + 1

target = all_cells[all_cells.cell_state.eq("cDC2")].copy()
target["gate_pattern"] = (
    target.cDC2_positive.astype(int).astype(str)
    + target.other_DC_positive.astype(int).astype(str)
    + target.mono_exclusion.astype(int).astype(str)
)
patterns = {
    "000": "insufficient_cDC2_markers_only",
    "001": "insufficient_cDC2_markers_and_mono_signal",
    "010": "insufficient_cDC2_markers_and_other_DC_signal",
    "011": "insufficient_cDC2_markers_and_other_DC_and_mono_signals",
    "100": "marker_supported",
    "101": "cDC2_and_mono_signal",
    "110": "cDC2_and_other_DC_signal",
    "111": "cDC2_and_other_DC_and_mono_signals",
}
target["gate_pattern"] = target.gate_pattern.map(patterns)
assert len(target) == 999 and target.cDC2_supported.sum() == 300 and target.gate_pattern.notna().all()
stored = pd.read_csv(old / "逐患者盲态确认与待定计数.tsv", sep="\t").query("group == 'same_trial_heldout'").set_index("donor_id")
assert target.groupby("donor_id").cDC2_supported.sum().sort_index().equals(stored.confirmed_cDC2.sort_index().rename("cDC2_supported"))
counts = target.gate_pattern.value_counts().rename_axis("gate_pattern").rename("cells")
by_depth = target.groupby(["depth_quartile", "gate_pattern"], observed=True).verified_raw_UMI.agg(cells="size", median_UMI="median")
by_patient = target.groupby(["donor_id", "gate_pattern"], observed=True).size().unstack(fill_value=0)
mac = all_cells[all_cells.cell_state.eq("mac-IFN")].copy()
background = all_cells.copy()
background["comparison_group"] = background.cell_state
background.loc[target.index, "comparison_group"] = target.cDC2_supported.map({True:"cDC2_supported",False:"cDC2_uncertain"})
background.loc[mac.index, "comparison_group"] = mac.cDC2_supported.map({True:"Mac-IFN_cDC2_rule_hit",False:"Mac-IFN_no_cDC2_rule_hit"})
fields = [g for genes in markers.values() for g in genes] + ["CD5", "LAMP3", "CSF1R", "FCN1", "CD14", "CD163", "AXL", "SIGLEC6"]
donor = background[["donor_id", "comparison_group", *fields]].copy()
donor[fields] = donor[fields].gt(0).astype(int)
grouped = donor.groupby(["donor_id", "comparison_group"], observed=True)
fractions = grouped[fields].mean().join(grouped.size().rename("cells"))
summary = fractions.groupby(level="comparison_group")[fields].median()
for name, table in [
    ("待定原因汇总", counts), ("待定原因与UMI分层", by_depth),
    ("逐患者待定原因", by_patient), ("各背景逐患者标记检出比例", fractions),
    ("各背景患者中位标记检出比例", summary),
]:
    table.to_csv(out / (name + ".tsv"), sep="\t", encoding="utf-8-sig")
target.to_csv(out / "999个原cDC2逐细胞追踪.tsv.gz", sep="\t", index=False)
mac.to_csv(out / "同一41位Mac_IFN逐细胞规则命中.tsv.gz", sep="\t", index=False)
failed = target[~target.cDC2_supported]
report = {
    "counts": counts.to_dict(),
    "failed_with_0_or_1_cDC2_markers": int((~failed.cDC2_positive).sum()),
    "failed_with_any_other_gate_signal": int((failed.other_DC_positive | failed.mono_exclusion).sum()),
    "failed_with_pDC_pattern": int(failed.pDC_positive.sum()),
    "failed_with_cDC1_pattern": int(failed.cDC1_positive.sum()),
    "failed_with_mature_pattern": int(failed.mDC_positive.sum()),
    "failed_mature_only_no_cDC2_or_other": int((failed.mDC_positive & ~failed[["cDC2_positive","pDC_positive","cDC1_positive","mono_exclusion"]].any(axis=1)).sum()),
    "failed_with_mono_exclusion": int(failed.mono_exclusion.sum()),
    "median_UMI_supported": float(target.loc[target.cDC2_supported,"verified_raw_UMI"].median()),
    "median_UMI_failed": float(failed.verified_raw_UMI.median()),
    "same_41_mac_ifn_cells": len(mac),
    "same_41_mac_ifn_cDC2_gate_hit": int(mac.cDC2_supported.sum()),
    "same_41_mac_ifn_pDC_gate_hit": int(mac.pDC_supported.sum()),
}
(out / "诊断回执.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
print(json.dumps(report, indent=2))
print(target.groupby("depth_quartile").cDC2_supported.agg(["size","sum","mean"]).to_string())
