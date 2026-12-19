"""Apply the recorded marker rule without loading outcome data."""
from pathlib import Path
import json
import pandas as pd

OUT = Path(__file__).resolve().parent
MARKERS = {
    "pDC": ["LILRA4", "IL3RA", "CLEC4C", "TCF4"],
    "cDC1": ["XCR1", "CLEC9A", "CADM1"],
    "cDC2": ["CLEC10A", "FCER1A", "CD1C"],
    "mDC": ["CCR7", "CCL19", "FSCN1"],
}

data = pd.read_csv(OUT / "盲态逐细胞标记计数.tsv.gz", sep="\t")
hits = pd.DataFrame({state: data[genes].gt(0).sum(axis=1).ge(2) for state, genes in MARKERS.items()})
conflict = {
    "pDC": data[["AXL", "SIGLEC6"]].gt(0).all(axis=1),
    "cDC2": data[["FCN1", "CD14", "CD163"]].gt(0).sum(axis=1).ge(2),
}
for state in MARKERS:
    eligible = hits[state] & hits.sum(axis=1).eq(1)
    data[f"eligible_{state}"] = eligible & ~conflict.get(state, False) if state in conflict else eligible
    data[f"confirmed_{state}"] = data[f"eligible_{state}"] & data.cell_state.eq(state)
    data[f"uncertain_{state}"] = data.cell_state.eq(state) & ~data[f"confirmed_{state}"]

counts = pd.read_csv(OUT / "逐患者四类原始计数与实读覆盖.tsv", sep="\t").set_index("donor_id")
outputs = [f"{prefix}_{state}" for state in MARKERS for prefix in ("confirmed", "uncertain")]
counts = counts.join(data.groupby("donor_id")[outputs].sum())
counts["confirmed_DC"] = counts[[f"confirmed_{s}" for s in MARKERS]].sum(axis=1)
counts["uncertain_DC"] = counts[[f"uncertain_{s}" for s in MARKERS]].sum(axis=1)
assert counts.DC.equals(counts.confirmed_DC + counts.uncertain_DC)
counts["confirmed_DC_ge20"] = counts.confirmed_DC.ge(20)
counts["confirmed_DC_ge40"] = counts.confirmed_DC.ge(40)
counts["confirmed_cDC2_support_10pp"] = counts.confirmed_DC.gt(0) & (counts.confirmed_cDC2 * 10).ge(counts.confirmed_DC)
counts.to_csv(OUT / "逐患者盲态确认与待定计数.tsv", sep="\t", encoding="utf-8-sig")

control = data.cell_state.isin([*MARKERS, "mac-IFN"]) | data.cell_state.str.startswith("mono-")
profiles = data.loc[control].copy()
profiles["depth_quartile"] = pd.qcut(data.verified_raw_UMI, 4, labels=False).loc[profiles.index] + 1
flags = [f"eligible_{s}" for s in MARKERS]
profile = profiles.groupby(["group", "cell_state", "depth_quartile"], observed=True).agg(
    cells=("source_row_index", "size"), **{flag: (flag, "sum") for flag in flags}
)
profile.to_csv(OUT / "盲态标记命中及深度分层.tsv", sep="\t", encoding="utf-8-sig")
print(counts.groupby("group")[["DC", "confirmed_DC", "uncertain_DC", "confirmed_DC_ge20", "confirmed_DC_ge40", "confirmed_cDC2_support_10pp", *outputs]].sum().to_string())
print(profiles.groupby("cell_state")[flags].sum().to_string())
