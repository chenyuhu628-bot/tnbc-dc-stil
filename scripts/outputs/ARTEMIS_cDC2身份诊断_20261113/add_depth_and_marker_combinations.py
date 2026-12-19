"""Add verified detected-gene counts and summarize exact marker combinations."""
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
QC = ROOT / "work/breast_batch46/artemis_B_Mye_fixed5_actual_counts.tsv.gz"
quality = pd.read_csv(QC, sep="\t", usecols=["source_row_index", "actual_raw_UMI", "actual_raw_features"])


def add_quality(name):
    path = OUT / name
    cells = pd.read_csv(path, sep="\t").drop(columns="detected_raw_genes", errors="ignore")
    joined = cells.merge(quality, on="source_row_index", validate="one_to_one")
    assert len(joined) == len(cells) and joined.actual_raw_UMI.equals(joined.verified_raw_UMI)
    joined = joined.rename(columns={"actual_raw_features": "detected_raw_genes"}).drop(columns="actual_raw_UMI")
    joined.to_csv(path, sep="\t", index=False)
    return joined


target = add_quality("999个原cDC2逐细胞追踪.tsv.gz")
mac = add_quality("同一41位Mac_IFN逐细胞规则命中.tsv.gz")
programs = {
    "pDC": ["LILRA4", "IL3RA", "CLEC4C", "TCF4"],
    "mature": ["CCR7", "CCL19", "FSCN1"],
    "mono_like": ["FCN1", "CD14", "CD163"],
}
rows = []
for group, frame in (
    ("cDC2_supported", target[target.cDC2_supported]),
    ("cDC2_uncertain", target[~target.cDC2_supported]),
    ("Mac-IFN", mac),
):
    for program, genes in programs.items():
        detected = frame[genes].gt(0)
        combinations = detected.apply(lambda row: "+".join(row.index[row]), axis=1).value_counts()
        for combo, count in combinations.items():
            rows.append(dict(group=group, program=program, detected_gene_combination=combo or "none", cells=int(count)))
pd.DataFrame(rows).to_csv(OUT / "cDC2及背景逐组标记组合.tsv", sep="\t", index=False, encoding="utf-8-sig")
depth = target.groupby("gate_pattern").agg(
    cells=("source_row_index", "size"),
    median_UMI=("verified_raw_UMI", "median"),
    median_detected_genes=("detected_raw_genes", "median"),
)
depth.to_csv(OUT / "待定原因与测序深度.tsv", sep="\t", encoding="utf-8-sig")
