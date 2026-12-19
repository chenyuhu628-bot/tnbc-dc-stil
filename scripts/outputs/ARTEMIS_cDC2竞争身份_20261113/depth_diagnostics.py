from pathlib import Path
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
t=pd.read_csv(out.parent/"ARTEMIS_cDC2身份诊断_20261113/999个原cDC2逐细胞追踪.tsv.gz",sep="\t")
t["any_competing"]=t.other_DC_positive | t.mono_exclusion
t["own_positive_excluded"]=t.cDC2_positive & t.any_competing
flags=["cDC2_positive","pDC_positive","cDC1_positive","mDC_positive","mono_exclusion","any_competing","own_positive_excluded","cDC2_supported"]
def summarize(keys):
    g=t.groupby(keys,observed=True)
    rows=g[flags].sum().join(g.size().rename("original_cDC2"))
    for f in flags:
        denominator=rows.cDC2_positive if f=="own_positive_excluded" else rows.original_cDC2
        rows[f+"_rate"]=rows[f]/denominator.replace(0,np.nan)
    return rows
a=summarize(["depth_quartile"])
b=summarize(["donor_id","depth_quartile"])
assert a.cDC2_positive.sum()==513 and a.own_positive_excluded.sum()==213 and a.cDC2_supported.sum()==300
for name,frame in [("三类深度读数",a),("逐患者深度读数",b)]:
    frame.to_csv(out/(name+".tsv"),sep="\t",encoding="utf-8-sig")
low=b.xs(1,level="depth_quartile")
high=b.xs(4,level="depth_quartile")
paired=high.join(low,lsuffix="_Q4",rsuffix="_Q1",how="inner")
paired=paired[(paired.original_cDC2_Q4>=3)&(paired.original_cDC2_Q1>=3)]
deltas=pd.DataFrame({f:paired[f+"_rate_Q4"]-paired[f+"_rate_Q1"] for f in ["cDC2_positive","any_competing","cDC2_supported"]})
deltas.to_csv(out/"同患者高低深度差.tsv",sep="\t",encoding="utf-8-sig")
print(a[["original_cDC2","cDC2_positive_rate","any_competing_rate","own_positive_excluded_rate","cDC2_supported_rate"]].to_string())
print(len(paired),deltas.median().to_dict(),deltas.gt(0).sum().to_dict())
