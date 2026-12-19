from pathlib import Path
import json, sys
import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT/"work/breast_batch46"))
from metadata_range_io import MetadataRangeIO

def write(df,name):
    df.to_csv(OUT/(name+".tsv"),sep="\t",encoding="utf-8-sig")

ref=pd.read_csv(next((ROOT/"work/ARTEMIS_cDC2_competing_20261113").glob("*raw_counts*.gz")),index_col=0)
assert ref.shape==(58219,44) and (ref>=0).all().all()
parts=ref.index.to_series().str.extract(r"^(ENSG\d+)(?:\.\d+)?\|(.*)$")
ref=ref.loc[parts[0].notna()].copy()
ref.index=parts.loc[parts[0].notna(),0]
assert ref.index.is_unique
features=pd.read_csv(ROOT/"outputs/breast_batch45/batch45_ARTEMIS_实际raw特征身份.tsv",sep="\t").set_index("feature_id")
symbols=parts.loc[parts[0].notna()].set_index(0)[1]
cpm=ref.div(ref.sum())*1e6
x=np.log2(1+cpm)
donors=[1,3,4]
prefix={"DC2":"DC2-CD5pos","DC3":"DC3","Mono":"Mono-CD88pos","pDC":"pDC","AS_DC":"AS-DC"}
profiles={}
for name,p in prefix.items():
    v=x[[f"{p}-d{i}" for i in donors]].copy()
    v.columns=donors
    if name=="DC2":
        neg=x[[f"DC2-CD5neg-d{i}" for i in donors]].copy()
        neg.columns=donors
        v=(v+neg)/2
    profiles[name]=v
gmt=ROOT/"work/Wu_region_identifiability_20261111/h.all.v7.0.symbols.gmt"
ignore=set("LILRA4 IL3RA CLEC4C TCF4 CLEC10A FCER1A CD1C XCR1 CLEC9A CADM1 CCR7 CCL19 FSCN1 LAMP3 CD5 AXL SIGLEC6 FCN1 CD14 CD163 CSF1R XIST TSIX".split())
for line in gmt.read_text().splitlines():
    f=line.split("\t")
    if f[0] in {"HALLMARK_INTERFERON_ALPHA_RESPONSE","HALLMARK_INTERFERON_GAMMA_RESPONSE"}:
        ignore.update(f[2:])
common=features.index.intersection(ref.index)
usable=common[~symbols.reindex(common).isin(ignore)&~symbols.reindex(common).str.match(r"^(MT-|RP[SL]\d|RPS4Y|DDX3Y|EIF1AY|KDM5D|UTY|USP9Y|ZFY|TMSB4Y|NLGN4Y)")]
signatures={}
rows=[]
for name,profile in profiles.items():
    contrasts=[profile-profiles[other] for other in profiles if other!=name]
    score=pd.concat([d.median(axis=1) for d in contrasts],axis=1).min(axis=1)
    ok=score.gt(0)&profile.median(axis=1).ge(1)
    for d in contrasts:
        ok &= d.gt(0).sum(axis=1).ge(2)
    chosen=score.loc[usable].loc[ok.reindex(usable)].sort_values(ascending=False,kind="stable").head(15)
    signatures[name]=chosen.index.tolist()
    for gene,value in chosen.items():
        rows.append(dict(program=name,gene_id=gene,reference_symbol=symbols[gene],
                         artemis_symbol=features.loc[gene,"feature_name"],minimum_paired_log_difference=value))
write(pd.DataFrame(rows),"五类门外基因")
genes=list(dict.fromkeys(g for group in signatures.values() for g in group))
print("reference panels", {k:len(v) for k,v in signatures.items()},flush=True)
selected=[f"{p}-d{i}" for i in donors for p in ["DC2-CD5pos","DC2-CD5neg","DC3","Mono-CD88pos","Mono-CD88neg","pDC","AS-DC","DC2-BTLA-S","DC3-CD163-S","Mono-CD88pos-S"]]
write(pd.DataFrame({k:x.loc[v,selected].mean() for k,v in signatures.items()}),"参考刺激与未刺激程序")
old=OUT.parent/"ARTEMIS_cDC2身份诊断_20261113"
t=pd.read_csv(old/"999个原cDC2逐细胞追踪.tsv.gz",sep="\t").set_index("source_row_index")
cells=pd.read_csv(OUT.parent/"ARTEMIS四类谱系复核_20261113/盲态逐细胞标记计数.tsv.gz",sep="\t")
cells=cells.loc[cells.group.eq("same_trial_heldout")].set_index("source_row_index")
m=pd.read_csv(old/"同一41位Mac_IFN逐细胞规则命中.tsv.gz",sep="\t").set_index("source_row_index")
flags={
 "cDC2_supported":t.index[t.cDC2_supported],
 "only_insufficient":t.index[t.gate_pattern.eq("insufficient_cDC2_markers_only")],
 "pDC_four":t.index[t.pDC_detected_genes.eq(4)],
 "pDC_four_AXL_SIGLEC6":t.index[t.pDC_detected_genes.eq(4)&t.AXL_SIGLEC6_conflict],
 "pDC_four_other":t.index[t.pDC_detected_genes.eq(4)&~t.AXL_SIGLEC6_conflict],
 "weak_pair":t.index[t.IL3RA.gt(0)&t.TCF4.gt(0)&t.LILRA4.eq(0)&t.CLEC4C.eq(0)],
 "mono_flag":t.index[t.mono_exclusion],
 "mature_flag":t.index[t.mDC_positive],
 "Mac_IFN_hit":m.index[m.cDC2_supported],
 "Mac_IFN_no_hit":m.index[~m.cDC2_supported],
}
for state in ("pDC","mDC","cDC1","mono-class"):
    flags["author_"+state]=cells.index[cells.cell_state.eq(state)]
base=ROOT/"work/breast_batch45"
asset=json.loads((base/"artemis_collection_current.json").read_bytes())["datasets"][0]
file=asset["assets"][0]
reader=MetadataRangeIO(file["url"],int(file["filesize"]),base/"artemis_range_cache"/asset["dataset_version_id"])
def deny(*a,**k): raise RuntimeError("Expected these expression rows in verified cache")
reader.session.get=deny
idx=cells.index.to_numpy()
ptr=np.load(ROOT/"work/breast_batch46/artemis_raw_indptr.npy")
result=[]
columns=features.loc[genes,"raw_feature_index"].to_numpy()
with reader,h5py.File(reader,"r") as h:
    raw=h["raw/X"]
    for run in np.split(idx,np.flatnonzero(np.diff(idx)>1)+1):
        for batch in np.array_split(run,max(1,(len(run)+999)//1000)):
            a,b=int(batch[0]),int(batch[-1])+1
            lo,hi=ptr[a],ptr[b]
            mat=csr_matrix((raw["data"][lo:hi],raw["indices"][lo:hi],ptr[a:b+1]-lo),shape=(b-a,32354))
            assert np.array_equal(np.asarray(mat.sum(axis=1,dtype=np.float64)).ravel(),cells.loc[batch,"verified_raw_UMI"])
            result.append(pd.DataFrame(mat[:,columns].toarray(),index=batch,columns=genes))
counts=pd.concat(result)
assert counts.index.equals(cells.index)
out=[]
detection=[]
for group,index in flags.items():
    for patient, sub in counts.loc[index].groupby(cells.donor_id):
        total=cells.loc[sub.index,"verified_raw_UMI"].sum()
        profile=np.log2(1+sub.sum()*1e6/total)
        out.append(dict(group=group,patient=patient,n_cells=len(sub),**{k:profile[v].mean() for k,v in signatures.items()}))
        for k,v in signatures.items():
            detection.append(dict(group=group,patient=patient,n_cells=len(sub),program=k,
                                  median_detected_markers=(sub[v]>0).sum(axis=1).median(),
                                  any_detected_fraction=(sub[v]>0).any(axis=1).mean()))
scores=pd.DataFrame(out)
write(scores,"ARTEMIS逐患者门外程序")
write(pd.DataFrame(detection),"ARTEMIS逐患者单细胞检出")
comparisons=[]
for group in ["only_insufficient","pDC_four","pDC_four_AXL_SIGLEC6","pDC_four_other","weak_pair","mono_flag","mature_flag","Mac_IFN_hit"]:
    for anchor in ["cDC2_supported","author_pDC","author_mono-class","Mac_IFN_no_hit"]:
        matched=scores[(scores.group==group)&(scores.n_cells>=3)].set_index("patient").join(
            scores[(scores.group==anchor)&(scores.n_cells>=3)].set_index("patient"),lsuffix="_candidate",rsuffix="_anchor",how="inner")
        for program in signatures:
            diff=matched[program+"_candidate"]-matched[program+"_anchor"]
            comparisons.append(dict(group=group,anchor=anchor,program=program,paired_patients=len(diff),
                                    median_difference=diff.median(),positive_patients=int(diff.gt(0).sum())))
write(pd.DataFrame(comparisons),"门外程序同患者对照")
print("completed",len(counts),len(scores),reader.bytes_fetched)
