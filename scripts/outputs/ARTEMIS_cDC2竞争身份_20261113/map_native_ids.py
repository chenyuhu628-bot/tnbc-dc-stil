from pathlib import Path
import json, sys
import h5py
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT/"work/breast_batch46"))
from metadata_range_io import MetadataRangeIO
base=ROOT/"work/breast_batch45"
release=json.loads((base/"artemis_collection_current.json").read_bytes())["datasets"][0]
asset=release["assets"][0]
cache=base/"artemis_range_cache"/release["dataset_version_id"]
target=pd.read_csv(OUT.parent/"ARTEMIS_cDC2身份诊断_20261113/999个原cDC2逐细胞追踪.tsv.gz",sep="\t")
idx=target.source_row_index.to_numpy()
assert len(idx)==len(set(idx))==999 and np.all(np.diff(idx)>0)
reader=MetadataRangeIO(asset["url"],int(asset["filesize"]),cache)
original_get=reader.session.get
def bounded_get(*args,**kwargs):
    if reader.bytes_fetched >= 32 * 1024 * 1024:
        raise RuntimeError("Metadata read exceeded 32 MiB")
    return original_get(*args,**kwargs)
reader.session.get=bounded_get
def indexed(h, key, rows):
    g=h[key]
    if isinstance(g,h5py.Group):
        return g["categories"].asstr()[:][g["codes"][rows]]
    return g.asstr()[rows]
with reader,h5py.File(reader,"r") as h:
    g=h["obs"]
    name=g.attrs["_index"]
    cells=indexed(g,name,idx)
    sample=indexed(g,"orig.ident",idx)
    patient=indexed(g,"donor_id",idx)
    label=indexed(g,"cell_state",idx)
assert np.array_equal(patient,target.donor_id) and np.array_equal(label,target.cell_state)
assert pd.Index(cells).is_unique
target["release_cell_id"]=cells
target["orig_ident"]=sample
parts=target.release_cell_id.str.extract(r"^Mye_(?P<release_sample>ARTC\d+)_(?P<barcode_with_suffix>[ACGT]{16}(?:-\d+)?)$")
assert parts.notna().all().all()
target=target.join(parts)
assert target.groupby("release_sample").donor_id.nunique().eq(1).all()
assert not target[["orig_ident","release_cell_id"]].duplicated().any()
candidate=target[target.pDC_detected_genes.eq(4)]
assert len(candidate)==72 and candidate.donor_id.nunique()==30
candidate[["source_row_index","release_cell_id","orig_ident","release_sample","barcode_with_suffix","donor_id","cell_state","cDC2_positive","AXL_SIGLEC6_conflict","LILRA4","IL3RA","CLEC4C","TCF4","AXL","SIGLEC6","verified_raw_UMI","detected_raw_genes"]].to_csv(OUT/"72个候选原始条码核对.tsv",sep="\t",index=False,encoding="utf-8-sig")
target[["source_row_index","release_cell_id","orig_ident","release_sample","barcode_with_suffix","donor_id","cell_state"]].to_csv(OUT/"999个cDC2原始细胞键.tsv",sep="\t",index=False,encoding="utf-8-sig")
(OUT/"条码核验回执.json").write_text(json.dumps(dict(release=release["dataset_version_id"],rows=len(target),candidate_cells=len(candidate),candidate_patients=candidate.donor_id.nunique(),release_sample_tokens=candidate.release_sample.nunique(),new_range_bytes=reader.bytes_fetched,orig_ident_levels=candidate.orig_ident.value_counts().to_dict()),indent=2)+"\n",encoding="utf-8")
print(len(candidate),candidate.release_sample.nunique(),reader.bytes_fetched)


