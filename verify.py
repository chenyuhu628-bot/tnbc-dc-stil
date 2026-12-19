"""Verify reported results against aggregate Online Resource 2, using Python 3.9+."""
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import hashlib, math, sys
here=Path(__file__).resolve().parent
for line in (here/"SHA256SUMS").read_text(encoding="utf8").splitlines():
    digest,name=line.split("  ",1)
    if hashlib.sha256((here/name).read_bytes()).hexdigest()!=digest:
        raise ValueError("Checksum mismatch: "+name)
book=Path(sys.argv[1]) if len(sys.argv)>1 else here.parent/"ESM_2.xlsx"
if not book.is_file(): raise SystemExit("Provide the path to ESM_2.xlsx as the first argument.")
def parse(z,key):
    return ET.fromstring(z.read(key))
with ZipFile(book) as z:
    refs={r.get("Id"):r.get("Target") for r in parse(z,"xl/_rels/workbook.xml.rels")}
    sheets={x.get("name"):refs[next(v for k,v in x.attrib.items() if k.endswith("}id"))] for x in parse(z,"xl/workbook.xml").findall(".//{*}sheet")}
    if list(sheets)!=["Index"]+["S%d"%i for i in range(1,16)]:raise ValueError("Unexpected workbook version")
    strings=["".join(node.itertext()) for node in parse(z,"xl/sharedStrings.xml")]
    def rows(name):
        path=sheets[name]
        root=parse(z,path.lstrip("/") if path.startswith("/") else "xl/"+path)
        for row in root.findall(".//{*}row"):
            values={}
            for c in row.findall("{*}c"):
                col=c.get("r").rstrip("0123456789")
                v=c.findtext("{*}v")
                if v is None:continue
                t=c.get("t","n")
                if t=="e":raise ValueError((name,col,v))
                values[col]=strings[int(v)] if t=="s" else float(v) if t=="n" else v
            yield values
    tables={name:list(rows(name)) for name in sheets}
def one(tab,*terms):
    hits=[r for r in tables[tab] if (tab!="S3" or "J" in r) and all(r.get(c)==v for c,v in zip("ABCDEFG",terms))]
    if len(hits)!=1:raise ValueError((tab,terms,hits))
    return hits[0]
n=0
def check(value,expected,decimals):
    global n
    if not math.isclose(round(value,decimals),expected,abs_tol=1e-10,rel_tol=0):raise ValueError((value,expected))
    n+=1
for key,beta in [("cDC2",0.267),("cDC1",0.286),("mDC",-0.239)]:
    r=one("S3","Additional","DC_ge20",key)
    check(r["D"],41,0)
    check(r["E"],beta,3)
    if key=="cDC2":
        check(r["I"],0.101,3)
        check(r["J"],0.433,3)
    elif not r["I"]<0<r["J"]:raise ValueError(key)
r=one("S4","midpoint_2.5","cDC2")
for col,v in zip("EGH",[6.37,1.73,11.01]):check(r[col],v,2)
r=one("S5","Mfull","cDC2","mDC")
for col,v in zip("DFG",[-0.506,-0.789,-0.223]):check(r[col],v,3)
check(one("S5","Mfull","pDC","mDC")["D"]-one("S5","Mfull","pDC","cDC2")["D"],r["D"],12)
for model,v in [("MP",0.205),("MP_plus_cDC1",0.204)]:
    gain=one("S5","Mfull",41)["I"]-one("S5",model,41)["I"]
    check(gain,v,3)
    check(one("S5",model,"Mfull")["E"],round(gain,12),12)
for key,v in zip("ABC",[0.287,0.278,0.286]):
    check(one("S10",31,key,"HC3 available","cDC2")["E"],v,3)
for group,setting,size,rho in [("Cha_Asan","primary_d_ge10",10,0.55),("BioKey_original_Chen_labels","original_all7",7,0.50)]:
    row=one("S12",group,setting)
    check(row["C"],size,0)
    check(row["F"],rho,2)
    if not row["G"]<0<row["H"]:raise ValueError(group)
for section,value in [("C   ",-0.011),("D   ",0.260)]:
    active=False
    found=[]
    for row in tables["S15"]:
        label=str(row.get("A",""))
        if label[:1] in list("ABCDE") and label[1:4]=="   ":active=label.startswith(section)
        if active and label=="Depth and score":found.append(row["D"])
    if len(found)!=1:raise ValueError(section)
    check(found[0],value,3)
print("Verified archive checksums, 15 tables and",n,"numeric comparisons. No individual records were read.")
