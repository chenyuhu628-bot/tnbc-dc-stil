"""Outcome-blind cDC2 expression and design intake. Reads no sTIL values."""
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parents[4]
EXTENSION = Path(__file__).resolve().parents[1]
OUT = EXTENSION / "06_实际实验结果"
SOURCE = ROOT / "work/breast_batch45"
PATIENTS = ROOT / "outputs/ARTEMIS_four_compartment_TIL_discovery_20261104/pDC_same_trial_new_patients_20261105/patient_inputs.tsv"
MYELOID = ROOT / "outputs/ARTEMIS四类谱系复核_20261113/盲态逐细胞标记计数.tsv.gz"
FEATURES = ROOT / "outputs/breast_batch45/batch45_ARTEMIS_实际raw特征身份.tsv"
PTR = ROOT / "work/breast_batch46/artemis_raw_indptr.npy"
IDENTITY = ROOT / "outputs/Wu_region_identifiability_20261111/Gate0核查回执.json"
PRIOR = ROOT / "outputs/ARTEMIS_cDC2竞争身份_20261113/五类门外基因.tsv"
HALLMARK = ROOT / "work/Wu_region_identifiability_20261111/h.all.v7.0.symbols.gmt"
SUPPLEMENT = SOURCE / "artemis_SuppTables1_9.zip"
OBS = SOURCE / "artemis_all427823_cell_obs.tsv.gz"
ASSET = SOURCE / "artemis_collection_current.json"
STATES = ["pDC", "cDC1", "cDC2", "mDC"]
INPUTS = ["group", "Mye", "DC", *STATES, "grade", "T stage", "scRNA_material",
          "chemistry", "dc_of_mye", "immune_lymphoid_logratio"]
SOURCE_GENES = ["CD40", "CD80", "CD86", "RELB", "CD83"]
GENES = ["CD80", "RELB", "CD83"]
MIN_CELLS = 10

sys.path.insert(0, str(ROOT / "work/breast_batch46"))
from metadata_range_io import MetadataRangeIO


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def zrank(values):
    ranks = rankdata(values)
    return (ranks - ranks.mean()) / ranks.std()


def zscore(values):
    return (values - values.mean()) / values.std(ddof=0)


def design(data, score=None):
    x = pd.DataFrame({
        "intercept": 1.0,
        "grade3": data.grade.eq(3),
        "T2": data["T stage"].eq("T2"),
        "T3_or_T4": data["T stage"].isin(["T3", "T4"]),
        "fresh": data.scRNA_material.eq("fresh"),
        "chemistry_v2": data.chemistry.eq("3' v2"),
        "chemistry_v3_1": data.chemistry.eq("NextGem 3' v3.1"),
        "immune_lymphoid_logratio": data.immune_lymphoid_logratio,
        "dc_of_mye_rank": data.groupby("group").dc_of_mye.transform(zrank),
        "same_trial_supplement": data.group.eq("same_trial_heldout"),
    }, index=data.index, dtype=float)
    for name in STATES[:-1]:
        x[name] = 10 * data[name] / data.DC
    if score is not None:
        x["log_cell_umi"] = zscore(np.log(data.median_umi))
        x["expression_score"] = zscore(data[score])
    return x


def diagnostics(x):
    arr = x.to_numpy()
    h = np.einsum("ij,ji->i", arr, np.linalg.pinv(arr))
    rank = int(np.linalg.matrix_rank(arr))
    vif = None
    if "expression_score" in x and rank == x.shape[1]:
        vif = float(variance_inflation_factor(arr, x.columns.get_loc("expression_score")))
    return dict(n=len(x), p=x.shape[1], rank=rank, df=len(x)-rank,
                max_leverage=float(h.max()), expression_vif=vif)


def panel():
    with zipfile.ZipFile(SUPPLEMENT) as archive:
        member = next(name for name in archive.namelist() if "supp_table_8." in name)
        t8 = pd.read_excel(io.BytesIO(archive.read(member)), header=2)
    markers = t8.loc[t8["cell state"].isin(STATES)].groupby("cell state").gene.agg(set)
    require(set(markers.index) == set(STATES), "Author marker table incomplete")
    gates = json.loads(IDENTITY.read_bytes())["markers"]
    local = set(gene for name in STATES for gene in gates[name])
    local.update(["LAMP3", "CD5", "AXL", "SIGLEC6", "FCN1", "CD14", "CD163", "CSF1R"])
    prior = pd.read_csv(PRIOR, sep="\t").artemis_symbol
    ifn = set()
    for line in HALLMARK.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if fields[0] in ["HALLMARK_INTERFERON_ALPHA_RESPONSE", "HALLMARK_INTERFERON_GAMMA_RESPONSE"]:
            ifn.update(fields[2:])
    labels = set.union(*markers.tolist()) | local | set(prior)
    selected = [g for g in SOURCE_GENES if g not in labels | ifn]
    require(selected == GENES, "Deterministic panel changed")
    return {"source": SOURCE_GENES, "kept": selected,
            "excluded_labels_or_prior_identity": sorted(set(SOURCE_GENES) & labels),
            "excluded_hallmark_ifn": sorted(set(SOURCE_GENES) & ifn),
            "marker_table_counts": {k: len(v) for k, v in markers.items()}}


def refuse_network(*args, **kwargs):
    raise RuntimeError("Required range is unavailable in the local cache")


def raw_counts(cells):
    asset = json.loads(ASSET.read_bytes())["datasets"][0]
    entry = asset["assets"][0]
    version = asset["dataset_version_id"]
    reader = MetadataRangeIO(entry["url"], int(entry["filesize"]),
                             SOURCE / "artemis_range_cache" / version)
    reader.session.get = refuse_network
    feature = pd.read_csv(FEATURES, sep="\t")
    matches = [feature.loc[feature.feature_name.eq(gene)] for gene in GENES]
    require(all(len(rows) == 1 for rows in matches), "Non-unique raw gene mapping")
    mapping = {gene: {"index": int(rows.raw_feature_index.iloc[0]),
                      "feature_id": str(rows.feature_id.iloc[0])}
               for gene, rows in zip(GENES, matches)}
    columns = [item["index"] for item in mapping.values()]
    ptr = np.load(PTR)
    batches = []
    with reader, h5py.File(reader, "r") as h5:
        matrix = h5["raw/X"]
        require(tuple(matrix.attrs["shape"]) == (427823, 32354), "Raw matrix changed")
        require(np.array_equal(matrix["indptr"][:], ptr), "Raw CSR pointers changed")
        idx = cells.index.to_numpy()
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            for offset in range(0, len(run), 1200):
                batch = run[offset:offset+1200]
                a, b = int(batch[0]), int(batch[-1]) + 1
                lo, hi = ptr[a], ptr[b]
                vals = matrix["data"][lo:hi]
                require(np.isfinite(vals).all() and (vals > 0).all()
                        and np.equal(vals, np.rint(vals)).all(), "Invalid raw values")
                sparse = csr_matrix((vals, matrix["indices"][lo:hi], ptr[a:b+1]-lo),
                                    shape=(b-a, 32354))
                require(np.array_equal(np.asarray(sparse.sum(axis=1, dtype=np.float64)).ravel(),
                                       cells.loc[batch, "verified_raw_UMI"]), "Total UMI mismatch")
                subset = pd.DataFrame(sparse[:, columns].toarray().astype(int), index=batch, columns=GENES)
                batches.append(subset)
    require(reader.bytes_fetched == 0, "Unexpected network access")
    return cells.join(pd.concat(batches), validate="one_to_one"), version, mapping


def main():
    panel_result = panel()
    p = pd.read_csv(PATIENTS, sep="\t", usecols=["donor_id", *INPUTS]).set_index("donor_id")
    require(p.index.is_unique and p.group.value_counts().to_dict() ==
            {"same_trial_heldout": 41, "discovery_common": 35}, "Unexpected patient keys")
    require(p[INPUTS].notna().all().all(), "Missing design fields")
    cols = ["source_row_index", "donor_id", "group", "cell_state", "verified_raw_UMI"]
    cells = pd.read_csv(MYELOID, sep="\t", usecols=cols).set_index("source_row_index").sort_index()
    require(cells.index.is_unique and len(cells) == 37796, "Unexpected myeloid rows")
    obs = pd.read_csv(OBS, sep="\t",
                      usecols=["source_row_index", "cell_state", "donor_id"]).set_index("source_row_index")
    for col in ["cell_state", "donor_id"]:
        require(obs.loc[cells.index, col].equals(cells[col]), f"Obs mismatch: {col}")
    require(cells.donor_id.map(p.group).equals(cells.group), "Cohort mismatch")
    counts = cells.groupby(["donor_id", "cell_state"]).size().unstack(fill_value=0).reindex(p.index)
    require(counts[STATES].equals(p[STATES]) and counts.sum(axis=1).equals(p.Mye)
            and counts[STATES].sum(axis=1).equals(p.DC), "Composition mismatch")
    group = cells[cells.cell_state.eq("cDC2")]
    raw, version, mapping = raw_counts(group)
    sums = raw.groupby("donor_id")[[*GENES, "verified_raw_UMI"]].sum()
    median = raw.groupby("donor_id").verified_raw_UMI.median().rename("median_umi")
    stable = 1e4 * sums[GENES].div(sums.verified_raw_UMI, axis="index")
    per_cell = 1e4 * raw[GENES].div(raw.verified_raw_UMI, axis="index")
    avg = np.log1p(per_cell).groupby(raw.donor_id).mean()
    patient_scores = pd.DataFrame({
        "pseudo": np.log1p(stable).mean(axis=1),
        "equal_cell": avg.mean(axis=1),
        "median_umi": median,
        **{f"n_{gene}": sums[gene] for gene in GENES},
    })
    a = p.join(patient_scores, validate="one_to_one")
    eligible = a.loc[a.cDC2.ge(MIN_CELLS)].copy()
    uni = eligible.loc[eligible.group.eq("same_trial_heldout")]
    detected = {gene: int(eligible[f"n_{gene}"].gt(0).sum()) for gene in GENES}
    matrices = {name: diagnostics(design(eligible, key)) for name, key in
                [("base", None), ("main", "pseudo"), ("sensitivity", "equal_cell")]}
    gate = (len(eligible) >= 50 and len(detected) == 3
            and all(value >= len(eligible)/2 for value in detected.values())
            and all(item["rank"] == item["p"] and item["df"] >= 15 and item["max_leverage"] < 0.8
                    and (item["expression_vif"] is None or item["expression_vif"] <= 5)
                    for item in matrices.values()))
    rows = eligible.reset_index()
    out = OUT / "01_无结局患者表达与纳入.tsv"
    rows.to_csv(out, sep="\t", index=False)
    cover = (p.groupby("group")[STATES].agg(["sum", "median"]).round(2))
    cover.to_csv(OUT / "02_原标签细胞覆盖.tsv", sep="\t")
    a["eligible"] = a.cDC2.ge(MIN_CELLS)
    a[["group", "DC", "Mye", *STATES, "eligible"]].to_csv(
        OUT / "03_逐患者盲态覆盖.tsv", sep="\t")
    receipt = {
        "time_utc8": now(), "outcome_read": False, "local_bytes_only": True,
        "dataset_version": version, "panel": panel_result, "raw_mapping": mapping,
        "myeloid_rows_matched": len(cells), "cDC2_rows_raw_UMI_verified": len(raw),
        "eligible_cDC2_rows": int(eligible.cDC2.sum()),
        "eligible": eligible.group.value_counts().to_dict(),
        "cDC2_eligible_min_median_max": [int(eligible.cDC2.min()), float(eligible.cDC2.median()), int(eligible.cDC2.max())],
        "median_umi_min_median_max": [float(eligible.median_umi.min()), float(eligible.median_umi.median()), float(eligible.median_umi.max())],
        "patients_with_nonzero_raw_counts": detected,
        "patients_with_all_three_zero": int(eligible[[f"n_{g}" for g in GENES]].eq(0).all(axis=1).sum()),
        "score_spearman_with_cell_count": float(eligible.pseudo.corr(eligible.cDC2, method="spearman")),
        "score_spearman_with_median_umi": float(eligible.pseudo.corr(eligible.median_umi, method="spearman")),
        "matrix": matrices, "restricted_41_same_design": diagnostics(design(uni).drop(columns="same_trial_supplement")),
        "input_sha256": {str(path.relative_to(ROOT)): sha(path) for path in
                         [PATIENTS, MYELOID, OBS, ASSET, FEATURES, PTR, IDENTITY, PRIOR, HALLMARK, SUPPLEMENT]},
        "intake_sha256": sha(out), "preflight_code_sha256": sha(Path(__file__)), "pass": gate,
    }
    (OUT / "04_盲态准入.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: receipt[key] for key in ["eligible", "matrix", "patients_with_nonzero_raw_counts", "pass"]}))


if __name__ == "__main__":
    main()
