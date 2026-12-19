"""Read the frozen ARTEMIS myeloid input without opening sTIL or fitting models."""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "work/breast_batch46"))
from metadata_range_io import MetadataRangeIO

STATES = ["pDC", "cDC1", "cDC2", "mDC"]


def no_network(*args, **kwargs):
    raise RuntimeError("Required bytes are absent from the local range cache")


def main():
    source = ROOT / "work/breast_batch45"
    obs_path = source / "artemis_all427823_cell_obs.tsv.gz"
    path = ROOT / "outputs/ARTEMIS_four_compartment_TIL_discovery_20261104/pDC_same_trial_new_patients_20261105/patient_inputs.tsv"
    patients = pd.read_csv(path, sep="\t", usecols=["donor_id", "group", "Mye", "DC", *STATES]).set_index("donor_id")
    assert patients.index.is_unique and patients.group.value_counts().to_dict() == {"same_trial_heldout": 41, "discovery_common": 35}
    obs = pd.read_csv(obs_path, sep="\t", usecols=["source_row_index", "donor_id", "author_cell_type", "cell_state"])
    assert np.array_equal(obs.source_row_index, np.arange(427823))
    cells = obs[obs.donor_id.isin(patients.index) & obs.author_cell_type.eq("Mye")].copy()
    observed = cells.groupby(["donor_id", "cell_state"]).size().unstack(fill_value=0).reindex(patients.index)
    assert observed[STATES].equals(patients[STATES])
    assert observed.sum(axis=1).equals(patients.Mye)
    assert observed[STATES].sum(axis=1).equals(patients.DC)

    asset = json.loads((source / "artemis_collection_current.json").read_bytes())["datasets"][0]
    h5ad = asset["assets"][0]
    cache = source / "artemis_range_cache" / asset["dataset_version_id"]
    prior = ROOT / "work/breast_batch46/artemis_B_Mye_fixed5_actual_counts.tsv.gz"
    checks = pd.read_csv(prior, sep="\t", usecols=["source_row_index", "actual_raw_UMI", "actual_raw_features"]).set_index("source_row_index")
    cells = cells.join(checks, on="source_row_index", validate="one_to_one")
    assert cells.actual_raw_UMI.notna().all()
    pointers = np.load(ROOT / "work/breast_batch46/artemis_raw_indptr.npy")
    idx = cells.source_row_index.to_numpy()
    cuts = np.flatnonzero(np.diff(idx) > 1) + 1
    reader = MetadataRangeIO(h5ad["url"], int(h5ad["filesize"]), cache)
    reader.session.get = no_network

    feature_path = ROOT / "outputs/breast_batch45/batch45_ARTEMIS_实际raw特征身份.tsv"
    features = pd.read_csv(feature_path, sep="\t")
    markers = json.loads((ROOT / "outputs/Wu_region_identifiability_20261111/Gate0核查回执.json").read_bytes())["markers"]
    genes = [gene for state in STATES for gene in markers[state]]
    # Probe released feature availability. These are not new cell-classification rules.
    extra = ["LAMP3", "CD5", "AXL", "SIGLEC6", "FCN1", "CD14", "CD163", "CSF1R"]
    genes.extend(gene for gene in extra if gene not in genes)
    gene_indices = [np.flatnonzero(features.feature_name.eq(gene)) for gene in genes]
    assert np.array_equal(features.raw_feature_index, np.arange(32354))
    assert all(len(indices) >= 1 for indices in gene_indices)
    records = []
    with reader, h5py.File(reader, "r") as h5:
        matrix = h5["raw/X"]
        assert tuple(matrix.attrs["shape"]) == (427823, 32354)
        assert np.array_equal(matrix["indptr"][:], pointers)
        for rows in np.split(idx, cuts):
            for offset in range(0, len(rows), 1200):
                batch = rows[offset:offset + 1200]
                start, stop = int(batch[0]), int(batch[-1]) + 1
                lo, hi = pointers[start], pointers[stop]
                values = matrix["data"][lo:hi]
                columns = matrix["indices"][lo:hi]
                assert np.isfinite(values).all() and (values > 0).all()
                assert np.equal(values, np.rint(values)).all()
                assert (columns >= 0).all() and (columns < len(features)).all()
                sparse = csr_matrix((values, columns, pointers[start:stop + 1] - lo),
                                    shape=(stop - start, len(features)))
                sparse.sort_indices()
                assert sparse.has_canonical_format
                counts = {gene: np.asarray(sparse[:, indices].sum(axis=1)).ravel().astype(int)
                          for gene, indices in zip(genes, gene_indices)}
                counts["source_row_index"] = batch
                counts["verified_raw_UMI"] = np.asarray(sparse.sum(axis=1, dtype=np.float64)).ravel().astype(int)
                counts["verified_raw_features"] = np.diff(pointers[start:stop + 1])
                records.append(pd.DataFrame(counts))
    assert reader.bytes_fetched == 0
    data = cells.merge(pd.concat(records), on="source_row_index", validate="one_to_one")
    assert len(data) == len(cells) == 37796
    assert (data.actual_raw_UMI == data.verified_raw_UMI).all()
    assert (data.actual_raw_features == data.verified_raw_features).all()
    data["group"] = data.donor_id.map(patients.group)
    data[["source_row_index", "donor_id", "group", "cell_state", "verified_raw_UMI", *genes]].to_csv(
        OUT / "盲态逐细胞标记计数.tsv.gz", sep="\t", index=False)
    coverage = patients.join(data.groupby("donor_id").size().rename("verified_myeloid_rows"))
    coverage.to_csv(OUT / "逐患者四类原始计数与实读覆盖.tsv", sep="\t", encoding="utf-8-sig")
    receipt = dict(
        dataset_version=asset["dataset_version_id"], matrix="raw/X", shape=[427823, 32354],
        patient_input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), patients=len(patients),
        raw_myeloid_rows=len(data), original_four_class_rows=int(patients.DC.sum()),
        raw_rows_by_cohort=data.groupby("group").size().to_dict(), checked_UMI_and_feature_counts_against_previous_extract=True,
        marker_feature_indices={gene: indices.tolist() for gene, indices in zip(genes, gene_indices)},
        new_network_bytes=reader.bytes_fetched, outcomes_loaded=False, new_labels_assigned=False, models_fit=False,
    )
    (OUT / "盲态数据核验回执.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
