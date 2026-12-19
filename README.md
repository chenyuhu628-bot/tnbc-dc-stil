# Dendritic cell composition and stromal lymphocytes in triple-negative breast cancer

This repository contains the analysis scripts for a secondary analysis of the ARTEMIS single-cell cohort. It examines how the proportions of four dendritic cell subsets relate to pathology scores for stromal tumor-infiltrating lymphocytes. External cohorts provide exploratory comparisons.

## Check the reported estimates

Download the repository and run the following command from its root with Python 3.9 or later. Supply the supplementary workbook (Online Resource 2, Tables S1–S15) separately. During review, use the workbook included with the manuscript. The workbook and study data are not hosted here.

```sh
python verify.py /path/to/ESM_2.xlsx
```

This offline check uses only the Python standard library. It reads the saved aggregate workbook, verifies file hashes for this archive and checks the three pDC contrasts, the percentage scale, the post hoc cDC2 versus mDC contrast, two gains in model fit, the M5 estimates, the external correlations and the maturation-related coefficient. It recomputes the gains from unrounded R² values and the conditional contrast from two coefficients. It does not fit patient-level models.

## Interpretation

The ARTEMIS screening and additional groups belong to one trial. Historical filenames and variable names use discovery and heldout for these groups. The pDC association in the additional group had been examined before the three pDC contrasts were specified. The nested comparisons were post hoc. The 0.204 gain and the cDC2 versus mDC coefficient refer to the same term. External correlations use only pDC and cDC2. Use the estimates in Tables S1–S15 of Online Resource 2.

## Source data

- ARTEMIS, [Yan et al.](https://doi.org/10.1038/s41586-026-10469-9), supplementary tables 1, 7 and 8, SRA PRJNA1041570 and [CELLxGENE](https://cellxgene.cziscience.com/collections/ceef2841-5333-46ac-92ef-ccbe0c20fe55), dataset version e94bd3cc-6271-424a-baac-12f8eb320a0e. [Original analysis code](https://github.com/navinlabcode/tnbc-chemo/tree/af617b8166b3d7fd4cb5a1c0e70249cd7cce83e1).
- [BioKey](https://doi.org/10.1038/s41591-021-01323-8), [Chen atlas](https://doi.org/10.1093/nargab/lqaf217) and [Cha](https://doi.org/10.1038/s41523-024-00695-7), GEO GSE261774. Reference studies use GSE151073 and GSE170673.

## Analysis source files

The scripts preserve the original relative layout under scripts/. Work from a separate copy. Obtain the upstream inputs under their own terms and recreate the project-specific data paths and intermediate files before running individual analyses. No patient-level rows, barcodes, expression matrices, clinical source tables, models or original slides are supplied. Some upstream preparation files and runtime-specific paths are required outside this archive. The archived scripts are provided for methodological inspection and adaptation. Only the aggregate verification command was tested for this release.

| Tables | Entry points and inputs |
| --- | --- |
| S1–S3 | Under work/ARTEMIS_four_compartment_TIL_discovery_20261104, inspect run_missing_TIL_corrected.py, run_pDC_same_trial_new_patients.py, run_pDC_vs_total_DC.py and run_pDC_within_DC.py. The composition model reads patient_inputs.tsv in the same-trial output folder. |
| S4–S7 | raw_stil.py, fit_native_diagnostic.py, run_sensitivity.py and ARTEMIS_DC_count_depth_20261201/run.py use processed patient tables and subset counts. |
| S8–S9 | run_sensitivity.py and the identity and marker scripts in outputs/ use group indicators, reference programs, cell counts and upstream annotation keys. |
| S10–S11 | score_M5_seurat.R, compare_M5_scores.py and run_ifn.py use epithelial profiles and paired score tables. |
| S12 | Cha_external_20261201/reproducibility/scripts contains the mapping and external association procedures. |
| S13–S14 | run_nb_offset.py and run_sensitivity.py cover counts and selected ancillary analyses. Additional exploratory findings are documented in Online Resource 1, section S8. |
| S15 | The 17_Final_evidence_extension scripts preflight.py and fit_locked.py use the public count matrix and patient-level covariates. |

Use Python with NumPy, pandas, SciPy and statsmodels for the core regressions. Cell-level preparation may additionally need h5py and anndata. Seurat and Azimuth procedures require their original R environments, specified in Online Resource 1. Use a UTF-8 filesystem for the archived paths. The release replaces two machine-specific project roots with relative paths and checks the number of v2 samples without recording a case identifier. These adaptations do not change the archived results.
