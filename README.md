# Glioblastoma Radiogenomics & Survival Explorer

Interactive Streamlit research prototype and 6-stage radiogenomics workflow for glioblastoma (`n=601`, `579` observed events) across `T1`, `T2`, `T1GD`, and `FLAIR` MRI sequences, tumor sub-region labels (`1`, `2`, `4`), and molecular markers (`IDH1`, `MGMT`).

## App Features
- **Benchmark & Tertiles:** Compares 5-fold out-of-fold C-index across modality groups, summarizes risk tertile survival, and breaks down `IDH1` and `MGMT` subgroups.
- **Subject Lookup:** Inspects subject-level clinical/genomic variables and out-of-fold risk scores.
- **Sequence & Features:** Filters top radiomic risk correlations and combined-model weights by MRI sequence, tumor label, and feature class.
- **Run on Other MRI Images:** Outlines how external cohorts can adapt the pipeline.

## How Others Can Use This Pipeline on Other MRI Images
1. **Co-Registered Sequences & Masks:** Provide aligned MRI sequences per subject (e.g., `.nii.gz`) with matching segmentation labels and extract features using a locked PyRadiomics parameter YAML file.
2. **Subject Manifest & Outcomes:** Map `Subject_ID`, available clinical/molecular columns, and survival/outcome columns (`os_time_days`, `os_event`) cleanly for the target dataset.
3. **Leakage-Free Training & Harmonization:** Fit imputation, scaling, feature selection, and multi-site/scanner harmonization (such as ComBat) inside each training fold during cross-validation—or apply saved training-fold models/transformers when evaluating an external cohort.
4. **Repository Packaging:** Include `gbm_radiogenomics_app.py`, `requirements.txt`, locked configuration files, and documentation of expected inputs and outputs.

## Data Attribution & Licensing
- **Dataset:** UPENN-GBM via The Cancer Imaging Archive (TCIA), released under **CC BY 4.0** (subject to attribution and TCIA Data Usage Policy and Restrictions).
- **Dataset DOI:** `10.7937/TCIA.709X-DN49`
- **Primary Reference:** Bakas S, et al. *Scientific Data* (2022).
- **TCIA Data Usage Policy:** https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/ (downstream users must also comply with TCIA's Data Usage Policies and Restrictions).

## Academic & Institutional Note
Confirm any thesis, advisor, or institutional/ethics review requirements before making derived research artifacts publicly accessible.
