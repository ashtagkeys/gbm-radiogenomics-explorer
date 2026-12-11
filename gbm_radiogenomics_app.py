from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="GBM Radiogenomics Explorer (UPENN-GBM, n=601)",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
CLOUD_DATA_DIR = BASE_DIR / "cloud_data"


@st.cache_data
def load_csv(filename: str) -> pd.DataFrame | None:
    path = CLOUD_DATA_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    return None


def main():
    st.title("AI-Driven MRI Radiomics & Radiogenomics in Glioblastoma (n = 601)")
    st.caption(
        "UPENN-GBM 6-Stage Leakage-Free Out-of-Fold (OOF) Pipeline — "
        "Clinical vs. Radiogenomic Survival & Biomarker Explorer"
    )

    df_top_feat = load_csv("07_true_full_oof_top_features.csv")
    df_stage5 = load_csv("07_true_full_stage5_risk_and_profiles.csv")
    df_comb_oof = load_csv("08_true_full_combined_clinical_radiogenomic_oof.csv")
    df_comb_top = load_csv("08_true_full_combined_top_model_features.csv")
    df_5group = load_csv("08_true_full_full_5group_modality_comparison.csv")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Cohort & Overview",
        "2. Modality & OOF Performance",
        "3. Radiogenomic Biomarkers",
        "4. Combined Clinical + Radiogenomics",
        "5. Thesis Discussion & Replication",
    ])

    with tab1:
        st.header("Cohort Overview & Pipeline Architecture")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Cohort Size", "n = 601", "UPENN-GBM (4 MRI Sequences)")
        with c2:
            st.metric("Clinical Baseline (OOF C-index)", "0.6237", "Age, KPS, GTR, IDH1, MGMT")
        with c3:
            st.metric("Radiogenomics (OOF C-index)", "0.6029", "Leakage-Free OOF Evaluation")

        st.markdown(
            """
            - **Full Thesis Scope:** Multi-sequence MRI (`T1`, `T2`, `T1GD`, `FLAIR`) with tumor sub-compartment masks (including `Label 2`) paired with clinical covariates (`Age_at_scan_years`, `KPS`, `GTR_over90percent`), molecular markers (`IDH1`, `MGMT`), and overall survival (`os_time_days`, `os_event`).
            - **Focused Sub-Study Direction:** A streamlined `T1GD` + `FLAIR` sub-study emphasizing contrast-enhancing tumor core and peritumoral edema/infiltration.
            - **Reproducibility Boundary:** Raw NIfTI MRI scans and bulky intermediate files remain local; `cloud_data/` holds lean summary outputs for fast browser and mobile exploration.
            """
        )

        if df_stage5 is not None:
            st.subheader("Stage 5 Risk & Cohort Profiles Preview")
            st.dataframe(df_stage5.head(25), use_container_width=True)

    with tab2:
        st.header("Modality Comparison & Out-of-Fold (OOF) Performance")
        if df_5group is not None:
            st.dataframe(df_5group, use_container_width=True)
        else:
            st.info("`08_true_full_full_5group_modality_comparison.csv` not found in `cloud_data/`.")

    with tab3:
        st.header("Top Radiogenomic Biomarkers (`FLAIR`, `Label 2`, `IDH1`, `MGMT`)")
        if df_top_feat is not None:
            st.dataframe(df_top_feat, use_container_width=True)
        else:
            st.info("`07_true_full_oof_top_features.csv` not found in `cloud_data/`.")

    with tab4:
        st.header("Combined Clinical & Radiogenomic Modeling")
        if df_comb_top is not None:
            st.subheader("Top Combined Model Features")
            st.dataframe(df_comb_top, use_container_width=True)
        if df_comb_oof is not None:
            st.subheader("Combined OOF Predictions Preview")
            st.dataframe(df_comb_oof.head(25), use_container_width=True)
        if df_comb_top is None and df_comb_oof is None:
            st.info("Combined model CSV files not found in `cloud_data/`.")

    with tab5:
        st.header("Thesis Results Interpretation, Radioresistance & External Replication")

        m1, m2 = st.columns(2)
        with m1:
            st.metric(
                label="Clinical + Molecular Baseline (Pooled OOF C-index)",
                value="0.6237",
                delta="+0.0208 vs. Radiogenomics Alone",
            )
        with m2:
            st.metric(
                label="Multi-Sequence Radiogenomics (Pooled OOF C-index)",
                value="0.6029",
                delta="n = 601 UPENN-GBM Cohort",
            )

        st.subheader("1. Clinical vs. Radiogenomic Performance")
        st.markdown(
            """
            - **Clinical Prognostic Strength (`0.6237` vs. `0.6029` C-index):** Under strict, leakage-free out-of-fold (OOF) evaluation, structured clinical variables (`Age_at_scan_years`, `KPS`, `GTR_over90percent`) together with molecular status (`IDH1`, `MGMT`) achieve higher overall survival discrimination than high-dimensional radiomics alone.
            - **High-Dimensionality & Multi-Scanner Variance:** Extracting numerous radiomic features across four MRI sequences (`T1`, `T2`, `T1GD`, `FLAIR`) introduces feature collinearity and residual multi-scanner variability relative to sample size (`n = 601`), penalizing unregularized high-dimensional models under strict OOF validation.
            - **Complementary Value:** Radiomics does not replace clinical and molecular staging; instead, it adds non-invasive spatial phenotyping of tumor heterogeneity and peritumoral tissue structure.
            """
        )

        st.subheader("2. How These Results Predict Glioblastoma Radioresistance")
        st.markdown(
            """
            - **Survival as a Clinical Surrogate:** Because UPENN-GBM patients undergo standard-of-care chemoradiotherapy after resection, shortened out-of-fold overall survival (`os_time_days`) serves as a clinical surrogate for **treatment resistance and early post-radiotherapy progression**, identifying high-risk patients whose tumors resist standard management.
            - **Peritumoral Edema & Invasion (`FLAIR` / `Label 2`):** `FLAIR` features within tumor sub-compartment `Label 2` capture peritumoral vasogenic edema and microscopic infiltrative margins—an anatomical zone harboring migrating glioma stem-like cells and hypoxic niches that evade high-dose irradiation and drive recurrence.
            - **Molecular & Clinical Context (`IDH1`, `MGMT`, `GTR`, `Age`, `KPS`):** Integrating `FLAIR` and `Label 2` spatial features with `IDH1` mutation status, `MGMT` promoter methylation, surgical resection extent, age, and performance status links macroscopic tissue heterogeneity with cellular DNA-repair and treatment-response biology.
            - **Developmental Scope:** Because overall survival reflects multifactorial clinical and molecular influences—and lacks direct clonogenic radiosensitivity assays or pixel-level radiotherapy dose maps—this workflow provides a **non-invasive surrogate stratification pathway** to inform precision radiotherapy and future external validation.
            """
        )

        st.subheader("3. Applying This Pipeline to Other MRI Cohorts")
        st.markdown(
            """
            Other researchers can apply this pipeline to independent MRI datasets by following four reproducibility requirements:
            1. **Co-Registered MRI Sequences & Masks:** Provide co-registered MRI sequences (`T1`, `T2`, `T1GD`, `FLAIR`, or a `T1GD` + `FLAIR` subset) and consistent tumor segmentation masks (`Label 2` and companion labels) with standardized spatial resampling and intensity normalization.
            2. **Locked PyRadiomics Parameter YAML:** Extract features using the exact reference PyRadiomics YAML configuration so gray-level discretization, image filters, and feature definitions stay identical across cohorts.
            3. **Clinical, Molecular & Survival Schema Mapping:** Align external clinical tables to `os_time_days`, `os_event`, `Age_at_scan_years`, `KPS`, `GTR_over90percent`, `IDH1`, and `MGMT` while respecting dataset governance and licensing terms (such as TCIA CC BY 4.0).
            4. **Leakage-Free Validation & External Inference:** Fit scalers, feature selectors, and harmonization strictly within training folds during cross-validation, and apply frozen training-fold transformers and models directly to external MRI cohorts without refitting on test labels.
            """
        )

        st.subheader("4. Conclusion")
        st.info(
            "In the UPENN-GBM cohort (n = 601), clinical and molecular predictors provide the strongest standalone overall survival discrimination (0.6237 C-index), while multi-sequence MRI radiomics (0.6029 C-index)—anchored by FLAIR and peritumoral Label 2 features—provides reproducible, non-invasive spatial characterization of glioblastoma heterogeneity. Together, this leakage-free, git-versioned framework establishes a transparent foundation for precision radiotherapy risk stratification, focused T1GD + FLAIR sub-studies, and multi-institutional MRI replication."
        )


if __name__ == "__main__":
    main()