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

    df_oof_metrics = load_csv("06_true_full_oof_model_metrics.csv")
    df_oof_risk = load_csv("06_true_full_oof_survival_risk_scores.csv")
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
        st.header("1. Cohort & Overview")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Cohort Size", "n = 601", "UPENN-GBM")
        with c2:
            st.metric("MRI Sequences", "4 (T1, T2, T1GD, FLAIR)", "Full Pipeline Scope")
        with c3:
            st.metric("Clinical Baseline C-index", "0.6237", "Leakage-Free OOF")
        with c4:
            st.metric("Radiogenomics C-index", "0.6029", "Leakage-Free OOF")

        st.markdown(
            """
            - **Main Thesis Scope:** Multi-sequence MRI (`T1`, `T2`, `T1GD`, `FLAIR`) with tumor sub-compartment masks (including `Label 2`) paired with clinical variables (`Age_at_scan_years`, `KPS`, `GTR_over90percent`), molecular markers (`IDH1`, `MGMT`), and survival endpoints (`os_time_days`, `os_event`).
            - **Focused Sub-Study Scope:** Streamlined `T1GD` + `FLAIR` sub-study emphasizing contrast-enhancing tumor and peritumoral edema/infiltration.
            - **Cloud Data Footprint:** Lean precomputed summary CSVs in `cloud_data/` keep web and mobile loading fast without uploading raw NIfTI scans or bulky intermediate files.
            """
        )

        if df_stage5 is not None:
            st.subheader("Stage 5 Risk & Cohort Profiles")
            st.dataframe(df_stage5, use_container_width=True)

    with tab2:
        st.header("2. Modality & OOF Performance")
        if df_5group is not None:
            st.subheader("5-Group Modality Comparison")
            st.dataframe(df_5group, use_container_width=True)
        if df_oof_metrics is not None:
            st.subheader("Out-of-Fold (OOF) Model Metrics")
            st.dataframe(df_oof_metrics, use_container_width=True)
        if df_oof_risk is not None:
            st.subheader("Out-of-Fold (OOF) Survival Risk Scores")
            st.dataframe(df_oof_risk.head(50), use_container_width=True)
        if df_5group is None and df_oof_metrics is None and df_oof_risk is None:
            st.info("OOF performance CSVs not found in `cloud_data/`.")

    with tab3:
        st.header("3. Radiogenomic Biomarkers")
        if df_top_feat is not None:
            st.subheader("Top Out-of-Fold Radiogenomic Features")
            st.dataframe(df_top_feat, use_container_width=True)
        else:
            st.info("`07_true_full_oof_top_features.csv` not found in `cloud_data/`.")

    with tab4:
        st.header("4. Combined Clinical + Radiogenomics")
        if df_comb_top is not None:
            st.subheader("Top Combined Model Features")
            st.dataframe(df_comb_top, use_container_width=True)
        if df_comb_oof is not None:
            st.subheader("Combined Clinical + Radiogenomic OOF Predictions")
            st.dataframe(df_comb_oof, use_container_width=True)
        if df_comb_top is None and df_comb_oof is None:
            st.info("Combined model CSVs not found in `cloud_data/`.")

    with tab5:
        st.header("5. Thesis Discussion & Replication")

        m1, m2 = st.columns(2)
        with m1:
            st.metric(
                label="Clinical + Molecular Baseline (OOF C-index)",
                value="0.6237",
                delta="+0.0208 vs. Radiogenomics Alone",
            )
        with m2:
            st.metric(
                label="Multi-Sequence Radiogenomics (OOF C-index)",
                value="0.6029",
                delta="UPENN-GBM (n = 601)",
            )

        st.subheader("1. Clinical vs. Radiogenomic Performance")
        st.markdown(
            """
            - **Clinical Baseline Advantage (`0.6237` vs. `0.6029` C-index):** Under strict leakage-free out-of-fold evaluation, clinical covariates (`Age_at_scan_years`, `KPS`, `GTR_over90percent`) and molecular markers (`IDH1`, `MGMT`) provide higher standalone overall survival discrimination than high-dimensional radiomics alone.
            - **Feature Dimensionality & Multi-Scanner Variance:** High-dimensional radiomic feature spaces across four MRI sequences (`T1`, `T2`, `T1GD`, `FLAIR`) carry collinearity and multi-scanner heterogeneity relative to `n = 601`, making leakage-free cross-validation essential to avoid optimistic bias.
            - **Complementary Prognostic Role:** Radiomics complements—rather than replaces—clinical and molecular factors by capturing non-invasive spatial tumor heterogeneity and peritumoral tissue patterns.
            """
        )

        st.subheader("2. How These Results Predict Glioblastoma Radioresistance")
        st.markdown(
            """
            - **Overall Survival as a Clinical Surrogate:** Because glioblastoma patients receive post-resection chemoradiotherapy, shorter out-of-fold overall survival (`os_time_days`) serves as a clinical surrogate for **treatment resistance and early post-radiotherapy progression**.
            - **Peritumoral Edema & Microscopic Infiltration (`FLAIR` / `Label 2`):** `FLAIR` features within tumor sub-compartment `Label 2` reflect peritumoral edema and infiltrative margins—zones where invasive tumor cells and hypoxic microenvironments can evade high-dose radiation and drive relapse.
            - **Integration with Molecular & Clinical Risk:** Combining `FLAIR` and `Label 2` spatial markers with `IDH1` status, `MGMT` promoter methylation, resection extent (`GTR_over90percent`), age, and `KPS` links imaging phenotypes with tumor biology and treatment response.
            - **Developmental Scope:** Because overall survival reflects multiple clinical and molecular drivers—without direct clonogenic radiosensitivity assays or voxel-level radiotherapy dose maps—these findings represent a **non-invasive surrogate stratification pathway** for precision radiotherapy research and external validation.
            """
        )

        st.subheader("3. Applying This Pipeline to Other MRI Cohorts")
        st.markdown(
            """
            1. **Co-Registered MRI Sequences & Masks:** Supply co-registered MRI sequences (`T1`, `T2`, `T1GD`, `FLAIR`, or a `T1GD` + `FLAIR` subset) and consistent tumor masks (`Label 2` and companion labels) using standardized resampling and intensity normalization.
            2. **Locked PyRadiomics Parameter YAML:** Run feature extraction with the exact reference PyRadiomics YAML configuration so discretization, filters, and feature definitions match the training pipeline.
            3. **Clinical, Molecular & Survival Schema Alignment:** Map external tables to `os_time_days`, `os_event`, `Age_at_scan_years`, `KPS`, `GTR_over90percent`, `IDH1`, and `MGMT` while observing dataset governance and licensing rules (such as TCIA CC BY 4.0).
            4. **Leakage-Free Validation & External Inference:** Fit scalers, feature selectors, and harmonization strictly inside training folds, and apply frozen training-fold transformers and models directly to external MRI cohorts without refitting on test outcomes.
            """
        )

        st.subheader("4. Conclusion")
        st.info(
            "In the UPENN-GBM cohort (n = 601), clinical and molecular predictors achieve stronger standalone overall survival discrimination (0.6237 C-index) than multi-sequence radiogenomics alone (0.6029 C-index), while FLAIR and peritumoral Label 2 features highlight key spatial correlates of tumor infiltration and radioresistance. This leakage-free, version-controlled dashboard establishes a transparent foundation for precision radiotherapy risk stratification, focused T1GD + FLAIR sub-studies, and multi-institutional MRI replication."
        )


if __name__ == "__main__":
    main()