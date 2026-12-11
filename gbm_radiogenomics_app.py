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
        "Benchmarks, Subject Lookup, Sequence & Feature Explorer, Replication & Thesis Discussion"
    )

    df_oof_metrics = load_csv("06_true_full_oof_model_metrics.csv")
    df_oof_risk = load_csv("06_true_full_oof_survival_risk_scores.csv")
    df_top_feat = load_csv("07_true_full_oof_top_features.csv")
    df_stage5 = load_csv("07_true_full_stage5_risk_and_profiles.csv")
    df_mol_prof = load_csv("07_true_full_molecular_profiles.csv")
    df_grp_prof = load_csv("07_true_full_oof_group_profiles.csv")
    df_comb_oof = load_csv("08_true_full_combined_clinical_radiogenomic_oof.csv")
    df_comb_top = load_csv("08_true_full_combined_top_model_features.csv")
    df_5group = load_csv("08_true_full_full_5group_modality_comparison.csv")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Benchmark & Tertiles",
        "2. Subject Lookup",
        "3. Sequence & Features",
        "4. Run on Other MRI Images",
        "5. Thesis Discussion & Replication",
    ])

    with tab1:
        st.header("1. Benchmark & Tertiles")
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Clinical Baseline (OOF C-index)", "0.6237", "Age, KPS, GTR, IDH1, MGMT")
        with m2:
            st.metric("Radiogenomics (OOF C-index)", "0.6029", "4 Sequences (T1, T2, T1GD, FLAIR)")
        with m3:
            st.metric("Cohort Size", "n = 601", "UPENN-GBM Leakage-Free OOF")

        if df_5group is not None:
            st.subheader("5-Group Modality Benchmark")
            st.dataframe(df_5group, use_container_width=True)

        if df_oof_metrics is not None:
            st.subheader("Out-of-Fold (OOF) Model Metrics")
            st.dataframe(df_oof_metrics, use_container_width=True)

        if df_stage5 is not None:
            st.subheader("Stage 5 Risk Tertiles & Cohort Profiles")
            st.dataframe(df_stage5, use_container_width=True)

        if df_grp_prof is not None:
            st.subheader("OOF Group Profiles")
            st.dataframe(df_grp_prof, use_container_width=True)

        if (
            df_5group is None
            and df_oof_metrics is None
            and df_stage5 is None
            and df_grp_prof is None
        ):
            st.info("Benchmark and tertile CSVs not found in `cloud_data/`.")

    with tab2:
        st.header("2. Subject Lookup")

        lookup_source = None
        if df_comb_oof is not None and df_oof_risk is not None:
            source_choice = st.radio(
                "Select subject table:",
                ["Combined Clinical + Radiogenomic OOF", "OOF Survival Risk Scores"],
                horizontal=True,
            )
            lookup_source = df_comb_oof if source_choice.startswith("Combined") else df_oof_risk
        elif df_comb_oof is not None:
            lookup_source = df_comb_oof
        elif df_oof_risk is not None:
            lookup_source = df_oof_risk

        if lookup_source is not None:
            id_cols = [
                col for col in lookup_source.columns
                if any(k in col.lower() for k in ["id", "subject", "patient", "case", "upenn"])
            ]
            if id_cols:
                selected_col = id_cols[0]
                options = lookup_source[selected_col].astype(str).unique().tolist()
                query = st.text_input(f"Filter by {selected_col} (or pick below):")
                filtered_options = (
                    [o for o in options if query.strip().lower() in o.lower()]
                    if query.strip()
                    else options
                )
                if filtered_options:
                    chosen_id = st.selectbox(f"Select {selected_col}:", filtered_options)
                    matched_rows = lookup_source[lookup_source[selected_col].astype(str) == chosen_id]
                    st.subheader(f"Subject Record: {chosen_id}")
                    st.dataframe(matched_rows, use_container_width=True)
                else:
                    st.warning("No matching subject ID found for that filter.")
            else:
                st.dataframe(lookup_source.head(50), use_container_width=True)
        else:
            st.info("Subject-level OOF CSVs (`08_true_full_combined_clinical_radiogenomic_oof.csv` or `06_true_full_oof_survival_risk_scores.csv`) not found in `cloud_data/`.")

        if df_mol_prof is not None:
            st.subheader("Molecular Profiles Reference (`IDH1`, `MGMT`)")
            st.dataframe(df_mol_prof.head(50), use_container_width=True)

    with tab3:
        st.header("3. Sequence & Features")
        st.markdown(
            """
            - **Full Thesis Sequences:** `T1`, `T2`, `T1GD`, and `FLAIR` paired with tumor sub-compartment masks (including peritumoral/edema `Label 2`).
            - **Focused Sub-Study Sequences:** Streamlined `T1GD` + `FLAIR` subset targeting enhancing core and peritumoral edema/infiltration.
            """
        )

        seq_filter = st.selectbox(
            "Filter feature tables by MRI sequence keyword (optional):",
            ["All", "FLAIR", "T1GD", "T1", "T2", "Label 2"],
        )

        if df_top_feat is not None:
            st.subheader("Top Radiogenomic Features")
            feat_view = df_top_feat
            if seq_filter != "All":
                mask = feat_view.apply(
                    lambda r: r.astype(str).str.contains(seq_filter, case=False, na=False).any(),
                    axis=1,
                )
                feat_view = feat_view[mask]
            st.dataframe(feat_view, use_container_width=True)
        else:
            st.info("`07_true_full_oof_top_features.csv` not found in `cloud_data/`.")

        if df_comb_top is not None:
            st.subheader("Top Combined Clinical + Radiogenomic Features")
            comb_view = df_comb_top
            if seq_filter != "All":
                mask = comb_view.apply(
                    lambda r: r.astype(str).str.contains(seq_filter, case=False, na=False).any(),
                    axis=1,
                )
                comb_view = comb_view[mask]
            st.dataframe(comb_view, use_container_width=True)

    with tab4:
        st.header("4. Run on Other MRI Images")
        st.markdown(
            """
            Use the steps below to run this radiomics and survival workflow on independent MRI cohorts:

            1. **Prepare Co-Registered MRI Scans & Masks:** Assemble co-registered MRI sequences (`T1`, `T2`, `T1GD`, `FLAIR`, or a `T1GD` + `FLAIR` sub-study set) with consistent tumor segmentation masks (`Label 2` and companion labels), spatial resampling, and intensity normalization.
            2. **Apply Locked PyRadiomics YAML:** Extract radiomic features using the exact reference PyRadiomics YAML parameter file so discretization bin width, filters, and feature definitions stay identical to UPENN-GBM.
            3. **Align Clinical, Molecular & Survival Fields:** Standardize external cohort columns to match `Age_at_scan_years`, `KPS`, `GTR_over90percent`, `IDH1`, `MGMT`, `os_time_days`, and `os_event`, while following dataset governance and licensing terms (such as TCIA CC BY 4.0).
            4. **Run Leakage-Free External Scoring:** Keep preprocessing, feature selection, and harmonization strictly inside training folds—never refitting scalers or selectors on external evaluation targets—and export summary tables to `cloud_data/`.
            """
        )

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