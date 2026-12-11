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
            - **Clinical Leads (`0.6237` vs. `0.6029`):** Clinical and molecular predictors (`Age_at_scan_years`, `KPS`, `GTR_over90percent`, `IDH1`, `MGMT`) outperform standalone multi-sequence radiomics on out-of-fold survival discrimination.
            - **High-Dimensional Variance:** Four MRI sequences (`T1`, `T2`, `T1GD`, `FLAIR`) introduce feature collinearity and multi-scanner variability at `n = 601`, requiring leakage-free validation.
            - **Complementary Value:** Radiomics adds spatial tumor and peritumoral context alongside established clinical and molecular markers rather than replacing them.
            """
        )

        st.subheader("2. How These Results Predict Glioblastoma Radioresistance")
        st.markdown(
            """
            - **Survival as Surrogate:** Shorter post-treatment overall survival (`os_time_days`) acts as a clinical surrogate for radioresistance and early recurrence.
            - **Peritumoral Infiltration (`FLAIR` / `Label 2`):** `FLAIR` features in `Label 2` capture peritumoral edema and microscopic invasion where tumor cells and hypoxia can evade radiation.
            - **Multi-Modal Risk Context:** Pairing `FLAIR` and `Label 2` imaging patterns with `IDH1`, `MGMT`, resection status, age, and `KPS` links imaging phenotypes to treatment response.
            - **Research Scope:** Because overall survival is multifactorial and lacks direct radiosensitivity assays or dose maps, these findings serve as a surrogate stratification framework for external validation.
            """
        )

        st.subheader("3. Applying This Pipeline to Other MRI Cohorts")
        st.markdown(
            """
            1. **Co-Registered Scans & Masks:** Prepare `T1`, `T2`, `T1GD`, and `FLAIR` images with consistent masks (`Label 2` and companion labels), resampling, and normalization.
            2. **Locked PyRadiomics YAML:** Extract features with the reference YAML configuration to preserve identical filters, discretization, and definitions.
            3. **Schema & Governance Alignment:** Standardize `os_time_days`, `os_event`, `Age_at_scan_years`, `KPS`, `GTR_over90percent`, `IDH1`, and `MGMT` under applicable data terms (such as TCIA CC BY 4.0).
            4. **Leakage-Free Inference:** Fit preprocessing, selection, and harmonization strictly inside training folds before scoring external cohorts.
            """
        )

        st.subheader("4. Conclusion")
        st.markdown(
            """
            - **Benchmark Summary:** Clinical and molecular features (`0.6237` C-index) surpass standalone four-sequence radiogenomics (`0.6029` C-index) across UPENN-GBM (`n = 601`).
            - **Biological Takeaway:** `FLAIR` and `Label 2` peritumoral features highlight spatial correlates of tumor infiltration and radioresistance.
            - **Readiness:** Leakage-free validation provides a reproducible basis for precision radiotherapy research and external MRI replication.
            """
        )
        st.info(
            "**Takeaway:** Clinical/molecular markers lead overall survival prediction (`0.6237` vs. `0.6029` C-index), while `FLAIR` / `Label 2` capture peritumoral radioresistance signals for external validation."
        )