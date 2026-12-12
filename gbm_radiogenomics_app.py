from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="GBM Radiogenomics Explorer (UPENN-GBM, n=601)",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
CLOUD_DATA_DIR = BASE_DIR / "cloud_data"
MODELS_DIR = BASE_DIR / "models"
DEFAULT_BUNDLE_PATH = MODELS_DIR / "gbm_risk_bundle.joblib"

EXPECTED_CLOUD_FILES = [
    "06_true_full_oof_model_metrics.csv",
    "06_true_full_oof_survival_risk_scores.csv",
    "07_true_full_oof_top_features.csv",
    "07_true_full_stage5_risk_and_profiles.csv",
    "07_true_full_molecular_profiles.csv",
    "07_true_full_oof_group_profiles.csv",
    "08_true_full_combined_clinical_radiogenomic_oof.csv",
    "08_true_full_combined_top_model_features.csv",
    "08_true_full_full_5group_modality_comparison.csv",
]


@st.cache_data
def load_csv(filename: str) -> pd.DataFrame | None:
    path = CLOUD_DATA_DIR / filename
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_resource
def load_prediction_bundle(bundle_path: Path) -> dict | None:
    if bundle_path.exists():
        return joblib.load(bundle_path)
    return None


def score_uploaded_dataframe(df_input: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Align uploaded columns, apply frozen training transforms/selection, and score risk."""
    required_cols: list[str] = list(bundle["feature_columns"])
    selected_indices: list[int] = list(bundle["selected_indices"])
    imputer = bundle["imputer"]
    scaler = bundle["scaler"]
    model = bundle["model"]
    cutoffs = bundle.get("risk_tertile_cutoffs")

    aligned = df_input.copy()
    missing_cols = [c for c in required_cols if c not in aligned.columns]
    for col in missing_cols:
        aligned[col] = np.nan

    X_raw = aligned[required_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    X_imp = imputer.transform(X_raw)
    X_sc = np.nan_to_num(scaler.transform(X_imp), nan=0.0, posinf=0.0, neginf=0.0)
    X_sel = X_sc[:, selected_indices]

    if hasattr(model, "predict_risk_scores"):
        risk_scores = model.predict_risk_scores(X_sel)
    elif hasattr(model, "predict_log_hazard_ratio"):
        risk_scores = model.predict_log_hazard_ratio(X_sel)
    else:
        risk_scores = model.predict(X_sel)

    results = df_input.copy()
    results["Predicted_Risk_Score"] = risk_scores
    results["Missing_Input_Columns_Count"] = int(len(missing_cols))

    if cutoffs and len(cutoffs) == 2:
        q33, q66 = float(cutoffs[0]), float(cutoffs[1])

        def assign_tertile(val: float) -> str:
            if val <= q33:
                return "Low"
            if val <= q66:
                return "Intermediate"
            return "High"

        results["Risk_Tertile_Estimate"] = results["Predicted_Risk_Score"].apply(assign_tertile)

    return results


def build_manual_patient_dataframe(
    subject_id: str,
    age_years: float | None,
    kps: float | None,
    gender_val: str,
    gtr_val: str,
    idh1_val: str,
    mgmt_val: str,
    required_cols: list[str],
) -> pd.DataFrame:
    """Build a single-row DataFrame aligned to the training dummy-encoded & numeric schema."""
    row: dict[str, float | str] = {}
    if subject_id.strip():
        row["Subject_ID"] = subject_id.strip()

    for col in required_cols:
        row[col] = np.nan

    if age_years is not None and "Age_at_scan_years" in row:
        row["Age_at_scan_years"] = float(age_years)
    if kps is not None and "KPS" in row:
        row["KPS"] = float(kps)

    categorical_selections = {
        "Gender": gender_val,
        "GTR_over90percent": gtr_val,
        "IDH1": idh1_val,
        "MGMT": mgmt_val,
    }
    for prefix, chosen in categorical_selections.items():
        matching_dummies = [c for c in required_cols if c.startswith(f"{prefix}_")]
        if matching_dummies:
            for d_col in matching_dummies:
                row[d_col] = 0.0
            exact_target = f"{prefix}_{chosen}"
            if exact_target in matching_dummies:
                row[exact_target] = 1.0
            elif f"{prefix}_Missing" in matching_dummies:
                row[f"{prefix}_Missing"] = 1.0

    return pd.DataFrame([row])


def explain_risk_score(score: float, tertile: str | None, cutoffs: tuple[float, float] | None) -> str:
    """Return a plain-language explanation of a single predicted risk score."""
    cutoff_note = ""
    if cutoffs and len(cutoffs) == 2:
        q33, q66 = float(cutoffs[0]), float(cutoffs[1])
        cutoff_note = (
            f" (UPENN-GBM training tertile cutoffs: Low <= {q33:.3f}, "
            f"Intermediate <= {q66:.3f}, High > {q66:.3f})"
        )

    if tertile == "Low":
        tier_msg = (
            f"**Lower relative risk tier** (`{score:.4f}`){cutoff_note}: profile aligns closer to longer "
            "survival patterns in the training cohort."
        )
    elif tertile == "Intermediate":
        tier_msg = (
            f"**Intermediate relative risk tier** (`{score:.4f}`){cutoff_note}: profile sits in the middle "
            "range of model-estimated risk."
        )
    elif tertile == "High":
        tier_msg = (
            f"**Higher relative risk tier** (`{score:.4f}`){cutoff_note}: profile aligns closer to shorter "
            "post-treatment survival patterns—a clinical surrogate of potential treatment resistance, not a direct lab test."
        )
    else:
        tier_msg = (
            f"**Continuous risk score** (`{score:.4f}`): higher values indicate greater relative model risk "
            "in the training survival proxy."
        )
    return tier_msg


def render_immediate_interpretation(
    scored_df: pd.DataFrame,
    bundle: dict,
    key_prefix: str = "tab4_csv",
) -> None:
    """Display immediate plain-language summary cards and row-level explanation."""
    st.markdown("#### Immediate Plain-Language Interpretation")
    scores = pd.to_numeric(scored_df["Predicted_Risk_Score"], errors="coerce")
    cutoffs = bundle.get("risk_tertile_cutoffs")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Mean Risk Score", f"{scores.mean():.4f}")
    with c2:
        st.metric("Score Range (Min to Max)", f"{scores.min():.4f} to {scores.max():.4f}")
    with c3:
        if "Risk_Tertile_Estimate" in scored_df.columns:
            counts = scored_df["Risk_Tertile_Estimate"].value_counts().to_dict()
            summary_str = ", ".join(f"{k}: {v}" for k, v in counts.items())
            st.metric("Tertile Breakdown", summary_str)
        else:
            st.metric("Tertile Breakdown", "N/A")

    if "Risk_Tertile_Estimate" in scored_df.columns:
        st.markdown(
            """
            - **How to read the score:** The model outputs a continuous relative risk score (`Predicted_Risk_Score`)
              and groups it into **Low**, **Intermediate**, or **High** using cutoffs from the UPENN-GBM training
              cohort. Higher scores reflect patterns linked to shorter survival in training—used here as a
              **retrospective surrogate** for treatment/radiation resistance, not a direct biological assay of
              radiosensitivity.
            """
        )

    row_labels = [
        f"Row {i + 1}"
        + (f" — {scored_df.iloc[i]['Subject_ID']}" if "Subject_ID" in scored_df.columns else "")
        + (f" ({scored_df.iloc[i]['Risk_Tertile_Estimate']})" if "Risk_Tertile_Estimate" in scored_df.columns else "")
        for i in range(len(scored_df))
    ]
    selected_idx = st.selectbox(
        "Inspect plain-language readout for a specific row:",
        options=list(range(len(scored_df))),
        format_func=lambda idx: row_labels[idx],
        key=f"{key_prefix}_interpret_row_select",
    )

    row = scored_df.iloc[selected_idx]
    score_val = float(row["Predicted_Risk_Score"])
    tertile_val = str(row["Risk_Tertile_Estimate"]) if "Risk_Tertile_Estimate" in scored_df.columns else None
    missing_cnt = int(row["Missing_Input_Columns_Count"]) if "Missing_Input_Columns_Count" in scored_df.columns else 0

    st.info(explain_risk_score(score_val, tertile_val, cutoffs))
    if missing_cnt > 0:
        st.caption(
            f"Note: {missing_cnt} expected model column(s) were not supplied directly and were filled with "
            "training median values (`NaN` -> median imputer) before scoring."
        )


def render_manual_single_patient_form(bundle: dict) -> None:
    """Render a quick single-patient clinical/molecular form for one-case spot-checks."""
    st.markdown("#### Quick Single-Patient Manual Input (Clinical & Molecular Spot-Check)")
    st.caption(
        "Enter clinical and molecular fields for one case to run a quick check without preparing a CSV. "
        "Any unentered radiomic or extra columns default to training median values after imputation."
    )

    with st.form(key="tab4_manual_patient_form"):
        r1c1, r1c2, r1c3 = st.columns(3)
        with r1c1:
            subj_id = st.text_input("Case / Subject ID (optional):", value="Manual_Case_01")
        with r1c2:
            age_val = st.number_input(
                "Age at scan (years):",
                min_value=0.0,
                max_value=120.0,
                value=60.0,
                step=1.0,
            )
        with r1c3:
            kps_val = st.number_input(
                "KPS (0–100):",
                min_value=0.0,
                max_value=100.0,
                value=80.0,
                step=10.0,
            )

        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        with r2c1:
            gender_sel = st.selectbox("Gender:", ["Missing", "M", "F"])
        with r2c2:
            gtr_sel = st.selectbox("GTR > 90%:", ["Missing", "1", "0", "True", "False", "Yes", "No"])
        with r2c3:
            idh1_sel = st.selectbox("IDH1 status:", ["Missing", "Mutant", "Wildtype"])
        with r2c4:
            mgmt_sel = st.selectbox("MGMT status:", ["Missing", "Methylated", "Unmethylated"])

        submitted = st.form_submit_button("Score Single Case")

    if submitted:
        try:
            manual_df = build_manual_patient_dataframe(
                subject_id=subj_id,
                age_years=age_val,
                kps=kps_val,
                gender_val=gender_sel,
                gtr_val=gtr_sel,
                idh1_val=idh1_sel,
                mgmt_val=mgmt_sel,
                required_cols=list(bundle["feature_columns"]),
            )
            scored_manual = score_uploaded_dataframe(manual_df, bundle)
            st.success("Scored single manual case.")
            render_immediate_interpretation(scored_manual, bundle, key_prefix="tab4_manual")
            st.dataframe(scored_manual, use_container_width=True)
        except Exception as exc:
            st.error(f"Could not score manual case: {exc}")


def render_upload_and_predict_panel() -> None:
    st.subheader("Interactive Upload & Risk Scoring (Research Prototype)")
    st.warning(
        "Research & educational prototype only—not for clinical diagnosis or treatment decisions. "
        "Predictions reflect statistical survival/risk patterns from the UPENN-GBM training cohort, "
        "not a direct laboratory assay of radiation sensitivity."
    )

    bundle = load_prediction_bundle(DEFAULT_BUNDLE_PATH)
    if bundle is None:
        st.info(
            "No saved model bundle found at `models/gbm_risk_bundle.joblib`. "
            "Run `python export_inference_bundle.py` to generate it."
        )
        return

    st.caption(
        f"Loaded bundle: `{DEFAULT_BUNDLE_PATH.name}` | Model: `{bundle.get('model_type', 'Saved Model')}` | "
        f"Expected features: `{len(bundle.get('feature_columns', []))}` | "
        f"Selected features per score: `{len(bundle.get('selected_indices', []))}`"
    )

    render_manual_single_patient_form(bundle)
    st.divider()

    st.markdown("#### Batch CSV Upload")
    uploaded_file = st.file_uploader(
        "Upload a CSV with clinical, molecular, and/or extracted radiomic features:",
        type=["csv"],
        key="tab4_predict_csv_uploader",
    )

    if uploaded_file is not None:
        try:
            df_up = pd.read_csv(uploaded_file)
            scored_df = score_uploaded_dataframe(df_up, bundle)
            st.success(f"Scored {len(scored_df)} row(s).")
            render_immediate_interpretation(scored_df, bundle, key_prefix="tab4_csv")
            st.markdown("#### Scored Table")
            st.dataframe(scored_df, use_container_width=True)
            st.download_button(
                label="Download Predicted Risk Scores (CSV)",
                data=scored_df.to_csv(index=False).encode("utf-8"),
                file_name="predicted_gbm_risk_scores.csv",
                mime="text/csv",
                key="tab4_download_predictions",
            )
        except Exception as exc:
            st.error(f"Could not score uploaded file: {exc}")


def find_id_column(df: pd.DataFrame | None) -> str | None:
    if df is None or df.empty:
        return None
    priority_exact = [
        "subject_id",
        "patient_id",
        "case_id",
        "id",
        "upenn_id",
        "subject",
        "patient",
    ]
    lower_map = {col.lower(): col for col in df.columns}
    for key in priority_exact:
        if key in lower_map:
            return lower_map[key]
    for col in df.columns:
        low = col.lower()
        if any(token in low for token in ["id", "subject", "patient", "case", "upenn"]):
            return col
    return None


def build_combined_subject_record(
    subject_id: str,
    tables: dict[str, pd.DataFrame | None],
) -> tuple[pd.DataFrame, list[str]]:
    """Merge matching rows for subject_id across all available CSV tables."""
    merged_row: dict[str, object] = {"Subject_ID": subject_id}
    matched_files: list[str] = []

    for label, df in tables.items():
        if df is None or df.empty:
            continue
        id_col = find_id_column(df)
        if id_col is None:
            continue
        sub = df[df[id_col].astype(str) == str(subject_id)]
        if sub.empty:
            continue
        matched_files.append(label)
        row_dict = sub.iloc[0].to_dict()
        for col, val in row_dict.items():
            if col == id_col:
                continue
            target_col = col if col not in merged_row else f"{col} ({label})"
            merged_row[target_col] = val

    return pd.DataFrame([merged_row]), matched_files


def collect_option_candidates(
    tables: list[pd.DataFrame | None],
    column_hints: list[str],
    fallback_options: list[str],
) -> list[str]:
    """Gather unique values from matching columns or text cells, keeping clean defaults."""
    found: list[str] = []
    seen: set[str] = set()

    for opt in fallback_options:
        if opt not in seen:
            seen.add(opt)
            found.append(opt)

    for df in tables:
        if df is None or df.empty:
            continue
        matching_cols = [
            c for c in df.columns if any(h in c.lower() for h in column_hints)
        ]
        for col in matching_cols:
            for val in df[col].dropna().astype(str).tolist():
                clean = val.strip()
                if clean and clean not in seen:
                    seen.add(clean)
                    found.append(clean)

        text_cols = [
            c
            for c in df.columns
            if any(k in c.lower() for k in ["feature", "name", "term", "desc", "label", "seq", "class", "type"])
        ]
        for col in text_cols:
            for cell in df[col].dropna().astype(str).tolist():
                for token in fallback_options:
                    if token.lower() in cell.lower() and token not in seen:
                        seen.add(token)
                        found.append(token)

    return found


def filter_table_by_token(
    df: pd.DataFrame | None,
    token: str,
    column_hints: list[str],
) -> pd.DataFrame:
    """Return rows in df matching token across hinted columns or full row text."""
    if df is None or df.empty or not token:
        return pd.DataFrame() if df is None else df.iloc[0:0]

    tok_low = token.strip().lower()
    hint_cols = [c for c in df.columns if any(h in c.lower() for h in column_hints)]

    if hint_cols:
        mask = pd.Series(False, index=df.index)
        for c in hint_cols:
            mask = (
                mask
                | df[c].astype(str).str.strip().str.lower().eq(tok_low)
                | df[c].astype(str).str.lower().str.contains(tok_low, na=False, regex=False)
            )
        return df[mask]

    return df[
        df.apply(
            lambda r: r.astype(str).str.lower().str.contains(tok_low, na=False, regex=False).any(),
            axis=1,
        )
    ]


def render_independent_option_explorer(
    dimension_title: str,
    widget_key_prefix: str,
    options: list[str],
    tables: list[tuple[str, pd.DataFrame | None]],
    exact_column_hints: list[str],
) -> None:
    """Render a standalone selector and full details for one chosen option without affecting others."""
    st.markdown(f"#### {dimension_title}")
    choice_options = ["— Select an option —"] + options
    selected = st.selectbox(
        f"Choose {dimension_title}:",
        choice_options,
        key=f"{widget_key_prefix}_select",
    )

    if selected == "— Select an option —":
        st.caption(f"Select a {dimension_title.lower()} option above to inspect all matching details.")
        return

    matched_frames: list[pd.DataFrame] = []
    matched_sources: list[str] = []

    for table_label, df in tables:
        sub = filter_table_by_token(df, selected, exact_column_hints)
        if not sub.empty:
            matched_sources.append(table_label)
            copy_sub = sub.copy()
            copy_sub.insert(0, "Source_Table", table_label)
            matched_frames.append(copy_sub)

    if not matched_frames:
        st.info(
            f"No rows in the loaded feature tables explicitly matched **{selected}**. "
            "You can still inspect the full reference tables below."
        )
        return

    combined_matches = pd.concat(matched_frames, ignore_index=True)
    st.success(
        f"**{selected}** matched **{len(combined_matches)}** row(s) across: "
        + ", ".join(matched_sources)
    )
    st.dataframe(combined_matches, use_container_width=True)

    with st.expander(f"Detailed Field-by-Field Breakdown for '{selected}'"):
        for idx, row in combined_matches.iterrows():
            st.markdown(f"**Match #{idx + 1} ({row.get('Source_Table', '')})**")
            detail_df = pd.DataFrame(
                {"Field": row.index.tolist(), "Value": [str(v) for v in row.values.tolist()]}
            )
            st.dataframe(detail_df, use_container_width=True)

    st.download_button(
        label=f"Download '{selected}' Details (CSV)",
        data=combined_matches.to_csv(index=False).encode("utf-8"),
        file_name=f"detail_{widget_key_prefix}_{selected.replace(' ', '_')}.csv",
        mime="text/csv",
        key=f"{widget_key_prefix}_dl",
    )


def render_numeric_bar_chart(df: pd.DataFrame | None, title: str, key_prefix: str) -> None:
    """Render an interactive bar chart for numeric columns of a summary DataFrame."""
    if df is None or df.empty:
        return
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if not num_cols:
        return

    non_num_cols = [c for c in df.columns if c not in num_cols]
    label_col = non_num_cols[0] if non_num_cols else None

    preferred_cols = [
        c for c in num_cols if any(tok in c.lower() for tok in ["c_index", "c-index", "cind", "score", "mean", "median", "n_"])
    ]
    chart_cols = preferred_cols if preferred_cols else num_cols[:4]

    chosen_metric = st.selectbox(
        f"Metric to plot ({title}):",
        chart_cols,
        key=f"{key_prefix}_metric_select",
    )

    plot_df = df[[chosen_metric]].copy()
    if label_col is not None:
        labels = df[label_col].astype(str)
        if labels.duplicated().any():
            labels = [f"{val} (#{i + 1})" for i, val in enumerate(labels)]
        plot_df.index = labels
    plot_df.index.name = label_col if label_col else "Row"

    st.bar_chart(plot_df, use_container_width=True)


def render_provenance_and_file_status() -> None:
    """Display 6-stage leakage-free pipeline summary, YAML lock notes, and cloud_data/ status."""
    st.subheader("Pipeline & Cohort Provenance Summary")
    st.markdown(
        """
        - **Cohort & Imaging Scope:** UPENN-GBM (`n = 601`) evaluated across four MRI sequences (`T1`, `T2`, `T1GD`,
          and `FLAIR`) and tumor sub-compartment masks (including peritumoral/edema `Label 2`), paired with clinical,
          molecular, and overall survival fields (`Age_at_scan_years`, `KPS`, `GTR_over90percent`, `IDH1`, `MGMT`,
          `os_time_days`, `os_event`).
        - **6-Stage Leakage-Free Architecture:** Progression from batch feature extraction, quality control/feature
          auditing, harmonization/clinical preparation, and leakage-free out-of-fold (OOF) survival modeling to
          cohort/molecular profiling and combined clinical-radiogenomic evaluation—keeping preprocessing and model
          fitting strictly within training folds.
        - **Locked PyRadiomics YAML:** Feature extraction relies on a fixed reference PyRadiomics YAML parameter
          file so discretization settings, image types/filters, and feature definitions remain consistent across runs.
        """
    )

    status_rows = []
    for fname in EXPECTED_CLOUD_FILES:
        fpath = CLOUD_DATA_DIR / fname
        if fpath.exists():
            try:
                tmp_df = pd.read_csv(fpath)
                status_rows.append({
                    "File": fname,
                    "Status": "Loaded",
                    "Rows": int(len(tmp_df)),
                    "Columns": int(len(tmp_df.columns)),
                })
            except Exception as exc:
                status_rows.append({
                    "File": fname,
                    "Status": f"Read Error ({exc})",
                    "Rows": None,
                    "Columns": None,
                })
        else:
            status_rows.append({
                "File": fname,
                "Status": "Missing in cloud_data/",
                "Rows": None,
                "Columns": None,
            })

    st.markdown("**`cloud_data/` Artifact Status**")
    st.dataframe(pd.DataFrame(status_rows), use_container_width=True)


def main():
    st.title("AI-Driven MRI Radiomics & Radiogenomics in Glioblastoma (n = 601)")
    st.caption(
        "By Ifeanyi James Emmanuel | MSc Radiography & Radiological Sciences (Radiotherapy & Oncology) — "
        "UPENN-GBM Leakage-Free Out-of-Fold (OOF) Pipeline"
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

    optional_subject_tables: dict[str, pd.DataFrame | None] = {
        "Combined Clinical + Radiogenomic OOF": df_comb_oof,
        "OOF Survival Risk Scores": df_oof_risk,
        "Molecular Profiles": df_mol_prof,
        "Stage 5 Risk & Profiles": df_stage5,
        "OOF Group Profiles": df_grp_prof,
    }
    if CLOUD_DATA_DIR.exists():
        for csv_path in sorted(CLOUD_DATA_DIR.glob("*.csv")):
            if csv_path.name not in set(EXPECTED_CLOUD_FILES):
                optional_subject_tables[csv_path.name] = load_csv(csv_path.name)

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
            c_tbl, c_cht = st.columns([1.25, 1])
            with c_tbl:
                st.dataframe(df_5group, use_container_width=True)
            with c_cht:
                render_numeric_bar_chart(df_5group, "5-Group Modality Benchmark", "t1_5group")

        if df_oof_metrics is not None:
            st.subheader("Out-of-Fold (OOF) Model Metrics")
            c_tbl, c_cht = st.columns([1.25, 1])
            with c_tbl:
                st.dataframe(df_oof_metrics, use_container_width=True)
            with c_cht:
                render_numeric_bar_chart(df_oof_metrics, "OOF Model Metrics", "t1_oof_metrics")

        if df_stage5 is not None:
            st.subheader("Stage 5 Risk Tertiles & Cohort Profiles")
            c_tbl, c_cht = st.columns([1.25, 1])
            with c_tbl:
                st.dataframe(df_stage5, use_container_width=True)
            with c_cht:
                render_numeric_bar_chart(df_stage5, "Stage 5 Risk Tertiles", "t1_stage5")

        if df_grp_prof is not None:
            st.subheader("OOF Group Profiles")
            c_tbl, c_cht = st.columns([1.25, 1])
            with c_tbl:
                st.dataframe(df_grp_prof, use_container_width=True)
            with c_cht:
                render_numeric_bar_chart(df_grp_prof, "OOF Group Profiles", "t1_grp_prof")

        if (
            df_5group is None
            and df_oof_metrics is None
            and df_stage5 is None
            and df_grp_prof is None
        ):
            st.info("Benchmark and tertile CSVs not found in `cloud_data/`.")

        st.divider()
        render_provenance_and_file_status()

    with tab2:
        st.header("2. Subject Lookup")
        st.caption(
            "Inspect complete subject-level outcomes, risk scores, clinical/molecular markers, "
            "and all available features across loaded tables."
        )

        all_ids: list[str] = []
        seen_ids: set[str] = set()
        for df in optional_subject_tables.values():
            id_col = find_id_column(df)
            if df is not None and id_col is not None:
                for val in df[id_col].dropna().astype(str).tolist():
                    if val not in seen_ids:
                        seen_ids.add(val)
                        all_ids.append(val)

        if all_ids:
            query = st.text_input("Search / filter Subject ID:")
            filtered_ids = (
                [s for s in all_ids if query.strip().lower() in s.lower()]
                if query.strip()
                else all_ids
            )

            if filtered_ids:
                chosen_id = st.selectbox("Select Subject ID:", filtered_ids)
                subject_df, matched_sources = build_combined_subject_record(
                    chosen_id, optional_subject_tables
                )

                st.write(
                    f"**Matched Tables ({len(matched_sources)}):** "
                    + (", ".join(matched_sources) if matched_sources else "None")
                )

                highlight_keywords = [
                    "risk",
                    "score",
                    "tertile",
                    "group",
                    "os_time",
                    "os_event",
                    "survival",
                    "time",
                    "event",
                    "idh1",
                    "mgmt",
                    "age",
                    "kps",
                    "gtr",
                ]
                highlight_cols = [
                    col
                    for col in subject_df.columns
                    if col != "Subject_ID"
                    and any(k in col.lower() for k in highlight_keywords)
                ]

                if highlight_cols and not subject_df.empty:
                    st.subheader("Outcomes, Risk Scores & Key Clinical/Molecular Profile")
                    summary_cols = highlight_cols[:8]
                    cols_ui = st.columns(min(4, len(summary_cols)))
                    row_vals = subject_df.iloc[0]
                    for idx, col_name in enumerate(summary_cols):
                        val = row_vals[col_name]
                        display_val = "NA" if pd.isna(val) else str(val)
                        with cols_ui[idx % len(cols_ui)]:
                            st.metric(label=col_name, value=display_val)

                field_filter = st.text_input(
                    "Filter subject features/columns by keyword (e.g., risk, os_, FLAIR, T1GD, age, IDH1):"
                )
                view_df = subject_df.copy()
                if field_filter.strip():
                    kw = field_filter.strip().lower()
                    keep_cols = ["Subject_ID"] + [
                        c for c in view_df.columns if c != "Subject_ID" and kw in c.lower()
                    ]
                    view_df = view_df[keep_cols]

                st.subheader(
                    f"Complete Subject Record: {chosen_id} "
                    f"({max(0, len(view_df.columns) - 1)} fields shown)"
                )
                st.dataframe(view_df, use_container_width=True)

                st.subheader("All Features & Values (Vertical Inspector)")
                inspector_df = (
                    view_df.T.reset_index()
                    .rename(columns={"index": "Feature / Variable", 0: "Value"})
                )
                st.dataframe(inspector_df, use_container_width=True, height=420)

                csv_bytes = subject_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label=f"Download Full Record for {chosen_id} (CSV)",
                    data=csv_bytes,
                    file_name=f"subject_{chosen_id}_full_record.csv",
                    mime="text/csv",
                )
            else:
                st.warning("No matching Subject ID found for that filter.")
        else:
            st.info(
                "No subject-level CSVs with a Subject/Patient ID column were found in `cloud_data/`."
            )

    with tab3:
        st.header("3. Sequence & Features")
        st.markdown(
            """
            - **MRI Sequences:** `T1`, `T2`, `T1GD`, and `FLAIR` paired with tumor sub-compartment masks (including peritumoral/edema `Label 2`) across the `n = 601` UPENN-GBM cohort.
            - **Clinical, Molecular & Survival Variables:** `Age_at_scan_years`, `KPS`, `GTR_over90percent`, `IDH1`, `MGMT`, `os_time_days`, and `os_event`.
            """
        )

        feature_tables_list = [df_top_feat, df_comb_top]
        feature_tables_named = [
            ("Top Radiogenomic Features", df_top_feat),
            ("Top Combined Clinical + Radiogenomic Features", df_comb_top),
        ]

        label_options = collect_option_candidates(
            feature_tables_list,
            column_hints=["label", "roi", "mask", "region", "compartment"],
            fallback_options=["Label 2", "Label 1", "Label 4"],
        )
        sequence_options = collect_option_candidates(
            feature_tables_list,
            column_hints=["seq", "sequence", "modality", "mri"],
            fallback_options=["T1", "T2", "T1GD", "FLAIR"],
        )
        image_type_options = collect_option_candidates(
            feature_tables_list,
            column_hints=["image_type", "imagetype", "filter", "img_type"],
            fallback_options=["original", "wavelet", "log"],
        )
        feature_class_options = collect_option_candidates(
            feature_tables_list,
            column_hints=["feature_class", "featureclass", "class", "family", "group"],
            fallback_options=["firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm", "shape"],
        )

        st.subheader("Independent Option Inspectors (Each Selection Shows Full Details Alone)")
        col_left, col_right = st.columns(2)

        with col_left:
            render_independent_option_explorer(
                dimension_title="Label",
                widget_key_prefix="opt_label",
                options=label_options,
                tables=feature_tables_named,
                exact_column_hints=["label", "roi", "mask", "region", "compartment"],
            )
            st.divider()
            render_independent_option_explorer(
                dimension_title="Image Type",
                widget_key_prefix="opt_imgtype",
                options=image_type_options,
                tables=feature_tables_named,
                exact_column_hints=["image_type", "imagetype", "filter", "img_type"],
            )

        with col_right:
            render_independent_option_explorer(
                dimension_title="Sequence",
                widget_key_prefix="opt_seq",
                options=sequence_options,
                tables=feature_tables_named,
                exact_column_hints=["seq", "sequence", "modality", "mri"],
            )
            st.divider()
            render_independent_option_explorer(
                dimension_title="Feature Class",
                widget_key_prefix="opt_fclass",
                options=feature_class_options,
                tables=feature_tables_named,
                exact_column_hints=["feature_class", "featureclass", "class", "family", "group"],
            )

        st.divider()
        st.subheader("Optional Combined Multi-Filter (Does Not Alter Independent Inspectors Above)")
        st.caption(
            "Combine multiple criteria below only when you want an intersection slice; "
            "each independent selector above remains unaffected."
        )

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            comb_label = st.selectbox("Combined Label:", ["Any"] + label_options, key="comb_label")
        with c2:
            comb_seq = st.selectbox("Combined Sequence:", ["Any"] + sequence_options, key="comb_seq")
        with c3:
            comb_img = st.selectbox("Combined Image Type:", ["Any"] + image_type_options, key="comb_img")
        with c4:
            comb_cls = st.selectbox("Combined Feature Class:", ["Any"] + feature_class_options, key="comb_cls")

        comb_kw = st.text_input("Optional keyword inside combined slice:", key="comb_kw")

        any_combined_active = any(
            v != "Any" for v in (comb_label, comb_seq, comb_img, comb_cls)
        ) or bool(comb_kw.strip())

        if any_combined_active:
            comb_frames: list[pd.DataFrame] = []
            for table_label, df in feature_tables_named:
                if df is None or df.empty:
                    continue
                mask = pd.Series(True, index=df.index)
                if comb_label != "Any":
                    m = filter_table_by_token(
                        df, comb_label, ["label", "roi", "mask", "region", "compartment"]
                    ).index
                    mask = mask & df.index.isin(m)
                if comb_seq != "Any":
                    m = filter_table_by_token(
                        df, comb_seq, ["seq", "sequence", "modality", "mri"]
                    ).index
                    mask = mask & df.index.isin(m)
                if comb_img != "Any":
                    m = filter_table_by_token(
                        df, comb_img, ["image_type", "imagetype", "filter", "img_type"]
                    ).index
                    mask = mask & df.index.isin(m)
                if comb_cls != "Any":
                    m = filter_table_by_token(
                        df, comb_cls, ["feature_class", "featureclass", "class", "family", "group"]
                    ).index
                    mask = mask & df.index.isin(m)
                if comb_kw.strip():
                    kw_low = comb_kw.strip().lower()
                    kw_mask = df.apply(
                        lambda r: r.astype(str).str.lower().str.contains(kw_low, na=False, regex=False).any(),
                        axis=1,
                    )
                    mask = mask & kw_mask

                sub = df[mask]
                if not sub.empty:
                    copy_sub = sub.copy()
                    copy_sub.insert(0, "Source_Table", table_label)
                    comb_frames.append(copy_sub)

            if comb_frames:
                comb_result = pd.concat(comb_frames, ignore_index=True)
                st.write(f"**Combined Slice Matches:** {len(comb_result)} row(s)")
                st.dataframe(comb_result, use_container_width=True)
                st.download_button(
                    label="Download Combined Slice (CSV)",
                    data=comb_result.to_csv(index=False).encode("utf-8"),
                    file_name="combined_feature_slice.csv",
                    mime="text/csv",
                    key="comb_slice_dl",
                )
            else:
                st.info("No rows matched all active combined filter criteria.")

        st.divider()
        st.subheader("Full Reference Feature Tables")

        if df_top_feat is not None:
            st.markdown("##### Top Radiogenomic Features")
            st.dataframe(df_top_feat, use_container_width=True)
        else:
            st.info("`07_true_full_oof_top_features.csv` not found in `cloud_data/`.")

        if df_comb_top is not None:
            st.markdown("##### Top Combined Clinical + Radiogenomic Features")
            st.dataframe(df_comb_top, use_container_width=True)

    with tab4:
        st.header("4. Run on Other MRI Images")
        st.markdown(
            """
            Use the steps below to run this multi-sequence radiomics and survival pipeline on independent MRI cohorts:

            1. **Prepare Co-Registered MRI Scans & Masks:** Assemble co-registered `T1`, `T2`, `T1GD`, and `FLAIR` MRI sequences with consistent tumor segmentation masks (`Label 2` and companion labels), spatial resampling, and intensity normalization.
            2. **Apply Locked PyRadiomics YAML:** Extract radiomic features using the exact reference PyRadiomics YAML parameter file so discretization bin width, filters, and feature definitions stay identical to UPENN-GBM.
            3. **Align Clinical, Molecular & Survival Fields:** Standardize external cohort columns to match `Age_at_scan_years`, `KPS`, `GTR_over90percent`, `IDH1`, `MGMT`, `os_time_days`, and `os_event`, while following dataset governance and licensing terms (such as TCIA CC BY 4.0).
            4. **Run Leakage-Free External Scoring:** Keep preprocessing, feature selection, and harmonization strictly inside training folds—never refitting scalers or selectors on external evaluation targets—and export summary tables to `cloud_data/`.
            """
        )

        st.divider()
        render_upload_and_predict_panel()

        st.divider()
        render_provenance_and_file_status()

    with tab5:
        st.header("5. Thesis Discussion & Replication")
        st.markdown(
            """
            This section provides a detailed interpretation of the out-of-fold (OOF) survival results from the
            UPENN-GBM cohort (`n = 601`) across four MRI sequences (`T1`, `T2`, `T1GD`, and `FLAIR`), explains
            how these findings relate to glioblastoma radioresistance and precision radiotherapy risk stratification,
            details how to replicate the workflow on external MRI cohorts, and presents the thesis conclusion.
            """
        )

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
            Under strict leakage-free out-of-fold validation, the **clinical and molecular baseline achieves a higher
            overall survival OOF C-index (`0.6237`) than standalone multi-sequence radiogenomics (`0.6029`)**.
            In clinical modeling, this pattern is informative rather than surprising:

            - **Why Clinical & Molecular Predictors Lead (`0.6237`):** Core variables such as `Age_at_scan_years`,
              `KPS` (Karnofsky Performance Status), extent of resection (`GTR_over90percent`), `IDH1` mutation status,
              and `MGMT` promoter methylation directly capture baseline patient physiological reserve, tumor biology,
              and expected response to standard post-surgical therapy. Because they are concise, clinically validated,
              and lower-dimensional, they generalize consistently across out-of-fold splits.
            - **Why Standalone Radiomics Has Lower C-index (`0.6029`):** Extracting quantitative radiomic features
              across four MRI sequences (`T1`, `T2`, `T1GD`, `FLAIR`) and tumor sub-compartments creates a much
              higher-dimensional feature space relative to `n = 601`. Differences across scanners and protocols,
              intensity scaling variation, and feature correlation add estimation variance that becomes apparent once
              data leakage is strictly prevented.
            - **Complementary Value in Precision Oncology:** A slightly lower standalone C-index does not mean
              radiomics is redundant. Clinical and molecular factors summarize systemic status and molecular subtype,
              whereas radiomics captures **spatially resolved tumor heterogeneity and regional tissue architecture**
              that single clinical scores or bulk molecular labels cannot describe on their own.
            """
        )

        st.subheader("2. How These Results Predict Glioblastoma Radioresistance")
        st.markdown(
            """
            Because standard glioblastoma management combines maximal safe resection with postoperative radiotherapy and
            systemic therapy, out-of-fold survival outcomes and spatial MRI features connect to **radioresistance**
            through several biological and clinical mechanisms:

            - **Overall Survival as a Clinical Surrogate of Treatment Resistance:** In a cohort treated with
              post-resection chemoradiotherapy, shorter survival (`os_time_days`) in higher-risk strata serves as a
              practical clinical surrogate for **early tumor progression, treatment refractoriness, or limited local
              control** following therapy.
            - **Peritumoral Edema & Microscopic Infiltration (`FLAIR` / `Label 2`):** Glioblastoma infiltrates
              beyond the contrast-enhancing tumor core (`T1GD`) into surrounding brain parenchyma. `FLAIR` signal
              characteristics and features within tumor sub-compartment **`Label 2`** reflect peritumoral edema and
              infiltrative margins—regions where invasive tumor cells can persist outside high-dose focal boundaries
              and seed recurrence.
            - **Regional Microenvironmental & Hypoxic Heterogeneity:** Multi-sequence texture and intensity patterns
              capture variations in cellular density, tissue organization, and microenvironmental stress. Hypoxic or
              poorly perfused tumor regions are less sensitive to radiation-induced DNA damage, making spatial imaging
              markers biologically relevant to reduced radiosensitivity.
            - **Combining Spatial Imaging with Molecular & Clinical Risk:** Linking `FLAIR` and `Label 2` features
              with `IDH1`, `MGMT`, `GTR_over90percent`, `KPS`, and age connects macro-scale imaging phenotypes with
              underlying tumor biology—helping identify high-risk patients who warrant closer post-treatment
              monitoring or clinical trial consideration.
            - **Scope & Limitations as a Surrogate Pathway:** Overall survival is shaped by multiple clinical,
              surgical, and molecular factors beyond radiation sensitivity alone, and the dataset does not provide
              direct clonogenic radiosensitivity measurements or voxel-wise delivered radiotherapy dose distributions.
              Accordingly, these results represent a **non-invasive surrogate stratification pathway** rather than a
              direct assay of cellular radiosensitivity.
            """
        )

        st.subheader("3. Applying This Pipeline to Other MRI Cohorts")
        st.markdown(
            """
            Applying this workflow to an independent glioblastoma MRI cohort requires maintaining consistent imaging
            definitions alongside strict leakage-free validation:

            1. **Co-Registered MRI Sequences & Consistent Masks:** Assemble co-registered `T1`, `T2`, `T1GD`, and
               `FLAIR` volumes paired with consistent tumor segmentation masks (including `Label 2`), applying
               standardized spatial resampling and intensity normalization so features remain comparable across cohorts.
            2. **Locked PyRadiomics Parameter YAML:** Run feature extraction using the exact reference PyRadiomics YAML
               configuration (bin width, image types/filters, and feature settings) so external features match the
               training feature space.
            3. **Clinical, Molecular & Survival Schema Alignment:** Map external variables to `Age_at_scan_years`,
               `KPS`, `GTR_over90percent`, `IDH1`, `MGMT`, `os_time_days`, and `os_event`, while following all data
               governance, de-identification, and licensing requirements (such as TCIA CC BY 4.0).
            4. **Leakage-Free Preprocessing & External Evaluation:** Fit imputation, scaling, harmonization, and
               feature/model selection strictly within training folds—never refitting or tuning on external test
               outcomes—and evaluate frozen pipelines on independent cohorts before exporting summaries to `cloud_data/`.
            """
        )

        st.subheader("4. Conclusion")
        st.markdown(
            """
            This MSc thesis workflow establishes a transparent, leakage-free out-of-fold radiomics and radiogenomics
            pipeline for glioblastoma across `n = 601` UPENN-GBM subjects using four MRI sequences (`T1`, `T2`, `T1GD`,
            and `FLAIR`). Under rigorous out-of-fold evaluation, **clinical and molecular predictors achieve higher
            standalone survival discrimination (`0.6237` C-index) than multi-sequence radiogenomics alone (`0.6029`
            C-index)**, highlighting the foundational prognostic importance of established clinical and molecular
            factors (`Age_at_scan_years`, `KPS`, `GTR_over90percent`, `IDH1`, and `MGMT`) as well as the importance
            of leakage-free validation when modeling high-dimensional imaging features.

            At the same time, radiomic features—especially **`FLAIR` and peritumoral `Label 2` characteristics**—provide
            meaningful spatial context around peritumoral edema, microscopic tumor infiltration, and microenvironmental
            heterogeneity associated with treatment resistance and early relapse. While prospective multi-center
            validation, scanner harmonization, and explicit linkage to radiotherapy dose and local failure endpoints
            remain necessary prior to clinical adoption, this reproducible pipeline provides a strong foundation for
            precision radiotherapy risk stratification and external MRI replication.
            """
        )

        st.subheader("Copyable Citation & Reference Block")
        citation_text = (
            "APA Style:\n"
            "Emmanuel, I. J. (2026). AI-Driven MRI Radiomics and Radiogenomics in Predicting "
            "Glioblastoma Radioresistance: A Developmental Pathway to Precision Radiotherapy "
            "[MSc Thesis Workflow & Explorer, UPENN-GBM Cohort, n = 601; MRI sequences: T1, T2, T1GD, FLAIR].\n\n"
            "Full Name Reference:\n"
            "Ifeanyi James Emmanuel (2026). AI-Driven MRI Radiomics and Radiogenomics in Predicting "
            "Glioblastoma Radioresistance: A Developmental Pathway to Precision Radiotherapy "
            "(UPENN-GBM Cohort, n = 601; MRI sequences: T1, T2, T1GD, FLAIR)."
        )
        st.code(citation_text, language="text")

        st.caption("Research & App Implementation: Ifeanyi James Emmanuel | UPENN-GBM Cohort (n = 601)")


if __name__ == "__main__":
    main()