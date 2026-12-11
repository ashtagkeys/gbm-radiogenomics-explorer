import os
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="GBM Radiogenomics Risk Explorer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_FALLBACK_DIR = r"C:\Users\FOXTECH\Documents\GBM_Radiomics\MSc_Thesis_Radiogenomics\03_Full_Pipeline_True_Full_Radiomics"

CANDIDATE_DIRS = [
    os.path.join(APP_DIR, "cloud_data"),
    os.path.join(APP_DIR, "data"),
    APP_DIR,
    LOCAL_FALLBACK_DIR,
]

FILENAMES = {
    "stage5": "07_true_full_stage5_risk_and_profiles.csv",
    "stage3": "05_true_full_stage3_prepared.csv",
    "comb_oof": "08_true_full_combined_clinical_radiogenomic_oof.csv",
    "mod_comp": "08_true_full_full_5group_modality_comparison.csv",
    "top_feats": "07_true_full_oof_top_features.csv",
    "top_weights": "08_true_full_combined_top_model_features.csv",
}


def resolve_file(fname: str):
    for d in CANDIDATE_DIRS:
        p = os.path.join(d, fname)
        if os.path.exists(p):
            return p
    return None


@st.cache_data(show_spinner="Loading radiogenomics cohort and modeling outputs...")
def load_pipeline_data():
    loaded = {}
    resolved_paths = {}
    for key, fname in FILENAMES.items():
        p = resolve_file(fname)
        if p is not None:
            resolved_paths[key] = p
            if key in ("stage5", "stage3"):
                # Only load needed columns if full file has thousands of radiomic columns
                header = list(pd.read_csv(p, nrows=1).columns)
                keep_cols = [
                    c for c in [
                        "Subject_ID", "Age_at_scan_years", "Gender", "KPS",
                        "GTR_over90percent", "IDH1", "MGMT", "os_time_days",
                        "os_event", "oof_risk_score", "oof_risk_tertile",
                    ] if c in header
                ]
                loaded[key] = pd.read_csv(p, usecols=keep_cols, low_memory=False)
            else:
                loaded[key] = pd.read_csv(p, low_memory=False)
    return loaded, resolved_paths


data, resolved_paths = load_pipeline_data()

with st.sidebar:
    st.header("Display & Cohort Options")
    mobile_view = st.toggle(
        "Compact / Phone-friendly view",
        value=False,
        help="Simplifies multi-column tables and stacks cards cleanly for phones.",
    )
    with st.expander("Loaded Data Sources"):
        for k, p in resolved_paths.items():
            st.caption(f"**{k}:** `{p}`")

st.title("Glioblastoma Radiogenomics & Survival Explorer")
st.caption(
    "MSc Thesis Research Prototype — UPENN-GBM (n=601) | Sequences: T1, T2, T1GD, FLAIR | Labels: 1, 2, 4 | Genomics: IDH1 & MGMT"
)

base_df = data.get("stage5") if "stage5" in data else data.get("stage3")
if base_df is None:
    st.error(
        "Could not find `07_true_full_stage5_risk_and_profiles.csv` or `05_true_full_stage3_prepared.csv` "
        "in `cloud_data/`, `data/`, the app folder, or the local pipeline directory."
    )
    st.stop()

df = base_df.copy()
df["Subject_ID"] = df["Subject_ID"].astype(str).str.strip()

if "comb_oof" in data:
    coof = data["comb_oof"].copy()
    coof["Subject_ID"] = coof["Subject_ID"].astype(str).str.strip()
    merge_cols = [
        c for c in ["Subject_ID", "oof_risk_combined_clin_radiogenomic", "oof_risk_tertile_combined"]
        if c in coof.columns
    ]
    if len(merge_cols) > 1:
        df = pd.merge(df, coof[merge_cols].drop_duplicates("Subject_ID"), on="Subject_ID", how="left")

df["os_time_days"] = pd.to_numeric(df.get("os_time_days"), errors="coerce")
df["os_event"] = pd.to_numeric(df.get("os_event"), errors="coerce")

n_subjects = len(df)
n_events = int(df["os_event"].fillna(0).sum())
event_pct = (n_events / max(n_subjects, 1)) * 100.0
med_os = float(df["os_time_days"].median()) if df["os_time_days"].notna().any() else np.nan

if mobile_view:
    m1, m2 = st.columns(2)
    m1.metric("Subjects (n)", f"{n_subjects}")
    m2.metric("Events", f"{n_events} ({event_pct:.1f}%)")
    m3, m4 = st.columns(2)
    m3.metric("Median OS", f"{med_os:.1f} d" if np.isfinite(med_os) else "N/A")
    if "mod_comp" in data and not data["mod_comp"].empty and "pooled_oof_c_index" in data["mod_comp"].columns:
        top_m = data["mod_comp"].sort_values("pooled_oof_c_index", ascending=False).iloc[0]
        m4.metric("Top OOF C-idx", f"{top_m['pooled_oof_c_index']:.4f}")
    else:
        m4.metric("Cohort", "UPENN-GBM")
else:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cohort Size", f"{n_subjects}")
    c2.metric("Observed Events", f"{n_events} ({event_pct:.1f}%)")
    c3.metric("Median OS (days)", f"{med_os:.1f}" if np.isfinite(med_os) else "N/A")
    if "mod_comp" in data and not data["mod_comp"].empty and "pooled_oof_c_index" in data["mod_comp"].columns:
        top_m = data["mod_comp"].sort_values("pooled_oof_c_index", ascending=False).iloc[0]
        c4.metric("Top Pooled OOF C-index", f"{top_m['pooled_oof_c_index']:.4f}", str(top_m.get("modality_group", "")))
    else:
        c4.metric("Cohort", "UPENN-GBM")

tab1, tab2, tab3, tab4 = st.tabs([
    "Benchmark & Tertiles",
    "Subject Lookup",
    "Sequence & Features",
    "Run on Other MRI Images",
])

with tab1:
    st.subheader("Modality Comparison (5-Fold Out-of-Fold C-index)")
    if "mod_comp" in data and not data["mod_comp"].empty:
        mc = data["mod_comp"].copy()
        cols = ["modality_group", "mean_5fold_c_index", "pooled_oof_c_index"] if mobile_view else list(mc.columns)
        cols = [c for c in cols if c in mc.columns]
        st.dataframe(mc[cols], use_container_width=True, hide_index=True)

    if "oof_risk_tertile" in df.columns:
        st.subheader("Primary OOF Risk Tertile Survival Summary")
        t_rows = []
        for grp, gdf in df.groupby("oof_risk_tertile", observed=False):
            t_rows.append({
                "Tertile": str(grp),
                "N": len(gdf),
                "Events": int(gdf["os_event"].fillna(0).sum()),
                "Median OS (d)": round(float(gdf["os_time_days"].median()), 1) if gdf["os_time_days"].notna().any() else np.nan,
                "Mean Risk": round(float(pd.to_numeric(gdf["oof_risk_score"], errors="coerce").mean()), 4)
                if "oof_risk_score" in gdf.columns else np.nan,
            })
        t_df = pd.DataFrame(t_rows)
        t_cols = ["Tertile", "N", "Median OS (d)", "Mean Risk"] if mobile_view else list(t_df.columns)
        st.dataframe(t_df[t_cols], use_container_width=True, hide_index=True)
        if "Median OS (d)" in t_df.columns and t_df["Median OS (d)"].notna().any():
            st.bar_chart(t_df.set_index("Tertile")[["Median OS (d)"]])

    for mol_col in ["IDH1", "MGMT"]:
        if mol_col in df.columns:
            st.subheader(f"{mol_col} Subgroup Survival Summary")
            m_rows = []
            for val, gdf in df.groupby(mol_col, dropna=False):
                m_rows.append({
                    mol_col: str(val),
                    "N": len(gdf),
                    "Events": int(gdf["os_event"].fillna(0).sum()),
                    "Median OS (d)": round(float(gdf["os_time_days"].median()), 1) if gdf["os_time_days"].notna().any() else np.nan,
                })
            m_df = pd.DataFrame(m_rows)
            st.dataframe(m_df, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Subject-Level Clinical, Genomic & Risk Profile")
    subj_ids = sorted(df["Subject_ID"].unique().tolist())
    chosen_id = st.selectbox("Select Subject_ID", subj_ids)
    row = df[df["Subject_ID"] == chosen_id].iloc[0]

    clin_gen_cols = [
        "Subject_ID", "Age_at_scan_years", "Gender", "KPS",
        "GTR_over90percent", "IDH1", "MGMT", "os_time_days", "os_event",
    ]
    risk_cols = [
        "oof_risk_score", "oof_risk_tertile",
        "oof_risk_combined_clin_radiogenomic", "oof_risk_tertile_combined",
    ]

    if mobile_view:
        st.markdown("**Clinical & Genomic**")
        for c in clin_gen_cols:
            if c in row.index:
                st.write(f"- **{c}:** {row[c]}")
        st.markdown("**Risk Scores**")
        for c in risk_cols:
            if c in row.index:
                st.write(f"- **{c}:** {row[c]}")
    else:
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("**Clinical & Genomic Variables**")
            for c in clin_gen_cols:
                if c in row.index:
                    st.write(f"- **{c}:** {row[c]}")
        with col_r:
            st.markdown("**Out-of-Fold Risk Predictions**")
            for c in risk_cols:
                if c in row.index:
                    st.write(f"- **{c}:** {row[c]}")

with tab3:
    st.subheader("Top Radiomic Associations & Combined Model Weights")
    if "top_feats" in data and not data["top_feats"].empty:
        tf = data["top_feats"].copy()
        seq_vals = ["All"] + sorted(tf["sequence"].dropna().astype(str).unique().tolist()) if "sequence" in tf.columns else ["All"]
        lbl_vals = ["All"] + sorted(tf["label"].dropna().astype(str).unique().tolist()) if "label" in tf.columns else ["All"]
        cls_vals = ["All"] + sorted(tf["feature_class"].dropna().astype(str).unique().tolist()) if "feature_class" in tf.columns else ["All"]

        if mobile_view:
            s_seq = st.selectbox("Sequence", seq_vals, key="m_seq")
            s_lbl = st.selectbox("Tumor Label", lbl_vals, key="m_lbl")
            s_cls = st.selectbox("Feature Class", cls_vals, key="m_cls")
        else:
            f1, f2, f3 = st.columns(3)
            s_seq = f1.selectbox("MRI Sequence", seq_vals, key="d_seq")
            s_lbl = f2.selectbox("Tumor Label", lbl_vals, key="d_lbl")
            s_cls = f3.selectbox("Feature Class", cls_vals, key="d_cls")

        sub = tf.copy()
        if s_seq != "All" and "sequence" in sub.columns:
            sub = sub[sub["sequence"].astype(str) == s_seq]
        if s_lbl != "All" and "label" in sub.columns:
            sub = sub[sub["label"].astype(str) == s_lbl]
        if s_cls != "All" and "feature_class" in sub.columns:
            sub = sub[sub["feature_class"].astype(str) == s_cls]

        show_cols = (
            [c for c in ["feature", "sequence", "label", "signed_corr_with_oof_risk"] if c in sub.columns]
            if mobile_view
            else [c for c in ["feature", "sequence", "label", "feature_class", "image_type", "signed_corr_with_oof_risk"] if c in sub.columns]
        )
        st.dataframe(sub[show_cols].head(25), use_container_width=True, hide_index=True)

    if "top_weights" in data and not data["top_weights"].empty:
        st.markdown("**Top Combined Model Features (|Mean Fold Weight|)**")
        tw = data["top_weights"].copy()
        tw_cols = [c for c in ["feature", "mean_fold_weight"] if c in tw.columns] if mobile_view else list(tw.columns)
        st.dataframe(tw[tw_cols].head(20), use_container_width=True, hide_index=True)

with tab4:
    st.subheader("How Others Can Use This Pipeline on Other MRI Images")
    st.markdown(
        """
        To adapt this radiogenomics workflow to a new MRI dataset (such as another glioma cohort, an institutional dataset, or a focused `T1GD` + `FLAIR` sub-study), external users need:

        1. **Co-Registered MRI Sequences & Segmentation Masks:** Aligned multi-sequence scans per subject (e.g., NIfTI `.nii.gz`) with matching tumor sub-region labels, preprocessed consistently and extracted with a **locked PyRadiomics parameter YAML** file.
        2. **Subject Manifest & Outcome Mapping:** A clean subject-level table linking `Subject_ID` to available clinical/molecular variables (`Age`, `KPS`, `IDH1`, `MGMT`, etc.) and outcome fields (`os_time_days`, `os_event`), mapping or omitting unavailable columns cleanly.
        3. **Leakage-Free Training & Harmonization:** Fitting imputation, scaling, feature selection, and multi-site/scanner harmonization (e.g., ComBat) **strictly inside each training fold** during cross-validation—or applying saved training-fold transformers/models directly when running inference on an external cohort.
        4. **Packaged Scripts & Dependencies:** A clean repository containing the extraction/merging/modeling scripts, `requirements.txt`, locked `.yaml` configuration, and a `README.md` documenting expected inputs and output CSVs.
        """
    )
