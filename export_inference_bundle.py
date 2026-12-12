from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(
    r"C:\Users\FOXTECH\Documents\GBM_Radiomics\MSc_Thesis_Radiogenomics\03_Full_Pipeline_True_Full_Radiomics"
)
IN_PATH = BASE_DIR / "05_true_full_stage3_prepared.csv"
OOF_COMB_PATH = BASE_DIR / "08_true_full_combined_clinical_radiogenomic_oof.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

time_col = "os_time_days"
event_col = "os_event"
top_k = 200
alpha = 50.0
seed = 42

df = pd.read_csv(IN_PATH, low_memory=False)
df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
df[event_col] = pd.to_numeric(df[event_col], errors="coerce")

valid_mask = (
    df[time_col].notna()
    & df[event_col].notna()
    & (df[time_col] > 0)
    & df[event_col].isin([0, 1])
)
df_surv = df.loc[valid_mask].copy().reset_index(drop=True)
df_surv[event_col] = df_surv[event_col].astype(int)

y_time = df_surv[time_col].to_numpy(dtype=float)
y_event = df_surv[event_col].to_numpy(dtype=int)

# Match Stage_6 X_combined feature construction
rad_cols = [c for c in df_surv.columns if c.startswith("seq_") and "_diagnostics_" not in c]
X_rad = df_surv[rad_cols].apply(pd.to_numeric, errors="coerce")

clin_frames = []
for c in ["Age_at_scan_years", "KPS"]:
    if c in df_surv.columns:
        clin_frames.append(pd.to_numeric(df_surv[c], errors="coerce").rename(c))
for c in ["Gender", "GTR_over90percent"]:
    if c in df_surv.columns:
        clin_frames.append(
            pd.get_dummies(df_surv[c].fillna("Missing").astype(str), prefix=c, dtype=float)
        )
X_clin = pd.concat(clin_frames, axis=1) if clin_frames else pd.DataFrame(index=df_surv.index)

gen_frames = []
for c in ["IDH1", "MGMT"]:
    if c in df_surv.columns:
        gen_frames.append(
            pd.get_dummies(df_surv[c].fillna("Missing").astype(str), prefix=c, dtype=float)
        )
X_gen = pd.concat(gen_frames, axis=1) if gen_frames else pd.DataFrame(index=df_surv.index)

X_combined = pd.concat([X_clin, X_gen, X_rad], axis=1)
feature_columns = list(X_combined.columns)

# Fit imputer & scaler on training cohort
imputer = SimpleImputer(strategy="median")
scaler = StandardScaler()
X_imp = imputer.fit_transform(X_combined.to_numpy(dtype=float))
X_sc = np.nan_to_num(scaler.fit_transform(X_imp), nan=0.0, posinf=0.0, neginf=0.0)

# Rank & select top_k features
if X_sc.shape[1] > top_k:
    e_c = y_event - y_event.mean()
    e_n = np.linalg.norm(e_c) + 1e-12
    scores = np.array([
        abs(float(np.dot(X_sc[:, j] - X_sc[:, j].mean(), e_c)))
        / ((np.linalg.norm(X_sc[:, j] - X_sc[:, j].mean()) + 1e-12) * e_n)
        for j in range(X_sc.shape[1])
    ])
    selected_idx = np.argsort(scores)[::-1][:top_k]
else:
    selected_idx = np.arange(X_sc.shape[1])

X_sel = X_sc[:, selected_idx]

has_sksurv = False
try:
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    from sksurv.util import Surv
    has_sksurv = True
    y_surv = Surv.from_arrays(event=y_event.astype(bool), time=y_time)
    model = CoxPHSurvivalAnalysis(alpha=max(alpha, 1e-3))
    model.fit(X_sel, y_surv)
    model_type = "CoxPHSurvivalAnalysis"
except ImportError:
    log_t = np.log(np.clip(y_time, 1.0, None))
    target_proxy = np.where(y_event == 1, -log_t, -0.5 * log_t)
    model = Ridge(alpha=alpha, random_state=seed)
    model.fit(X_sel, target_proxy)
    model_type = "Ridge_Survival_Proxy"

cutoffs = None
if OOF_COMB_PATH.exists():
    oof_comb_df = pd.read_csv(OOF_COMB_PATH)
    if "oof_risk_combined_clin_radiogenomic" in oof_comb_df.columns:
        s_vals = pd.to_numeric(oof_comb_df["oof_risk_combined_clin_radiogenomic"], errors="coerce").dropna()
        if not s_vals.empty:
            cutoffs = (float(np.quantile(s_vals, 1 / 3)), float(np.quantile(s_vals, 2 / 3)))

bundle = {
    "feature_columns": feature_columns,
    "selected_indices": selected_idx.tolist(),
    "selected_feature_names": [feature_columns[i] for i in selected_idx],
    "imputer": imputer,
    "scaler": scaler,
    "model": model,
    "model_type": model_type,
    "risk_tertile_cutoffs": cutoffs,
    "cohort": "UPENN-GBM",
    "n_subjects": int(len(df_surv)),
    "sequences": ["T1", "T2", "T1GD", "FLAIR"],
}

out_file = MODELS_DIR / "gbm_risk_bundle.joblib"
joblib.dump(bundle, out_file)
print("Saved inference bundle to:", out_file)
print("Model type:", model_type, "| Selected features:", len(selected_idx), "| Cutoffs:", cutoffs)