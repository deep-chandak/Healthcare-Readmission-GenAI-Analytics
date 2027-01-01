import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb

base_dir = r"C:\Users\deepc\OneDrive\Desktop\Healthcare-Readmission-GenAI-Analytics"
data_dir = os.path.join(base_dir, "data")
dash_dir = os.path.join(base_dir, "dashboard")

# 1. Load tables
patients = pd.read_csv(os.path.join(data_dir, "patients.csv"))
policies = pd.read_csv(os.path.join(data_dir, "mediclaim_policies.csv"))
admissions = pd.read_csv(os.path.join(data_dir, "admissions.csv"))
treatments = pd.read_csv(os.path.join(data_dir, "treatments_labs.csv"))
outcomes = pd.read_csv(os.path.join(data_dir, "billing_outcomes.csv"))

df = admissions.merge(patients, on="patient_id")

if "policy_id" in df.columns:
    df = df.merge(
        policies[["policy_id", "insurer_name", "insurance_type", "copay_pct", "room_rent_cap_inr_day"]],
        on="policy_id"
    )
else:
    policy_lookup = policies.drop_duplicates("insurance_type")[
        ["insurance_type", "insurer_name", "copay_pct", "room_rent_cap_inr_day"]
    ]
    df = df.merge(policy_lookup, on="insurance_type")

df = (
    df
    .merge(treatments, on="admission_id")
    .merge(outcomes[["admission_id", "readmitted_30_days"]], on="admission_id")
)

# 2. Leakage-Free Historical Feature Engineering
df["admit_date"] = pd.to_datetime(df["admit_date"])
df = df.sort_values(["patient_id", "admit_date"]).reset_index(drop=True)

df["prior_admissions_count"] = df.groupby("patient_id").cumcount()
df["is_emergency"] = (df["admission_type"] == "Emergency").astype(int)
df["prior_ed_visits"] = df.groupby("patient_id")["is_emergency"].cumsum() - df["is_emergency"]
df["followup_missing"] = (df["discharge_followup_scheduled"] == "No").astype(int)
df["polypharmacy_flag"] = (df["medications_count"] >= 6).astype(int)

cat_cols = ["age_group", "gender", "department", "admission_type", "insurance_type"]
num_cols = [
    "chronic_conditions_count", "length_of_stay_days", "ed_wait_minutes",
    "procedures_count", "medications_count", "lab_turnaround_mins",
    "followup_missing", "polypharmacy_flag", "copay_pct",
    "prior_admissions_count", "prior_ed_visits"
]

X_encoded = pd.get_dummies(df[cat_cols + num_cols], columns=cat_cols, dtype=float)
feature_names = list(X_encoded.columns)
y = df["readmitted_30_days"].values

# 3. Patient-Grouped 80/20 Train/Test Split (prevents patient leakage)
rng = np.random.default_rng(42)
unique_patients = df["patient_id"].unique()
test_patients = set(rng.choice(unique_patients, size=int(0.2 * len(unique_patients)), replace=False))
test_mask = df["patient_id"].isin(test_patients).values

X_train, y_train = X_encoded[~test_mask], y[~test_mask]
X_test, y_test = X_encoded[test_mask], y[test_mask]

# 4. Pure-NumPy Metrics (ROC-AUC, PR-AUC, Brier Score)
def compute_metrics(y_true, y_prob):
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    tpr = tp / tp[-1]
    fpr = fp / fp[-1]
    roc_auc = np.trapezoid(tpr, fpr)
    precision = tp / (tp + fp)
    pr_auc = np.sum((tpr - np.concatenate(([0.0], tpr[:-1]))) * precision)
    brier = np.mean((y_prob - y_true) ** 2)
    return roc_auc, pr_auc, brier

# 5. Train XGBoost Model
dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_names)
dtest = xgb.DMatrix(X_test, label=y_test, feature_names=feature_names)
dall = xgb.DMatrix(X_encoded, feature_names=feature_names)

params = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "seed": 42
}
booster = xgb.train(params, dtrain, num_boost_round=220)
test_probs = booster.predict(dtest)
all_probs = booster.predict(dall)

roc, pr, brier = compute_metrics(y_test, test_probs)
print("=== XGBOOST MODEL EVALUATION (Patient-Grouped Test Set) ===")
print(f"ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f} | Brier Calibration Score: {brier:.4f}")

# 6. Native XGBoost SHAP Values (pred_contribs=True -> zero extra DLLs needed)
shap_contribs = booster.predict(dall, pred_contribs=True)[:, :-1]  # drop bias term

mean_abs_shap = np.abs(shap_contribs).mean(axis=0)
top10_idx = np.argsort(mean_abs_shap)[-10:]

plt.figure(figsize=(9, 5))
plt.barh([feature_names[i] for i in top10_idx], mean_abs_shap[top10_idx], color="#0F766E")
plt.xlabel("Mean |SHAP Value| (Impact on 30-Day Readmission Risk)")
plt.title("Top 10 Clinical & Operational Drivers of 30-Day Readmission")
plt.tight_layout()
plt.savefig(os.path.join(dash_dir, "shap_summary.png"), dpi=150)
plt.close()
print("Saved SHAP feature importance chart to dashboard/shap_summary.png")

top_drivers = []
for row_shap in shap_contribs:
    top_idx = np.argsort(row_shap)[::-1][:2]
    drivers = [f"{feature_names[i]} (+{row_shap[i]:.2f})" for i in top_idx if row_shap[i] > 0]
    top_drivers.append(", ".join(drivers) if drivers else "Baseline low-risk profile")

# 7. Export Scored Triage Table
risk_tiers = pd.cut(all_probs, bins=[-0.01, 0.25, 0.45, 1.01], labels=["Low", "Medium", "High"])

scored_df = pd.DataFrame({
    "admission_id": df["admission_id"],
    "patient_id": df["patient_id"],
    "department": df["department"],
    "insurer_name": df["insurer_name"],
    "readmit_risk_score": np.round(all_probs, 4),
    "risk_tier": risk_tiers,
    "top_shap_drivers": top_drivers,
    "actual_readmitted": df["readmitted_30_days"]
})

scored_df.to_csv(os.path.join(data_dir, "patient_risk_scores.csv"), index=False)
print(f"Exported {len(scored_df):,} patient risk scores to data/patient_risk_scores.csv")
print(scored_df["risk_tier"].value_counts())
