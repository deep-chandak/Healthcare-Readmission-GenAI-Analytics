import numpy as np
import pandas as pd

np.random.seed(42)

# 1. Mediclaim Policies Table (5 plans)
mediclaim = pd.DataFrame([
    {
        'policy_id': 'MED_STAR_5L',
        'insurer_name': 'Star Health',
        'plan_name': 'Family Health Optima',
        'insurance_type': 'Private',
        'sum_insured_inr': 500000,
        'copay_pct': 10,
        'room_rent_cap_inr_day': 5000,
        'icu_cap_inr_day': 10000,
        'pre_auth_required': 'Yes',
        'sub_limit_pct': 0,
        'waiting_period_days': 30,
        'claim_settlement_tat_days': 7
    },
    {
        'policy_id': 'MED_NIVA_10L',
        'insurer_name': 'Niva Bupa',
        'plan_name': 'ReAssure 2.0',
        'insurance_type': 'Private',
        'sum_insured_inr': 1000000,
        'copay_pct': 0,
        'room_rent_cap_inr_day': 0,
        'icu_cap_inr_day': 0,
        'pre_auth_required': 'Yes',
        'sub_limit_pct': 0,
        'waiting_period_days': 30,
        'claim_settlement_tat_days': 5
    },
    {
        'policy_id': 'MED_ICICI_5L',
        'insurer_name': 'ICICI Lombard',
        'plan_name': 'Health AdvantEdge',
        'insurance_type': 'Private',
        'sum_insured_inr': 500000,
        'copay_pct': 20,
        'room_rent_cap_inr_day': 6000,
        'icu_cap_inr_day': 12000,
        'pre_auth_required': 'Yes',
        'sub_limit_pct': 50,
        'waiting_period_days': 30,
        'claim_settlement_tat_days': 10
    },
    {
        'policy_id': 'MED_PMJAY_5L',
        'insurer_name': 'State / PM-JAY',
        'plan_name': 'Ayushman Bharat Package',
        'insurance_type': 'Government_Scheme',
        'sum_insured_inr': 500000,
        'copay_pct': 0,
        'room_rent_cap_inr_day': 2500,
        'icu_cap_inr_day': 5000,
        'pre_auth_required': 'Yes',
        'sub_limit_pct': 70,
        'waiting_period_days': 0,
        'claim_settlement_tat_days': 14
    },
    {
        'policy_id': 'MED_NONE_0',
        'insurer_name': 'None',
        'plan_name': 'Self-Pay / Uninsured',
        'insurance_type': 'Self_Pay',
        'sum_insured_inr': 0,
        'copay_pct': 100,
        'room_rent_cap_inr_day': 0,
        'icu_cap_inr_day': 0,
        'pre_auth_required': 'No',
        'sub_limit_pct': 0,
        'waiting_period_days': 0,
        'claim_settlement_tat_days': 0
    }
])

# 2. Patients Table (8,000 patients with policy_id matching 01_schema.sql)
n_patients = 8000
patients = pd.DataFrame({
    'patient_id': [f'PAT_{i:06d}' for i in range(1, n_patients + 1)],
    'age_group': np.random.choice(
        ['18-30', '31-45', '46-60', '61-75', '76+'],
        n_patients,
        p=[0.12, 0.20, 0.28, 0.25, 0.15]
    ),
    'gender': np.random.choice(['Female', 'Male'], n_patients, p=[0.49, 0.51]),
    'policy_id': np.random.choice(
        mediclaim['policy_id'],
        n_patients,
        p=[0.18, 0.14, 0.13, 0.35, 0.20]
    ),
    'chronic_conditions_count': np.random.poisson(lam=1.6, size=n_patients).clip(0, 6)
})

# 3. Admissions Table (25,000 encounters)
n_admissions = 25000
departments = ['Cardiology', 'General Medicine', 'Orthopedics', 'Neurology', 'Pulmonology']
admission_types = ['Emergency', 'Scheduled']

admit_dates = pd.to_datetime('2025-01-01') + pd.to_timedelta(
    np.random.randint(0, 330, n_admissions), unit='D'
) + pd.to_timedelta(np.random.randint(0, 24, n_admissions), unit='h')

adm_type = np.random.choice(admission_types, n_admissions, p=[0.62, 0.38])
los_days = np.where(
    adm_type == 'Emergency',
    np.random.gamma(shape=2.6, scale=1.8, size=n_admissions),
    np.random.gamma(shape=2.0, scale=1.4, size=n_admissions)
).clip(1, 21).round(1)

discharge_dates = admit_dates + pd.to_timedelta(los_days, unit='D')
ed_wait_mins = np.where(
    adm_type == 'Emergency',
    np.random.exponential(scale=55, size=n_admissions).clip(5, 360),
    np.random.exponential(scale=18, size=n_admissions).clip(0, 120)
).round(0).astype(int)

admissions = pd.DataFrame({
    'admission_id': [f'ADM_{i:06d}' for i in range(1, n_admissions + 1)],
    'patient_id': np.random.choice(patients['patient_id'], n_admissions),
    'department': np.random.choice(departments, n_admissions, p=[0.24, 0.30, 0.18, 0.15, 0.13]),
    'admission_type': adm_type,
    'admit_date': admit_dates,
    'discharge_date': discharge_dates,
    'length_of_stay_days': los_days,
    'ed_wait_minutes': ed_wait_mins
})

# 4. Treatments & Labs Table (1:1 with admissions)
treatments_labs = pd.DataFrame({
    'treatment_id': [f'TRT_{i:06d}' for i in range(1, n_admissions + 1)],
    'admission_id': admissions['admission_id'],
    'procedures_count': np.random.poisson(lam=1.8, size=n_admissions).clip(0, 8),
    'medications_count': np.random.poisson(lam=5.2, size=n_admissions).clip(1, 16),
    'lab_turnaround_mins': np.random.gamma(shape=3.0, scale=42, size=n_admissions).clip(20, 600).round(0).astype(int),
    'discharge_followup_scheduled': np.random.choice(['Yes', 'No'], n_admissions, p=[0.68, 0.32])
})

# 5. Billing & 30-Day Readmission Outcomes (includes out_of_pocket_inr)
merged = (
    admissions
    .merge(patients, on='patient_id')
    .merge(mediclaim[['policy_id', 'insurance_type']], on='policy_id')
    .merge(treatments_labs, on='admission_id')
)

logit = (
    -2.25
    + 0.34 * merged['chronic_conditions_count']
    + 0.08 * (merged['medications_count'] - 5)
    + 0.55 * (merged['admission_type'] == 'Emergency').astype(float)
    + 0.72 * (merged['discharge_followup_scheduled'] == 'No').astype(float)
    + 0.30 * merged['department'].isin(['Cardiology', 'Pulmonology']).astype(float)
    + 0.0022 * (merged['lab_turnaround_mins'] - 120)
)
readmit_prob = 1 / (1 + np.exp(-logit))
readmitted_30_days = (np.random.rand(n_admissions) < readmit_prob).astype(int)

base_bill = (
    18000
    + merged['length_of_stay_days'] * 6500
    + merged['procedures_count'] * 14000
    + np.where(merged['department'] == 'Cardiology', 25000, 0)
)
total_bill_inr = (base_bill * np.random.uniform(0.85, 1.30, n_admissions)).round(0).astype(int)
approval_ratio = np.where(
    merged['insurance_type'] == 'Self_Pay',
    0.0,
    np.where(merged['insurance_type'] == 'Government_Scheme', 0.72, 0.88)
)
insurance_approved_inr = (total_bill_inr * approval_ratio).round(0).astype(int)

billing_outcomes = pd.DataFrame({
    'outcome_id': [f'OUT_{i:06d}' for i in range(1, n_admissions + 1)],
    'admission_id': admissions['admission_id'],
    'total_bill_inr': total_bill_inr,
    'insurance_approved_inr': insurance_approved_inr,
    'out_of_pocket_inr': total_bill_inr - insurance_approved_inr,
    'readmitted_30_days': readmitted_30_days
})

mediclaim.to_csv('mediclaim_policies.csv', index=False)
patients.to_csv('patients.csv', index=False)
admissions.to_csv('admissions.csv', index=False)
treatments_labs.to_csv('treatments_labs.csv', index=False)
billing_outcomes.to_csv('billing_outcomes.csv', index=False)

print("Generated all 5 schema-aligned CSV files successfully!")
print(f"Readmission rate: {readmitted_30_days.mean():.2%}")
