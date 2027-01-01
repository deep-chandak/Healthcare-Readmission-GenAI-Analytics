CREATE DATABASE IF NOT EXISTS healthcare_readmission_analytics;
USE healthcare_readmission_analytics;

DROP TABLE IF EXISTS billing_outcomes;
DROP TABLE IF EXISTS treatments_labs;
DROP TABLE IF EXISTS admissions;
DROP TABLE IF EXISTS patients;
DROP TABLE IF EXISTS mediclaim_policies;

CREATE TABLE mediclaim_policies (
    policy_id VARCHAR(20) PRIMARY KEY,
    insurer_name VARCHAR(60),
    plan_name VARCHAR(80),
    insurance_type VARCHAR(30),
    sum_insured_inr INT,
    copay_pct INT,
    room_rent_cap_inr_day INT,
    claim_settlement_tat_days INT
);

CREATE TABLE patients (
    patient_id VARCHAR(20) PRIMARY KEY,
    age_group VARCHAR(15),
    gender VARCHAR(15),
    policy_id VARCHAR(20),
    chronic_conditions_count INT,
    FOREIGN KEY (policy_id) REFERENCES mediclaim_policies(policy_id)
);

CREATE TABLE admissions (
    admission_id VARCHAR(20) PRIMARY KEY,
    patient_id VARCHAR(20),
    department VARCHAR(40),
    admission_type VARCHAR(20),
    admit_date DATETIME,
    discharge_date DATETIME,
    length_of_stay_days DECIMAL(5,1),
    ed_wait_minutes INT,
    FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
);

CREATE TABLE treatments_labs (
    treatment_id VARCHAR(20) PRIMARY KEY,
    admission_id VARCHAR(20),
    procedures_count INT,
    medications_count INT,
    lab_turnaround_mins INT,
    discharge_followup_scheduled VARCHAR(10),
    FOREIGN KEY (admission_id) REFERENCES admissions(admission_id)
);

CREATE TABLE billing_outcomes (
    outcome_id VARCHAR(20) PRIMARY KEY,
    admission_id VARCHAR(20),
    total_bill_inr BIGINT,
    insurance_approved_inr BIGINT,
    out_of_pocket_inr BIGINT,
    readmitted_30_days INT,
    FOREIGN KEY (admission_id) REFERENCES admissions(admission_id)
);
