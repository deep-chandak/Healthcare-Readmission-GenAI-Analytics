USE healthcare_readmission_analytics;

-- 1. Department ALOS, ED wait, and 30-day readmission rate
SELECT
    a.department,
    COUNT(*) AS total_admissions,
    ROUND(AVG(a.length_of_stay_days), 2) AS avg_los_days,
    ROUND(AVG(a.ed_wait_minutes), 1) AS avg_ed_wait_mins,
    ROUND(AVG(b.readmitted_30_days) * 100, 2) AS readmission_rate_pct
FROM admissions a
JOIN billing_outcomes b ON a.admission_id = b.admission_id
GROUP BY a.department
ORDER BY readmission_rate_pct DESC;

-- 2. Follow-up impact on 30-day readmissions
SELECT
    t.discharge_followup_scheduled,
    COUNT(*) AS encounters,
    ROUND(AVG(b.readmitted_30_days) * 100, 2) AS readmission_rate_pct
FROM treatments_labs t
JOIN billing_outcomes b ON t.admission_id = b.admission_id
GROUP BY t.discharge_followup_scheduled;

-- 3. Mediclaim out-of-pocket burden & approval share by insurance type
WITH policy_summary AS (
    SELECT
        insurance_type,
        MIN(policy_id) AS sample_policy_id,
        GROUP_CONCAT(insurer_name ORDER BY policy_id SEPARATOR ' / ') AS insurers
    FROM mediclaim_policies
    GROUP BY insurance_type
)
SELECT
    p.insurance_type,
    ps.sample_policy_id,
    ps.insurers,
    COUNT(*) AS claims_count,
    ROUND(AVG(b.total_bill_inr - b.insurance_approved_inr), 0) AS avg_oop_inr,
    ROUND(SUM(b.insurance_approved_inr) * 100.0 / NULLIF(SUM(b.total_bill_inr), 0), 2) AS approval_ratio_pct
FROM billing_outcomes b
JOIN admissions a ON b.admission_id = a.admission_id
JOIN patients p ON a.patient_id = p.patient_id
JOIN policy_summary ps ON p.insurance_type = ps.insurance_type
GROUP BY p.insurance_type, ps.sample_policy_id, ps.insurers
ORDER BY avg_oop_inr DESC;

-- 4. Rank high-cost readmitted cohorts using window functions
WITH dept_readmit AS (
    SELECT
        a.department,
        p.age_group,
        SUM(CASE WHEN b.readmitted_30_days = 1 THEN (b.total_bill_inr - b.insurance_approved_inr) ELSE 0 END) AS readmit_oop_inr,
        ROUND(AVG(b.readmitted_30_days) * 100, 2) AS readmit_rate_pct
    FROM admissions a
    JOIN patients p ON a.patient_id = p.patient_id
    JOIN billing_outcomes b ON a.admission_id = b.admission_id
    GROUP BY a.department, p.age_group
)
SELECT
    department,
    age_group,
    readmit_oop_inr,
    readmit_rate_pct,
    DENSE_RANK() OVER (ORDER BY readmit_oop_inr DESC) AS cost_rank
FROM dept_readmit
ORDER BY cost_rank
LIMIT 15;
