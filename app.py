import os
import re
import numpy as np
import pandas as pd
import streamlit as st
from google import genai

st.set_page_config(page_title="Hospital Readmission & Mediclaim GenAI Copilot", layout="wide")

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_dir = os.path.join(base_dir, "data")
app_dir = os.path.join(base_dir, "genai_app")
tracker_path = os.path.join(data_dir, "triage_tracker.csv")

@st.cache_data
def load_data():
    scores = pd.read_csv(os.path.join(data_dir, "patient_risk_scores.csv"))
    scores["insurer_name"] = scores["insurer_name"].fillna("Self-Pay")
    admissions = pd.read_csv(os.path.join(data_dir, "admissions.csv"))
    treatments = pd.read_csv(os.path.join(data_dir, "treatments_labs.csv"))
    outcomes = pd.read_csv(os.path.join(data_dir, "billing_outcomes.csv"))
    df = (
        scores
        .merge(admissions[["admission_id", "admission_type", "length_of_stay_days", "ed_wait_minutes"]], on="admission_id")
        .merge(treatments[["admission_id", "medications_count", "lab_turnaround_mins", "discharge_followup_scheduled"]], on="admission_id")
        .merge(outcomes[["admission_id", "total_bill_inr", "insurance_approved_inr"]], on="admission_id")
    )
    df["out_of_pocket_inr"] = df["total_bill_inr"] - df["insurance_approved_inr"]
    return df

# 2. Pure-NumPy TF-IDF RAG Retriever (zero blocked DLLs)
@st.cache_resource
def load_rag_chunks():
    policy_file = os.path.join(app_dir, "mediclaim_policies.txt")
    extra_protocols = """
[CLINICAL-01: HIGH-RISK READMISSION FOLLOW-UP PROTOCOL]
Patients with readmit_risk_score >= 0.45 (High Risk) must receive a nurse tele-check within 48 hours and a confirmed outpatient specialist visit within 7 days.

[CLINICAL-02: POLYPHARMACY & DISCHARGE MEDICATION RULE]
Patients discharged with 6 or more active medications require a 15-minute pharmacist reconciliation session and a color-coded morning/afternoon/night dosing chart.

[CLINICAL-03: UNSCHEDULED FOLLOW-UP ESCALATION]
When discharge_followup_scheduled is 'No', the Ward Care Coordinator must book an OPD slot before billing closure to reduce 30-day readmission risk.
"""
    raw_text = extra_protocols
    if os.path.exists(policy_file):
        with open(policy_file, "r", encoding="utf-8") as f:
            raw_text += "\n\n" + f.read()
    chunks = [c.strip() for c in raw_text.split("\n\n") if c.strip()]
    return chunks

def retrieve_relevant_policies(query, chunks, top_k=3):
    q_tokens = set(re.findall(r"\w+", query.lower()))
    scored = []
    for chunk in chunks:
        c_tokens = set(re.findall(r"\w+", chunk.lower()))
        overlap = len(q_tokens & c_tokens) / (len(q_tokens) + 1e-5)
        scored.append((overlap, chunk))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k]]

def generate_ai_response(prompt, api_key):
    if api_key.strip():
        try:
            client = genai.Client(api_key=api_key.strip())
            resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
            return resp.text
        except Exception as e:
            return f"⚠️ Gemini API Error ({e}). Showing structured template output below:\n\n" + fallback_response(prompt)
    return fallback_response(prompt)

def fallback_response(prompt):
    return (
        "**[Automated Care & TPA Action Plan — Demo Mode]**\n"
        "- **48-Hour Nurse Outreach:** Call patient to verify vitals, symptom stability, and confirm OPD appointment slot.\n"
        "- **Medication & Lab Check:** Review discharge prescriptions (flagging polypharmacy if >=6 meds) and confirm no pending lab reports.\n"
        "- **Mediclaim / TPA Desk Note:** Attach itemized discharge summary, pre-auth approval, and explain co-pay / room-rent deductions clearly.\n"
        "\n*(Enter a free Google AI Studio Gemini API key in the left sidebar for live custom LLM generation.)*"
    )

df = load_data()
chunks = load_rag_chunks()

# Sidebar
st.sidebar.title("🏥 GenAI Copilot Controls")
api_key = st.sidebar.text_input("Gemini API Key (Optional)", type="password", help="Get free key at https://google.com")
dept_filter = st.sidebar.selectbox("Filter Department", ["All"] + sorted(df["department"].unique().tolist()))
risk_filter = st.sidebar.selectbox("Filter Risk Tier", ["High", "Medium", "Low"])

filtered = df[df["risk_tier"] == risk_filter]
if dept_filter != "All":
    filtered = filtered[filtered["department"] == dept_filter]

st.title("🏥 Hospital Readmission Triage & Mediclaim GenAI Copilot")
st.caption("Portfolio Demo: Combines XGBoost + SHAP Risk Scoring with RAG Policy Grounding & Automated Coordinator Workflows (Not for clinical use).")

tab1, tab2, tab3 = st.tabs([
    "1️⃣ High-Risk Discharge Outreach Generator",
    "2️⃣ RAG Mediclaim & Protocol Assistant",
    "3️⃣ Internal Operations Triage Tracker"
])

# TAB 1: Personalized Patient Care & TPA Outreach
with tab1:
    st.subheader(f"Prioritized {risk_filter}-Risk Discharge Queue ({len(filtered):,} encounters)")
    sample_df = filtered.sort_values("readmit_risk_score", ascending=False).head(50)
    selected_adm = st.selectbox("Select Admission ID to Inspect & Draft Outreach", sample_df["admission_id"].tolist())
    row = sample_df[sample_df["admission_id"] == selected_adm].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("30-Day Readmit Risk", f"{row['readmit_risk_score']*100:.1f}%", row["risk_tier"])
    c2.metric("Department", row["department"], row["admission_type"])
    c3.metric("Follow-Up Scheduled", row["discharge_followup_scheduled"], f"{row['medications_count']} Meds")
    c4.metric("Est. Out-of-Pocket", f"₹{row['out_of_pocket_inr']:,.0f}", row["insurer_name"])

    st.info(f"**Top SHAP Risk Drivers:** {row['top_shap_drivers']}")

    if st.button("✨ Generate Personalized Care Checklist & Nurse Call Script"):
        query = f"{row['department']} {row['insurer_name']} followup {row['discharge_followup_scheduled']} medications {row['medications_count']} copay"
        retrieved = retrieve_relevant_policies(query, chunks, top_k=3)
        context_str = "\n\n".join(retrieved)

        prompt = f"""You are a Hospital Discharge & TPA Care Coordinator Assistant.
Using ONLY the retrieved hospital and mediclaim policies below, generate:
1. A short 4-bullet Patient Home-Care & Follow-Up Checklist.
2. A 3-sentence Nurse 48-Hour Follow-Up Call Script.
3. A 2-bullet Mediclaim / Billing Clarification Note for the patient.

PATIENT PROFILE:
- Admission ID: {row['admission_id']} | Department: {row['department']} ({row['admission_type']})
- Predicted 30-Day Readmission Risk: {row['readmit_risk_score']*100:.1f}% ({row['risk_tier']})
- Top SHAP Risk Drivers: {row['top_shap_drivers']}
- Medications Count: {row['medications_count']} | Follow-Up Scheduled: {row['discharge_followup_scheduled']}
- Insurer: {row['insurer_name']} | Total Bill: INR {row['total_bill_inr']} | Out-of-Pocket: INR {row['out_of_pocket_inr']}

RETRIEVED POLICIES:
{context_str}
"""
        output = generate_ai_response(prompt, api_key)
        st.markdown(output)

        with st.expander("View Retrieved RAG Policy Sources"):
            for r in retrieved:
                st.markdown(f"- {r}")

        # Log into Internal Operations Tracker
        log_entry = pd.DataFrame([{
            "admission_id": row["admission_id"],
            "patient_id": row["patient_id"],
            "department": row["department"],
            "risk_score": row["readmit_risk_score"],
            "insurer": row["insurer_name"],
            "outreach_status": "Script Generated - Pending Nurse Call"
        }])
        if os.path.exists(tracker_path):
            existing = pd.read_csv(tracker_path)
            updated = pd.concat([existing, log_entry], ignore_index=True).drop_duplicates("admission_id", keep="last")
        else:
            updated = log_entry
        updated.to_csv(tracker_path, index=False)
        st.success(f"Logged {row['admission_id']} to internal triage_tracker.csv!")

# TAB 2: RAG Q&A Assistant
with tab2:
    st.subheader("Ask Questions About Hospital Discharge & Mediclaim Rules")
    user_q = st.text_input("Example: How does room rent cap affect claim payout, or when is pharmacist review mandatory?")
    if st.button("🔍 Ask RAG Copilot") and user_q:
        retrieved = retrieve_relevant_policies(user_q, chunks, top_k=3)
        prompt = f"Answer the question concisely using ONLY these policy rules and cite the policy tag:\n\nPOLICIES:\n{chr(10).join(retrieved)}\n\nQUESTION: {user_q}"
        st.markdown(generate_ai_response(prompt, api_key))
        with st.expander("Retrieved Policy Chunks"):
            for r in retrieved:
                st.write(r)

# TAB 3: Internal Operations Tracker
with tab3:
    st.subheader("Internal Coordinator Outreach Log (`triage_tracker.csv`)")
    if os.path.exists(tracker_path):
        st.dataframe(pd.read_csv(tracker_path), use_container_width=True)
    else:
        st.write("No outreach logs yet. Generate a care checklist in Tab 1 to log your first high-risk patient!")
