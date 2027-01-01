*# 🏥 Healthcare-Readmission-GenAI-Analytics*



*\*\*End-to-End Hospital Operations Analytics, 30-Day Readmission Risk Prediction (XGBoost + SHAP), Mediclaim Shortfall Analysis \& RAG-Grounded GenAI Care Copilot\*\**



*> \*\*Disclaimer:\*\* Built with simulated hospital clinical and Indian mediclaim encounter data for portfolio demonstration purposes only. Not intended for clinical diagnosis, medical triage, or insurance underwriting decisions.*



*---*



*## 📌 Why This Project? (The Real-World Problem)*



*Hospitals, health-tech providers, and Third-Party Administrators (TPAs) face three interconnected operational bottlenecks every day:*



*1. \*\*Costly 30-Day Unplanned Readmissions:\*\* When patients leave the hospital without scheduled follow-up appointments, clear polypharmacy (6+ medications) instructions, or proper risk screening, many return to the Emergency Department within 30 days—driving preventable clinical complications and quality penalties.*

*2. \*\*Opaque Mediclaim \& Out-of-Pocket Surprises:\*\* Patients and billing desks struggle with complex Indian health insurance clauses—such as daily room-rent caps triggering proportionate deductions on surgeon/OT fees, co-payment percentages, and sum-insured ceilings—causing claim delays and unexpected financial burden.*

*3. \*\*Care Coordinator \& Nurse Burnout:\*\* Discharge nurses do not have time to manually review thousands of patient records, interpret machine learning outputs, look up policy documents, and write personalized home-care checklists and follow-up scripts from scratch.*



*\*\*The Solution:\*\* Rather than stopping at backward-looking dashboards or an isolated ML notebook, this project connects \*\*MySQL root-cause analytics\*\*, \*\*leakage-free predictive risk scoring with SHAP explainability\*\*, and a \*\*RAG-powered Gemini \& Streamlit Copilot\*\* into one unified workflow that tells hospital teams \*what happened\*, \*who is at high risk next\*, \*why\*, and \*automates the exact action plan\*.*



*---*



*## 🛠️ Tech Stack*



*\* \*\*Database \& Analytics:\*\* MySQL, SQL (CTEs, Deduplicated Subqueries, Multi-Table Joins, `GROUP\_CONCAT`, `DENSE\_RANK()` Window Functions)*

*\* \*\*Data Engineering \& ETL:\*\* Python (`pandas`, `numpy`, `SQLAlchemy`, `PyMySQL`)*

*\* \*\*Machine Learning \& Explainability:\*\* `XGBoost` (`DMatrix`), Patient-Grouped Validation, Native Tree `SHAP` Contributions (`pred\_contribs=True`), `matplotlib`*

*\* \*\*GenAI, RAG \& Application UI:\*\* Google Gemini API (`gemini-3.5-flash-lite`, `google-genai`), Custom Policy RAG Retriever, `Streamlit`*



*---*



*## 🏗️ What We Built (End-to-End Pipeline)*



*```text*

*\[1. Relational Data \& ETL] ──▶ \[2. MySQL KPI Analytics] ──▶ \[3. XGBoost + SHAP Model] ──▶ \[4. Streamlit GenAI + RAG Copilot]*

&#x20; *5 linked CSV tables            ALOS, ED wait, follow-up     Leakage-free features         Personalized nurse call scripts,*

&#x20; *(25K encounters, 8K patients)  gaps \& mediclaim shortfalls  \& 3,036 high-risk flags       policy Q\&A \& live triage tracker*

*```*



*### Phase 1: Relational Data Modeling \& Automated MySQL ETL (`data/` \& `script/`)*

*\* Simulated a 5-table hospital and Indian health insurance ecosystem (\*\*25,000 inpatient encounters across 8,000 unique patients\*\*):*

&#x20; *\* `mediclaim\_policies.csv` (\*\*5 plans\*\*): Private insurers (`Star Health`, `Niva Bupa`, `ICICI Lombard`), Government Scheme (`State / PM-JAY`), and `Self-Pay`—modeling sum insured limits, co-pay %, daily room-rent caps, ICU caps, pre-authorization flags, sub-limits, waiting periods, and claim settlement TAT.*

&#x20; *\* `patients.csv` (\*\*8,000 rows\*\*): Demographics (`age\_group`, `gender`), `insurance\_type`, and baseline `chronic\_conditions\_count`.*

&#x20; *\* `admissions.csv` (\*\*25,000 rows\*\*): Department (`Cardiology`, `Pulmonology`, `General Medicine`, `Orthopedics`, `Neurology`), admission type (`Emergency` vs. `Scheduled`), timestamps, `length\_of\_stay\_days`, and `ed\_wait\_minutes`.*

&#x20; *\* `treatments\_labs.csv` (\*\*25,000 rows\*\*): Procedures count, `medications\_count`, `lab\_turnaround\_mins`, and `discharge\_followup\_scheduled` (`Yes`/`No`).*

&#x20; *\* `billing\_outcomes.csv` (\*\*25,000 rows\*\*): `total\_bill\_inr`, `insurance\_approved\_inr`, and binary 30-day readmission outcome (`readmitted\_30\_days`).*

*\* Built an interactive MySQL loader (`script/load\_to\_mysql.py`) using `SQLAlchemy` (`pool\_pre\_ping=True`, `chunksize=250`, runtime password prompt with zero hardcoded credentials, and `keep\_default\_na=False` so literal `"None"` values stay intact).*



*### Phase 2: Hospital Operations \& Mediclaim SQL Analytics (`sql/02\_hospital\_kpis.sql`)*

*Executed 4 analytical SQL queries in MySQL Workbench using CTEs, a deduplicated `policy\_summary` lookup (`GROUP\_CONCAT`) to prevent row multiplication across multiple `Private` plans, computed out-of-pocket expressions (`b.total\_bill\_inr - b.insurance\_approved\_inr`), and `DENSE\_RANK()` window functions:*

*\* \*\*Unscheduled Follow-Up Impact:\*\* Patients discharged \*without\* a scheduled follow-up visit experienced a \*\*37.8%\*\* 30-day readmission rate compared to \*\*24.0%\*\* when follow-ups were booked prior to exit.*

*\* \*\*Departmental Hotspots:\*\* \*\*Cardiology (32.1%)\*\* and \*\*Pulmonology (31.0%)\*\* recorded the highest 30-day readmission rates across an overall hospital baseline of \*\*28.4%\*\* (Average Length of Stay: \*\*4.0 days\*\*; Average ED Wait: \*\*41 mins\*\*).*

*\* \*\*Mediclaim Out-of-Pocket Burden:\*\* Quantified \*\*₹72.43 Cr\*\* in total patient out-of-pocket spend across \*\*₹202.10 Cr\*\* in total billings (\*\*64.2%\*\* overall claim approval ratio), comparing `Private`, `Government\_Scheme`, and `Self\_Pay` cohorts.*



*### Phase 3: Leakage-Free Readmission Risk Engine (`script/train\_readmission\_model.py`)*

*\* \*\*Strict Data-Leakage Prevention:\*\* Engineered chronological patient-history features (`prior\_admissions\_count`, `prior\_ed\_visits`, `polypharmacy\_flag` for ≥6 meds, `followup\_missing`) using only pre-discharge clinical and operational signals—explicitly excluding post-discharge billing outcomes from model inputs.*

*\* \*\*Patient-Grouped Validation:\*\* Implemented an 80/20 \*\*patient-grouped train/test split\*\* so multiple admissions from the same `patient\_id` never leak across train and test sets.*

*\* \*\*Model Performance \& Calibration:\*\**

&#x20; *\* \*\*ROC-AUC:\*\* `0.6695`*

&#x20; *\* \*\*PR-AUC (Average Precision):\*\* `0.4359`*

&#x20; *\* \*\*Brier Calibration Score:\*\* `0.1879`*

*\* \*\*Native TreeSHAP Explainability:\*\* Extracted exact additive SHAP contributions directly via XGBoost (`pred\_contribs=True`), saved the global Top-10 driver chart to `dashboard/shap\_summary.png`, and tagged every encounter with its top 2 positive SHAP risk drivers in `data/patient\_risk\_scores.csv`—flagging \*\*3,036 High-Risk discharges\*\* (`risk\_score >= 0.45`).*



*### Phase 4: RAG-Grounded GenAI Care \& Mediclaim Copilot (`genai\_app/app.py`)*

*Built a 3-tab interactive \*\*Streamlit\*\* application using portable relative paths (`os.path.dirname`), `fillna("Self-Pay")` handling for Self-Pay rows, \*\*Google Gemini (`gemini-3.5-flash-lite`)\*\*, and a policy \*\*RAG retriever\*\* combining `genai\_app/mediclaim\_policies.txt` (`\[MEDICLAIM-01]` to `\[MEDICLAIM-04]`) with clinical discharge SOPs (`\[CLINICAL-01]` to `\[CLINICAL-03]`):*

*1. \*\*Tab 1 — High-Risk Discharge Outreach Generator:\*\* Filters prioritized encounters by department and risk tier, displays predicted readmission probability, out-of-pocket exposure, and top SHAP drivers, and generates a policy-grounded \*\*Home-Care Checklist\*\*, \*\*48-Hour Nurse Follow-Up Call Script\*\*, and \*\*Mediclaim Billing Clarification Note\*\* (with an automatic Demo Mode fallback if no API key is entered).*

*2. \*\*Tab 2 — RAG Mediclaim \& Protocol Assistant:\*\* Answers coordinator questions on room-rent proportionate deductions, co-pay rules, TPA emergency intimation timelines, and polypharmacy pharmacist reviews with expandable `\[MEDICLAIM-XX]` / `\[CLINICAL-XX]` source citations to reduce hallucinations.*

*3. \*\*Tab 3 — Automated Internal Triage Tracker:\*\* Automatically logs generated outreach plans into `data/triage\_tracker.csv` (`admission\_id`, `patient\_id`, `department`, `risk\_score`, `insurer`, `outreach\_status`) to streamline ward handoffs.*



*---*



*## 📂 Repository Structure*



*```text*

*Healthcare-Readmission-GenAI-Analytics/*

*│*

*├── data/*

*│   ├── mediclaim\_policies.csv         # Insurer sum insured, co-pay %, room-rent caps \& TAT*

*│   ├── patients.csv                   # 8,000 patient profiles*

*│   ├── admissions.csv                 # 25,000 encounters, LOS \& ED wait times*

*│   ├── treatments\_labs.csv            # Medications, procedures, lab turnaround \& follow-up flags*

*│   ├── billing\_outcomes.csv           # Total bill, approved claim \& 30-day readmission label*

*│   ├── patient\_risk\_scores.csv        # XGBoost risk probabilities, tiers \& top 2 SHAP drivers*

*│   └── triage\_tracker.csv             # Auto-logged coordinator outreach status records*

*│*

*├── script/*

*│   ├── generate\_hospital\_data.py      # Clinical \& mediclaim dataset simulator*

*│   ├── load\_to\_mysql.py               # Interactive SQLAlchemy batch loader for MySQL*

*│   └── train\_readmission\_model.py     # Leakage-free XGBoost pipeline + native SHAP exporter*

*│*

*├── sql/*

*│   ├── 01\_schema.sql                  # Normalized 5-table MySQL relational schema*

*│   └── 02\_hospital\_kpis.sql           # Verified operational \& mediclaim analytical SQL queries*

*│*

*├── genai\_app/*

*│   ├── app.py                         # 3-tab Streamlit GenAI \& RAG Care Coordinator Copilot*

*│   └── mediclaim\_policies.txt         # Policy knowledge base for RAG grounding*

*│*

*├── dashboard/                         # Model plots \& Streamlit Copilot screenshots*

*│   ├── shap\_summary.png*

*│   ├── 01\_genai\_copilot\_outreach.png*

*│   ├── 01.1.png*

*│   ├── 02\_Q1.png*

*│   ├── 02\_Q2.png*

*│   ├── 02\_Q3.png*

*│   └── 03.png*

*│*

*└── README.md*

*```*



*---*



*## 📊 Visual Walkthrough*





*### 1. Global SHAP Feature Importance (Top Clinical \& Operational Drivers)*

*!\[SHAP Summary](dashboard/shap\_summary.png)*



*### 2. High-Risk Discharge Queue \& Live Gemini Outreach Plan (Tab 1)*

*!\[Prioritized High-Risk Discharge Queue](dashboard/01\_genai\_copilot\_outreach.png)*

*!\[Generated Care Checklist, Nurse Call Script \& Mediclaim Note](dashboard/01.1.png)*



*### 3. RAG-Grounded Mediclaim \& Clinical Protocol Q\&A (Tab 2)*

*!\[RAG Q1 - Room Rent Cap \& Co-Payment Clauses](dashboard/02\_Q1.png)*

*!\[RAG Q2 - High-Risk Polypharmacy Discharge Protocol](dashboard/02\_Q2.png)*

*!\[RAG Q3 - Emergency TPA Intimation \& Grounding Guardrail](dashboard/02\_Q3.png)*



*### 4. Automated Internal Operations Triage Log (Tab 3)*

*!\[Internal Coordinator Outreach Log](dashboard/03.png)*



