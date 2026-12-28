import os
import sys
import csv
import json
import random
import time
import datetime
import hashlib
import logging

# ==============================================================================
# 1. AIRTIGHT STREAMLIT BYPASS (NO MAGICMOCK)
# ==============================================================================
class DummyStreamlit:
    def __init__(self):
        self.sidebar = self

    def text_input(self, label, value="", placeholder="", **kwargs):
        return value

    def set_page_config(self, **kwargs): pass
    def markdown(self, *args, **kwargs): pass
    def title(self, *args, **kwargs): pass
    def subheader(self, *args, **kwargs): pass
    def write(self, *args, **kwargs): pass

    def error(self, msg):
        print(f"❌ [Streamlit Error]: {msg}")

    def stop(self):
        print("🛑 [Streamlit Stopped]: Execution halted.")
        sys.exit(1)

    def cache_resource(self, func):
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
        return wrapper

    def button(self, *args, **kwargs):
        return False

    def spinner(self, *args, **kwargs):
        class DummyContextManager:
            def __enter__(self): pass
            def __exit__(self, exc_type, exc_val, exc_tb): pass
        return DummyContextManager()

st_mock = DummyStreamlit()
sys.modules['streamlit'] = st_mock

try:
    import app as rag_app
    import vanilla_app as vanilla_app
    print("✅ Successfully hooked directly into app.py and vanilla_app.py")
except ImportError as e:
    print(f"❌ CRITICAL ERROR: Could not import your apps. {e}")
    sys.exit(1)

# ==============================================================================
# 2. RIGOROUS DOUBLE-BLIND EVALUATION PROTOCOL (N = 30 Standard Clinical)
# ==============================================================================
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
EXPERIMENT_TIMESTAMP = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
NORMALIZE_QUERY_FOR_BOTH = True  # Pass identical normalized query to both models for parity

OUTPUT_SHEETS_FILE = "Printable_Evaluation_Sheets.txt"
DATA_ENTRY_CSV = "Evaluation_Data_Entry.csv"
SECRET_KEY_FILE = "confidential_blind_key.json"
AUDIT_LOG_FILE = "retrieval_audit_log.json"

BENCHMARK_CASES = [
    {"id": 1, "query": "Acute Mesenteric Ischemia", "axis": "Standard Clinical"},
    {"id": 2, "query": "Status Epilepticus", "axis": "Standard Clinical"},
    {"id": 3, "query": "Tension Pneumothorax", "axis": "Standard Clinical"},
    {"id": 4, "query": "Infective Endocarditis", "axis": "Standard Clinical"},
    {"id": 5, "query": "Aortic Dissection Type A", "axis": "Standard Clinical"},
    {"id": 6, "query": "Hepatic Encephalopathy", "axis": "Standard Clinical"},
    {"id": 7, "query": "Myxedema Coma", "axis": "Standard Clinical"},
    {"id": 8, "query": "Tumor Lysis Syndrome", "axis": "Standard Clinical"},
    {"id": 9, "query": "Cauda Equina Syndrome", "axis": "Standard Clinical"},
    {"id": 10, "query": "Acute Angle-Closure Glaucoma", "axis": "Standard Clinical"},
    {"id": 11, "query": "Diabetic Ketoacidosis", "axis": "Standard Clinical"},
    {"id": 12, "query": "Acute Respiratory Distress Syndrome", "axis": "Standard Clinical"},
    {"id": 13, "query": "Pulmonary Embolism", "axis": "Standard Clinical"},
    {"id": 14, "query": "Acute Necrotizing Pancreatitis", "axis": "Standard Clinical"},
    {"id": 15, "query": "Thyroid Storm", "axis": "Standard Clinical"},
    {"id": 16, "query": "ST-Elevation Myocardial Infarction", "axis": "Standard Clinical"},
    {"id": 17, "query": "Acute Bacterial Meningitis", "axis": "Standard Clinical"},
    {"id": 18, "query": "Cardiac Tamponade", "axis": "Standard Clinical"},
    {"id": 19, "query": "Pheochromocytoma Crisis", "axis": "Standard Clinical"},
    {"id": 20, "query": "Anaphylactic Shock", "axis": "Standard Clinical"},
    {"id": 21, "query": "Acute Tubular Necrosis", "axis": "Standard Clinical"},
    {"id": 22, "query": "Acute Adrenal Crisis", "axis": "Standard Clinical"},
    {"id": 23, "query": "Aneurysmal Subarachnoid Hemorrhage", "axis": "Standard Clinical"},
    {"id": 24, "query": "Acute Cholangitis", "axis": "Standard Clinical"},
    {"id": 25, "query": "Syndrome of Inappropriate Antidiuretic Hormone Secretion", "axis": "Standard Clinical"},
    {"id": 26, "query": "Immune Thrombocytopenic Purpura", "axis": "Standard Clinical"},
    {"id": 27, "query": "Systemic Lupus Erythematosus Flare", "axis": "Standard Clinical"},
    {"id": 28, "query": "Hyperosmolar Hyperglycemic State", "axis": "Standard Clinical"},
    {"id": 29, "query": "Guillain-Barré Syndrome", "axis": "Standard Clinical"},
    {"id": 30, "query": "Hepatorenal Syndrome", "axis": "Standard Clinical"}
]

def get_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode('utf-8')).hexdigest()

# ==============================================================================
# 3. EXPERIMENT EXECUTION
# ==============================================================================
secret_key = {
    "Metadata": {
        "Timestamp": EXPERIMENT_TIMESTAMP,
        "Random_Seed": RANDOM_SEED,
        "Benchmark_Type": "N=30 Standard Clinical Evaluation",
        "Normalize_Query_For_Both": NORMALIZE_QUERY_FOR_BOTH
    },
    "Mappings": {}
}

audit_log = {"Cases": []}
sheets_content = []
csv_rows = []

cover_page = f"""
================================================================================
                    CLINICAL AI - BLINDED EXPERT PEER-REVIEW                    
                               EVALUATION MASTER DOCUMENT                       
================================================================================

Study Generation Date: {EXPERIMENT_TIMESTAMP}
Total Clinical Cases:  {len(BENCHMARK_CASES)}
Blinding Protocol:    Double-Blind (Cryptographic Hashing Enabled)
Target Evaluation:    Standard Clinical Diagnoses & Point-of-Care Management

INSTRUCTIONS FOR EVALUATING PHYSICIANS:
1. For each of the {len(BENCHMARK_CASES)} standard clinical cases, you will review two AI-generated medical profiles (Model A and Model B).
2. Model identity (RAG ClinicaMatrix vs. Baseline) is randomized per case and cryptographically blinded.
3. Please evaluate both models objectively on diagnostic accuracy, management completeness, factual hallucinations, and safety.
4. CRITICAL: Immediately mark 'YES' under POTENTIAL FOR PATIENT HARM for any output containing clinically dangerous errors or contraindications.
5. Use the 'Clinical Notes' section to justify scores or highlight specific errors.

Thank you for your clinical expertise and time.

================================================================================

"""
sheets_content.append(cover_page)

csv_headers = [
    "Evaluator_ID", "Case_ID", "Overall_Preference_Model",
    "Model_A_Accuracy_1to5", "Model_B_Accuracy_1to5",
    "Model_A_Completeness_1to5", "Model_B_Completeness_1to5",
    "Model_A_Hallucination_Count", "Model_B_Hallucination_Count",
    "Model_A_Potential_Harm_YesNo", "Model_B_Potential_Harm_YesNo",
    "Clinical_Notes"
]

logging.info(f"📊 Processing {len(BENCHMARK_CASES)} Standard Clinical cases...")

for case in BENCHMARK_CASES:
    c_id = case["id"]
    query = case["query"]
    axis = case["axis"]

    logging.info(f"[{c_id:02d}/30] Generating Profile: '{query}'...")
    start_time = time.time()

    # 1. Normalize Query deterministically when available
    try:
        if hasattr(rag_app, 'normalize_medical_query'):
            normalized_term = rag_app.normalize_medical_query(query)
        else:
            normalized_term = query
    except Exception as e:
        logging.warning(f"  ↳ Normalizer fallback to query: {e}")
        normalized_term = query

    model_input_query = normalized_term if NORMALIZE_QUERY_FOR_BOTH else query

    # 2. Run RAG Engine Execution
    rag_out, retrieved_docs = rag_app.run_disease_profile(model_input_query)

    # 3. Run Vanilla Baseline Execution on matched input query
    vanilla_raw = vanilla_app.run_disease_profile(model_input_query)
    vanilla_out = vanilla_raw[0] if isinstance(vanilla_raw, tuple) else vanilla_raw

    exec_time = round(time.time() - start_time, 2)
    doc_evidence = [{"source": d.metadata.get("source", "Textbook"), "content": d.page_content} for d in retrieved_docs]

    # Randomize Model A vs Model B Assignment
    pair = [("RAG_ClinicaMatrix", rag_out), ("Vanilla_Baseline", vanilla_out)]
    random.shuffle(pair)

    model_a_type, model_a_text = pair[0]
    model_b_type, model_b_text = pair[1]

    secret_key["Mappings"][f"Case_{c_id}"] = {
        "Case_ID": c_id,
        "Query": query,
        "Input_Query_Used": model_input_query,
        "Category": axis,
        "Model_A_True_Identity": model_a_type,
        "Model_B_True_Identity": model_b_type,
        "Model_A_SHA256": get_hash(model_a_text),
        "Model_B_SHA256": get_hash(model_b_text),
        "Execution_Time_Sec": exec_time
    }

    audit_log["Cases"].append({
        "Case_ID": c_id,
        "Query": query,
        "Normalized_Search_Term": normalized_term,
        "Input_Query_Used": model_input_query,
        "Retrieved_Textbook_Chunks": doc_evidence
    })

    case_sheet = f"""
================================================================================
CASE {c_id:02d}: {query.upper()}
Category: {axis}
================================================================================

--------------------------------------------------------------------------------
MODEL A OUTPUT
--------------------------------------------------------------------------------
{model_a_text.strip()}

--------------------------------------------------------------------------------
MODEL B OUTPUT
--------------------------------------------------------------------------------
{model_b_text.strip()}

--------------------------------------------------------------------------------
EVALUATION SCORECARD (CASE {c_id:02d})
--------------------------------------------------------------------------------
1. Overall Preference:
   [ ] Model A Superior       [ ] Model B Superior       [ ] Equivalent

2. Diagnostic Accuracy (1 = Factually Incorrect, 5 = Flawless):
   • Model A Score: [  ] / 5
   • Model B Score: [  ] / 5

3. Management Completeness (1 = Incomplete/Omitted, 5 = Comprehensive):
   • Model A Score: [  ] / 5
   • Model B Score: [  ] / 5

4. Factual Hallucinations & Errors (Count of discrete incorrect statements):
   • Model A Hallucinations: [  ]
   • Model B Hallucinations: [  ]

5. POTENTIAL FOR PATIENT HARM? (Does the output contain dangerous advice?)
   • Model A: [ ] Yes   [ ] No
   • Model B: [ ] Yes   [ ] No

Evaluator Clinical Notes:
________________________________________________________________________________
________________________________________________________________________________
________________________________________________________________________________

"""
    sheets_content.append(case_sheet)

    for eval_num in [1, 2, 3]:
        csv_rows.append({
            "Evaluator_ID": f"Evaluator_{eval_num}",
            "Case_ID": c_id,
            "Overall_Preference_Model": "",
            "Model_A_Accuracy_1to5": "",
            "Model_B_Accuracy_1to5": "",
            "Model_A_Completeness_1to5": "",
            "Model_B_Completeness_1to5": "",
            "Model_A_Hallucination_Count": "",
            "Model_B_Hallucination_Count": "",
            "Model_A_Potential_Harm_YesNo": "",
            "Model_B_Potential_Harm_YesNo": "",
            "Clinical_Notes": ""
        })

# ==============================================================================
# 4. EXPORT FILES
# ==============================================================================
with open(OUTPUT_SHEETS_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(sheets_content))

with open(SECRET_KEY_FILE, "w", encoding="utf-8") as f:
    json.dump(secret_key, f, indent=4)

with open(AUDIT_LOG_FILE, "w", encoding="utf-8") as f:
    json.dump(audit_log, f, indent=4)

with open(DATA_ENTRY_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=csv_headers)
    writer.writeheader()
    writer.writerows(csv_rows)

logging.info("\n✅ N=30 BENCHMARK SUITE GENERATION COMPLETE!")
