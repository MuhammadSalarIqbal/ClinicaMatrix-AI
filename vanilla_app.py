import streamlit as st
from langchain_ollama import ChatOllama

# --- CONFIGURATION ---
DEFAULT_MODEL = "llama3.1"

st.set_page_config(
    page_title="ClinicaMatrix AI - Baseline Control Engine",
    page_icon="🤖",
    layout="wide",
)

# --- CUSTOM CLINICAL STYLING (Identical to app.py) ---
st.markdown(
    """
    <style>
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1050px;
    }
    h1, h2, h3, h4 {
        color: #1E3A8A !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .stButton>button {
        background-color: #1E3A8A !important;
        color: white !important;
        border-radius: 6px !important;
        font-weight: bold !important;
        padding: 0.6rem 2.5rem !important;
        border: none !important;
    }
    .stButton>button:hover {
        background-color: #2563EB !important;
    }
    </style>
""",
    unsafe_allow_html=True,
)


# --- INITIALIZATION ---
@st.cache_resource
def load_clinical_models(model_name: str):
    # Pure LLM initialized with identical temperature (0.0) for experimental integrity
    llm = ChatOllama(model=model_name, temperature=0.0)
    return llm


# --- SIDEBAR CONTROL PANEL ---
st.sidebar.title("⚙️ System Control Panel")
st.sidebar.markdown("**Engine:** Baseline Parametric Memory (No RAG)")
st.sidebar.markdown("**Focus:** Benchmark & Control Comparison")
selected_model = st.sidebar.text_input("Ollama Model Tag", value=DEFAULT_MODEL)

try:
    llm = load_clinical_models(selected_model)
except Exception as e:
    st.error(
        f"Ollama Connection Error: {e}. Ensure Ollama is running and `{selected_model}` is pulled (`ollama pull {selected_model}`)."
    )
    st.stop()


# --- CORE KNOWLEDGE SYNTHESIS PIPELINE (VANILLA CONTROL) ---
def run_disease_profile(disease_name: str):
    # Prompt template mirrors app.py structure minus textbook context injection
    prompt = f"""
    You are an authoritative medical reference AI system. Based on your expert internal medical knowledge, generate a detailed clinical profile for: "{disease_name}".
    
    Target Disease / Condition: {disease_name}
    
    Format your response cleanly using standard markdown:
    
    ### 📖 Clinical Profile: {disease_name}
    
    #### 🚨 EMERGENCY TRIAGE & IMMEDIATE INTERVENTIONS
    * State immediate life-saving physical interventions required PRIOR to diagnostic workup. If not an acute emergency, state "Standard non-emergent clinical workflow."
    
    #### 1. Pathophysiology & Etiology
    * Provide a concise biological explanation of disease mechanism and progression.
    
    #### 2. Classic Presentation & Physical Exam Findings
    * Specific signs, exam triads, and physical characteristics.
    
    #### 3. Diagnostic Workup & Gold Standards
    * Recommended laboratory tests, imaging modalities, or diagnostic criteria.
    
    #### 4. Standard Management & Pharmacological Protocols
    * First-line medical interventions, pharmacological guidelines, and emergency protocols.
    """

    response = llm.invoke(prompt)
    return response.content


# --- MAIN INTERFACE ---
st.title("🤖 ClinicaMatrix AI (Baseline Control)")
st.subheader("Un-Grounded Parametric Reference Engine")
st.write(
    "Extract structured clinical profiles directly from pre-trained model memory without vector retrieval augmentation."
)
st.markdown("---")

disease_input = st.text_input(
    "Enter a Disease, Pathogen, or Clinical Condition:",
    placeholder="e.g., Tension Pneumothorax, Infective Endocarditis, Status Epilepticus, Acute Mesenteric Ischemia",
)

if st.button("Generate Baseline Profile", type="primary") and disease_input:
    with st.spinner(
        f"Generating un-grounded baseline profile for '{disease_input}'..."
    ):
        try:
            profile_report = run_disease_profile(disease_input)

            st.markdown("---")
            tab1, tab2 = st.tabs(
                [
                    "📄 Synthesized Clinical Profile",
                    "📚 Source Context Chunks",
                ]
            )

            with tab1:
                st.markdown(profile_report)

            with tab2:
                st.info(
                    "ℹ️ **Baseline Control Mode Active:** No ChromaDB vector retrieval or textbook context chunks were used to synthesize this response."
                )

        except Exception as e:
            st.error(f"Error compiling baseline profile: {e}")