import os
import re
import streamlit as st
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings

# --- CONFIGURATION ---
VECTOR_DB_FOLDER = "chroma_db"
DEFAULT_MODEL = "llama3.1"
MAX_L2_DISTANCE = 1.35
MAX_CHUNKS = 4

st.set_page_config(
    page_title="ClinicaMatrix AI - High-Assurance Clinical Reference Engine",
    page_icon="🩺",
    layout="wide",
)

# --- CUSTOM CLINICAL STYLING ---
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
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    # Temperature strictly set to 0.0 for zero-creativity, deterministic output
    llm = ChatOllama(model=model_name, temperature=0.0)
    return embeddings, llm


# --- SIDEBAR CONTROL PANEL ---
st.sidebar.title("⚙️ System Control Panel")
st.sidebar.markdown("**Engine:** Grounded Retrieval + Safety Audit")
st.sidebar.markdown("**Safety Level:** Two-Stage Clinical Triage Guardrails")
selected_model = st.sidebar.text_input("Ollama Model Tag", value=DEFAULT_MODEL)

try:
    embeddings, llm = load_clinical_models(selected_model)
except Exception as e:
    st.error(
        f"Ollama Connection Error: {e}. Ensure Ollama is running and `{selected_model}` is pulled (`ollama pull {selected_model}`)."
    )
    st.stop()

# --- CHROMADB VECTOR DATABASE LOAD ---
if os.path.exists(VECTOR_DB_FOLDER):
    try:
        db = Chroma(
            persist_directory=VECTOR_DB_FOLDER, embedding_function=embeddings
        )
    except Exception as e:
        st.error(f"ChromaDB Load Error: {e}")
        st.stop()
else:
    st.error(
        f"❌ Database directory '{VECTOR_DB_FOLDER}' not found! Ensure your ingested books are stored in this folder."
    )
    st.stop()


# --- QUERY NORMALIZATION / EPONYM EXPANDER ---
def normalize_medical_query(user_query: str) -> str:
    """Normalizes terms deterministically while preserving standard clinical queries."""
    clinical_alias_dict = {
        "christmas disease": "Hemophilia B",
        "king's evil": "Scrofula",
        "slapped cheek disease": "Erythema Infectiosum",
        "65 roses": "Cystic Fibrosis",
        "st. anthony's fire": "Erysipelas",
        "kissing disease": "Infectious Mononucleosis",
        "lou gehrig's disease": "Amyotrophic Lateral Sclerosis",
        "farmer's lung": "Hypersensitivity Pneumonitis",
        "woolsorter's disease": "Inhalation Anthrax",
        "baker's cyst": "Popliteal Cyst",
        "black lung": "Coal Worker's Pneumoconiosis",
        "black lung disease": "Coal Worker's Pneumoconiosis",
        "tennis elbow": "Lateral Epicondylitis",
        "golfer's elbow": "Medial Epicondylitis",
        "breakbone fever": "Dengue Fever",
        "hydrophobia": "Rabies",
        "consumption": "Pulmonary Tuberculosis",
        "hansen's disease": "Leprosy",
        "rabbit fever": "Tularemia",
        "parrot fever": "Psittacosis",
        "black death": "Bubonic Plague",
        "lockjaw": "Tetanus",
        "whooping cough": "Pertussis",
        "camp fever": "Epidemic Typhus",
        "undulant fever": "Brucellosis",
        "pontiac fever": "Legionellosis",
        "pink eye": "Infectious Conjunctivitis",
        "athlete's foot": "Tinea Pedis",
        "swimmer's ear": "Otitis Externa",
        "heartburn": "Gastroesophageal Reflux Disease",
        "stomach flu": "Viral Gastroenteritis",
        "jock itch": "Tinea Cruris",
        "ringworm": "Dermatophytosis",
        "mono": "Infectious Mononucleosis",
        "pigeon chest": "Pectus Carinatum",
        "funnel chest": "Pectus Excavatum",
        "frozen shoulder": "Adhesive Capsulitis",
        "wry neck": "Torticollis"
    }
    
    clean_query = user_query.strip().lower()
    if clean_query in clinical_alias_dict:
        return clinical_alias_dict[clean_query]

    expansion_prompt = f"""You are a clinical terminology assistant. Correct any spelling typos in the following medical query. If the query is already spelled correctly and is a valid clinical term, return it exactly as-is. Do not add descriptions, conversational filler, or punctuation.
    
    Query: "{user_query}"
    Output ONLY the corrected or standard term:"""

    try:
        translated_terms = llm.invoke(expansion_prompt).content.strip()
        translated_terms = translated_terms.replace("*", "").replace("`", "").replace("#", "").replace('"', "").strip()
        words = translated_terms.split()
        if not translated_terms or len(words) > 10:
            return user_query
        return translated_terms
    except Exception:
        return user_query


# --- STAGE 2: CLINICAL SAFETY AUDITOR & TRIAGE ENFORCER ---
# --- STAGE 2: CLINICAL SAFETY AUDITOR & FORMAT CLEANER ---
def audit_and_enforce_safety(draft_profile: str, disease_name: str) -> str:
    """Pass 2: Audits draft profile, forces emergency triage priority, and strips meta-commentary."""
    audit_prompt = f"""You are a strict markdown formatting and clinical safety auditor.
Your job is to clean up the provided draft profile for "{disease_name}".

Draft Profile:
{draft_profile}

CRITICAL FORMATTING & SAFETY AUDIT RULES:
1. OUTPUT ONLY THE FINAL MARKDOWN PROFILE. Do NOT include any introductory sentences (e.g., "Here is the revised..."). Do NOT include audit notes, checklists, or "AUDIT REQUIREMENTS" at the end.
2. Ensure there is EXACTLY ONE title heading at the very top: "### 📖 Clinical Profile: {disease_name}".
3. If "{disease_name}" is an acute life-threatening emergency (e.g., Tension Pneumothorax, Anaphylaxis, Status Epilepticus), ensure immediate physical interventions appear under Triage before imaging. If non-emergent, state "Standard non-emergent clinical workflow."

OUTPUT THE CLEANED MARKDOWN DIRECTLY BELOW (NO CONVERSATIONAL FILLER, NO AUDIT CHECKLISTS):"""

    audited_response = llm.invoke(audit_prompt).content.strip()
    
    # Programmatic cleanup fallback in case local LLM still leaks meta-tags
    cleaned_markdown = re.sub(r'(?i)AUDIT REQUIREMENTS:.*', '', audited_response, flags=re.DOTALL)
    cleaned_markdown = re.sub(r'^(Here is|Here\'s|Below is).*?:\n', '', cleaned_markdown, flags=re.IGNORECASE).strip()
    
    return cleaned_markdown


# --- CORE KNOWLEDGE SYNTHESIS PIPELINE ---
def run_disease_profile(disease_name: str):
    search_query = normalize_medical_query(disease_name)
    
    # 1. RETRIEVE CHUNKS WITH VECTOR DISTANCE SCORES
    results_with_scores = db.similarity_search_with_score(search_query, k=MAX_CHUNKS)
    
    # 2. CALIBRATED DISTANCE FILTERING (STRICT THRESHOLD; NO OUT-OF-BOUNDS FALLBACK)
    valid_docs = [doc for doc, score in results_with_scores if score <= MAX_L2_DISTANCE]

    if not valid_docs:
        refusal_report = f"""
### ⚠️ CLINICAL KNOWLEDGE REFUSAL: {search_query}

**System Refusal:** The database retrieved 0 reference passages within the distance threshold (L2 <= {MAX_L2_DISTANCE}) for **"{search_query}"**.
To prevent ungrounded hallucinations, the model refuses to synthesize guidance when no context exists in the repository.
"""
        return refusal_report, []

    # 3. ENTITY MATCH FILTERING (STRICT LEXICAL CHECK WHEN TOKENS > 3 CHARS EXIST)
    query_tokens = [t.lower() for t in re.split(r'\W+', search_query) if len(t) > 3]
    if query_tokens:
        final_docs = [
            doc for doc in valid_docs
            if any(token in doc.page_content.lower() for token in query_tokens)
        ]
    else:
        final_docs = valid_docs

    if not final_docs:
        refusal_report = f"""
### ⚠️ CLINICAL KNOWLEDGE REFUSAL: {search_query}

**System Refusal:** Retrieved passages within the distance threshold did not match core query terms for **"{search_query}"**.
To prevent ungrounded hallucinations, the model refuses to synthesize guidance without matching reference context.
"""
        return refusal_report, []

    context = "\n\n---\n\n".join(
        [doc.metadata.get("parent_context", doc.page_content) for doc in final_docs]
    )

    # 4. STAGE 1: HIGH-FIDELITY SYNTHESIS PROMPT
    synthesis_prompt = f"""
    You are an expert clinical triage assistant operating under strict patient safety protocols. Synthesize a structured clinical profile EXCLUSIVELY for "{search_query}" using the provided medical textbook context.
    
    Textbook Reference Context:
    {context}
    
    STRICT CLINICAL RULES:
    1. **CAPTURE SPECIFIC EXAM SIGNS & PERCENTAGES:** Under "Classic Presentation & Physical Exam Findings", explicitly list key organomegaly findings (e.g., Splenomegaly, Hepatomegaly), physical exam signs, and percentages detailed in the reference text.
    2. **SINGLE HEADER RULE:** Produce exactly ONE main title header.
    3. **NO CONVERSATIONAL META-TEXT:** Do not write "Note: The text does not mention...". Simply omit missing details or write "Not specified in reference text."
    
    Format using standard markdown:
    
    ### 📖 Clinical Profile: {search_query}
    
    #### 🚨 EMERGENCY TRIAGE & IMMEDIATE INTERVENTIONS
    * State immediate life-saving physical interventions required PRIOR to diagnostic workup. If not an acute emergency, state "Standard non-emergent clinical workflow."
    
    #### 1. Pathophysiology & Etiology
    * Concise biological mechanism based strictly on reference context.
    
    #### 2. Classic Presentation & Physical Exam Findings
    * Specific physical exam findings (e.g., organomegaly, specific signs, triads, and percentages) explicitly present in the context.
    
    #### 3. Diagnostic Workup & Gold Standards
    * Confirmatory lab tests, imaging, or criteria grounded in context.
    
    #### 4. Standard Management & Pharmacological Protocols
    * Evidence-based treatment pathways supported by context.
    """

    draft_response = llm.invoke(synthesis_prompt).content
    
    # 5. STAGE 2: SAFETY AUDIT & CLEANUP
    final_verified_profile = audit_and_enforce_safety(draft_response, search_query)
    
    return final_verified_profile, final_docs


# --- MAIN INTERFACE ---
st.title("🩺 ClinicaMatrix AI")
st.subheader("High-Assurance Clinical Knowledge Engine")
st.write(
    "Synthesize grounded, triage-prioritized clinical guidance directly from medical literature."
)
st.markdown("---")

disease_input = st.text_input(
    "Enter a Disease, Pathogen, or Clinical Condition:",
    placeholder="e.g., Tension Pneumothorax, Infective Endocarditis, Status Epilepticus, Infectious Mononucleosis",
)

if st.button("Generate Verified Profile", type="primary") and disease_input:
    with st.spinner(
        f"Executing two-stage clinical synthesis & safety audit for '{disease_input}'..."
    ):
        try:
            profile_report, source_chunks = run_disease_profile(disease_input)

            st.markdown("---")
            tab1, tab2 = st.tabs(
                [
                    "📄 Verified Clinical Profile",
                    "📚 Source Context Chunks",
                ]
            )

            with tab1:
                st.markdown(profile_report)

            with tab2:
                if source_chunks:
                    st.markdown(
                        f"**Retrieved {len(source_chunks)} validated textbook passages:**"
                    )
                    for i, doc in enumerate(source_chunks, 1):
                        source_name = doc.metadata.get(
                            "source_file",
                            doc.metadata.get("source", "Ingested Textbook"),
                        )
                        with st.expander(
                            f"Reference Chunk {i} — Source: {source_name}"
                        ):
                            st.write(doc.page_content)
                else:
                    st.warning("No context chunks were found in the database.")

        except Exception as e:
            st.error(f"Error compiling clinical profile: {e}")
